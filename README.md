# Home Credit Default Risk — GCI Global 2026 In-class Competition

Predict the probability that a customer **defaults on a loan** (`TARGET = 1`), from one table of application data. This is a cut-down version of Kaggle's 2018 [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) competition.

| | |
|---|---|
| Start | October 2, 2026 |
| End | November 20, 2026, 1:00 AM UTC |
| Ranking announced | December 17, 2026 (Session 14) |
| Metric | ROC AUC |
| Submit on | Omnicampus (public LB uses part of the test set; private LB uses all of it; **the last submission counts**) |

## Results

| Version | Models | CV AUC (blend) | Public LB |
|---|---|---|---|
| v3 (`solution_v3_0.76895.ipynb`) | LightGBM + CatBoost | 0.7667 | 0.76895 |
| current (`solution.ipynb`) | LightGBM + CatBoost, plus repeat-applicant and frequency features | 0.76775 | not recorded here |

## Layout

```
04. Competition (due Nov 20)/
├── Competition/
│   ├── README.ipynb                         # official brief and rules
│   ├── tutorial.ipynb                       # official baseline (5 features)
│   ├── HomeCredit_columns_description.xlsx  # column descriptions
│   ├── solution.ipynb                       # current solution
│   ├── solution_v3_0.76895.ipynb            # earlier solution (LB 0.76895)
│   ├── input/        train.csv (171,202 rows), test.csv (61,500 rows), sample_submission.csv
│   ├── output/       submission.csv (written by the notebook)
│   └── catboost_info/  CatBoost training logs
├── gci_competition_submission/              # what was handed in: solution.ipynb + output/submission.csv
├── gci_competition_submission.zip           # zip of the current submission
├── gci_competition_submission_v3_0.76895.zip
└── competition_tutorial.pptx                # course slides
```

## Data

- `train.csv`: features + `TARGET` (1 = payment difficulties, 0 = none). Default rate ≈ 8%.
- `test.csv`: same features, no target. IDs `SK_ID_CURR` 171202–232701.
- Submission: CSV with columns `SK_ID_CURR,TARGET` (probability or score in [0, 1]), same rows and order as `sample_submission.csv`. A wrong format scores -1.

## Method (`Competition/solution.ipynb`)

1. **Cleaning**
   - `DAYS_EMPLOYED == 365243` (placeholder, mostly pensioners): add a flag, then set to missing.
   - `OWN_CAR_AGE > 60` and `DAYS_LAST_PHONE_CHANGE == 0`: set to missing.
   - `XNA` / `Unknown` categories: set to missing. Text columns become pandas `category`.
2. **Features**
   - `EXT_SOURCE_1/2/3` (strongest signals): mean, std, min, max, product, weighted mean, missing count.
   - Ratios: credit/income, annuity/income, credit term, goods/credit, income per person, and others.
   - Age-relative time features: employed/age, registration/age, ID-publish/age, phone-change/age.
   - Group-relative: income, EXT mean and credit term divided by the mean of the customer's organization, occupation or education group.
3. **Model-filled EXT_SOURCE**: a LightGBM regressor predicts each EXT score from the other features (out-of-fold, no target). Adds `_PRED`, `_FILL` (real value, or the prediction when missing) and `_RESID` (real minus predicted).
4. **Repeat applicants**: differences between `DAYS_*` columns are fixed for one person, so rows sharing `DAYS_BIRTH - DAYS_ID_PUBLISH`, `DAYS_BIRTH - DAYS_REGISTRATION` and gender are probably the same customer (~4% of rows). Adds group size, differences between that person's applications, and `REP_TE`: the default rate of the person's *other* applications, built inside each CV fold from training-fold labels only (no leak).
5. **Frequency encoding** (`FREQ_*`): how many rows share the same value (train + test, no target).
6. **Models**: 5-fold stratified CV.
   - LightGBM: lr 0.01, 16 leaves, 30% of features per tree, early stopping; seeds 42, 7, 2026.
   - CatBoost: depth 6, lr 0.04, native categorical handling, early stopping; seeds 42, 7.
   - XGBoost was tried and got weight 0 in the blend, so it was dropped.
7. **Blend**: 0.5 × rank(LightGBM) + 0.5 × rank(CatBoost). The notebook checks the submission format with asserts before it writes `output/submission.csv`.

## Class diagram

The notebook has no Python classes. Each box below is one stage of `solution.ipynb`: the data it holds, and the functions it calls. Arrows show the data flow.

```mermaid
classDiagram
    direction TB
    class RawData {
        train.csv : 171,202 rows + TARGET
        test.csv : 61,500 rows
        sample_submission.csv
        y : TARGET array
        df : train + test concat
    }
    class Cleaning {
        DAYS_EMPLOYED==365243 → flag + NaN
        OWN_CAR_AGE>60 → NaN
        DAYS_LAST_PHONE_CHANGE==0 → NaN
        XNA / Unknown → NaN
        text → category
    }
    class FeatureEngineering {
        EXT_SOURCE mean/std/min/max/prod/wmean/nan_count
        ratios: credit/income, annuity/income, term, goods/credit
        age-relative DAYS_* features
        group-relative: org / occupation / education means
        +make_features(df) X_all
    }
    class ExtImpute {
        LightGBM regressor, KFold OOF, no target
        EXT_SOURCE_k_PRED
        EXT_SOURCE_k_FILL
        EXT_SOURCE_k_RESID
        +add_ext_impute(X_all) X_all
    }
    class RepeatApplicant {
        key: BIRTH-ID_PUBLISH, BIRTH-REGISTRATION, GENDER
        person : group id
        REP_N, REP_INC_DIFF, REP_BIRTH_SPAN
        REP_ORDER, REP_IN_TRAIN
        +add_repeat_target(tr, X_tr, X_others, person_others) REP_TE
    }
    class FrequencyEncoding {
        FREQ_* : row count per value, train+test
        FREQ_CRED_ANN
    }
    class LightGBMModel {
        SEEDS = 42, 7, 2026
        learning_rate 0.01
        num_leaves 16
        min_child_samples 150
        feature_fraction 0.3
        early stopping
        oof_lgb, pred_lgb
    }
    class CatBoostModel {
        SEEDS = 42, 7
        iterations 5000, lr 0.04
        depth 6, l2_leaf_reg 5
        eval_metric AUC
        native cat_cols
        oof_cb, pred_cb
    }
    class CrossValidation {
        StratifiedKFold n_splits=5, seed 42
        REP_TE built per fold from train-fold labels
        roc_auc_score
    }
    class Blend {
        +rank01(p) ranks in 0..1
        0.5 × rank01(lgb) + 0.5 × rank01(cb)
        CV AUC 0.76775
    }
    class Submission {
        SK_ID_CURR, TARGET
        format asserts
        output/submission.csv
    }

    RawData --> Cleaning
    Cleaning --> FeatureEngineering
    FeatureEngineering --> ExtImpute
    ExtImpute --> RepeatApplicant
    RepeatApplicant --> FrequencyEncoding
    FrequencyEncoding --> CrossValidation : X, X_test
    CrossValidation *-- LightGBMModel
    CrossValidation *-- CatBoostModel
    LightGBMModel --> Blend
    CatBoostModel --> Blend
    Blend --> Submission
```

## How to reproduce

```bash
cd "04. Competition (due Nov 20)/Competition"
python3 -m venv .venv && source .venv/bin/activate
pip install numpy pandas scipy scikit-learn lightgbm catboost jupyter
jupyter nbconvert --to notebook --execute solution.ipynb   # writes output/submission.csv
```

Run it from the `Competition` folder, because the notebook reads `input/` relative to the current folder.

Notes:
- The checked-in `.venv` (Python 3.9) is broken. Make a new one, as shown above.
- macOS: LightGBM needs `libomp` (`brew install libomp`), or point `DYLD_LIBRARY_PATH` at a bundled copy.
- pandas 3: turn missing category values into the text `"nan"` before CatBoost.
- Seeds are fixed. Results can still change slightly across library versions.

## Competition rules (summary)

- Use only `input/train.csv` and `input/test.csv`. No external data.
- No hand-labeling. Every prediction must come from a model.
- Fix random seeds. Code that reproduces the submitted CSV is required for Honors / Outstanding Student.
- Sharing ideas with others is allowed. Public forums are preferred.
- Cite any outside sources you use.
