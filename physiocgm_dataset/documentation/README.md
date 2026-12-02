# PhysioCGM Unified Research Dataset (v1.0.0)

## 1. Dataset Description
A privacy-preserving, ML-ready, multimodal physiological and continuous glucose monitoring (CGM) dataset built from **10 pseudonymous subjects** across two cohorts (`c1s01`–`c1s05`, `c2s01`–`c2s05`), totaling **33,434 synchronized 300-second windows**.

Each row in `tabular/physiocgm_unified_features.csv` corresponds to **one original subject-window observation** (`[window_start, window_end]` immediately preceding the CGM `timestamp`), paired with a lossless `.npz` waveform archive under `signals/<subject_id>/<window_id>/`.

### Directory Layout
- `tabular/physiocgm_unified_features.csv` (and `.parquet`): 33,434 rows × 116 columns.
- `tabular/physiocgm_targets.csv`: Target-only table (`subject_id`, `window_id`, `timestamp`, `glucose_mg_dl`, `glucose_category`, `glucose_severity`).
- `signals/<subject_id>/<window_id>/{zephyr,e4}/*.npz`: Lossless compressed NumPy archives preserving original sampling frequencies and `Time` arrays (`int64` nanoseconds for `datetime64[ns]`).
- `documentation/feature_dictionary.csv`: Full column-by-column schema, units, extraction methods, and leakage guidance.
- `documentation/dataset_statistics.csv`: Per-subject glycemic distributions and quality metrics.
- `documentation/quality_report.csv`: Per-window missingness flags and warnings.
- `documentation/preprocessing_report.json`: Full row-count reconciliation and missing-value audit.
- `evaluation/split_manifest.csv`: Leakage-free 5-fold subject-grouped CV, cohort holdout, and purged chronological splits.

## 2. Loading Instructions
```python
import pandas as pd

df = pd.read_csv("physiocgm_dataset/tabular/physiocgm_unified_features.csv")
splits = pd.read_csv("physiocgm_dataset/evaluation/split_manifest.csv")
feat_dict = pd.read_csv("physiocgm_dataset/documentation/feature_dictionary.csv")

# Select only eligible predictive features (exclude metadata, targets, and leakage-prone fields)
feature_cols = feat_dict.loc[
    feat_dict["predictive_eligibility"].isin(["eligible_feature", "eligible_feature_or_quality"]),
    "column_name"
].tolist()
```

## 3. Example Regression Workflow (Contemporaneous Glucose Estimation)
```python
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import root_mean_squared_error, mean_absolute_error

merged = df.merge(splits[["window_id", "subject_cv_fold"]], on="window_id")
train = merged[merged["subject_cv_fold"] != 0]
test  = merged[merged["subject_cv_fold"] == 0]

pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", HistGradientBoostingRegressor(random_state=42)),
])
pipe.fit(train[feature_cols], train["glucose_mg_dl"])
preds = pipe.predict(test[feature_cols])
print("RMSE:", root_mean_squared_error(test["glucose_mg_dl"], preds))
print("MAE:", mean_absolute_error(test["glucose_mg_dl"], preds))
```

## 4. Example Classification Workflow (Dysglycemia Detection)
```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# 3-class target: hypo (<70), normal (70-180), hyper (>180)
y_train = train["glucose_category"].replace({"level2_hypo": "hypo", "level1_hypo": "hypo", "level1_hyper": "hyper", "level2_hyper": "hyper"})
y_test  = test["glucose_category"].replace({"level2_hypo": "hypo", "level1_hypo": "hypo", "level1_hyper": "hyper", "level2_hyper": "hyper"})

clf = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
])
clf.fit(train[feature_cols], y_train)
print(classification_report(y_test, clf.predict(test[feature_cols])))
```

## 5. Missing Data & Quality Guidance
- **Never zero-fill missing sensor values.** Missing modalities are explicitly represented as `NaN` in features and `0` in `has_*` flags.
- Empatica E4 is missing in ~7.66% of windows (`has_e4 == 0`), while Zephyr is present in 100% of windows.
- ~1.0% of windows are partial boundary windows (`is_partial_window == 1`, duration `< 240 s`).
- ~13.6% of windows have `low_hr_confidence == 1` (`hr_confidence_mean < 50`), and ECG HRV features are `NaN` when quality/duration thresholds are not met.

## 6. Evaluation & Leakage Prevention
- **Never randomly split windows across train and test.** Adjacent 5-minute windows are strongly autocorrelated.
- Use `subject_cv_fold` (5-fold subject-grouped CV) or `cohort_holdout_split` for cross-subject generalization.
- Use `personalized_chrono_split` (which enforces 30-minute `purge_gap` buffers) for within-subject models.
- **Contemporaneous estimation vs. future prediction**: Features in each row summarize `[timestamp - 300s, timestamp]` to estimate contemporaneous `glucose_mg_dl` at `timestamp`. For future forecasting (e.g., +30 min horizon), shift `glucose_mg_dl` forward within `recording_session_id` without crossing session boundaries.

## 7. Limitations & Privacy Statement
- **Dexcom G5 Clamping**: Dexcom G5 clamps readings `< 40 mg/dL` to `40.0` (`is_glucose_clamped_low == 1`). True underlying interstitial glucose may be lower.
- **CGM vs. Lab Glucose**: CGM estimates interstitial glucose and are not equivalent to laboratory venous blood glucose measurements.
- **Timezone Uncertainty**: Source timestamps in `.pkl` files are timezone-naive local timestamps (`tzinfo=None`).
- **Privacy**: All subject IDs are pseudonymous (`c1s01`–`c2s05`). Real names, device serial numbers, and local host file paths have been excluded from all public-facing outputs.
