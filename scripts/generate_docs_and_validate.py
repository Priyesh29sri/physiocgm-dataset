"""
Generate feature_dictionary.csv, README.md, and run full Validation & QA checks
for physiocgm_dataset/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(r"j:\Physio_net")
OUT_DIR = ROOT_DIR / "physiocgm_dataset"


def build_feature_dictionary(columns: list[str]) -> pd.DataFrame:
    meta_specs = {
        "subject_id": ("metadata", "Pseudonymous participant identifier (c1s01-c2s05)", "categorical", "study_protocol", "N/A", "Direct from directory/subject ID", "never_missing", "metadata_grouping_only", "Use only for group splitting; never as a model input feature."),
        "cohort_id": ("metadata", "Recruitment cohort identifier (c1 or c2)", "categorical", "study_protocol", "N/A", "Prefix of subject_id", "never_missing", "metadata_grouping_only", "Use only for cohort-level evaluation/stratification."),
        "window_id": ("metadata", "Globally unique deterministic window ID (<subject_id>_<5-digit_index>)", "string", "derived", "N/A", "Formatted from subject_id and source pkl filename", "never_missing", "metadata_grouping_only", "Identifier only; not predictive."),
        "source_index": ("metadata", "Original Index field from processed pickle file", "integer_float", "dexcom_cgm_aligned", "N/A", "Direct from pkl['Index']", "NaN if absent", "metadata_grouping_only", "Traceability reference only."),
        "source_file": ("metadata", "Relative path to original processed pickle file", "string", "dataset_archive", "N/A", "Relative path <subject_id>/processed/<file>.pkl", "never_missing", "metadata_grouping_only", "Traceability only; contains no PII or host paths."),
        "signal_archive_path": ("metadata", "Relative path to lossless NPZ signal archive directory", "string", "signal_archive", "N/A", "signals/<subject_id>/<window_id>", "never_missing", "metadata_grouping_only", "Reference to lossless raw waveforms."),
        "timestamp": ("metadata", "CGM reading timestamp marking end of 300s window (ISO 8601, tz-naive local time)", "ISO8601_string", "dexcom_g5", "1/300 Hz", "Direct from pkl['Timestamp']", "never_missing", "metadata_grouping_only", "Never use raw timestamp as model feature; timezone is local/unspecified."),
        "window_start": ("metadata", "Earliest sensor sample timestamp in window (ISO 8601, tz-naive)", "ISO8601_string", "zephyr_e4", "N/A", "min(Time) across all non-empty modalities", "empty_string_if_no_signals", "metadata_grouping_only", "Metadata only."),
        "window_end": ("metadata", "Latest sensor sample timestamp in window (ISO 8601, tz-naive)", "ISO8601_string", "zephyr_e4", "N/A", "max(Time) across all non-empty modalities", "empty_string_if_no_signals", "metadata_grouping_only", "Metadata only."),
        "duration_seconds": ("metadata", "Observed span from window_start to window_end", "seconds", "zephyr_e4", "N/A", "(window_end - window_start).total_seconds()", "0.0_if_no_signals", "quality_flag", "Reflects actual window coverage."),
        "expected_duration_seconds": ("metadata", "Nominal window duration", "seconds", "study_protocol", "N/A", "Constant 300.0", "never_missing", "metadata_grouping_only", "Constant reference value."),
        "window_completeness_ratio": ("metadata", "Observed duration divided by 300.0s, capped at 1.0", "ratio_[0,1]", "derived", "N/A", "min(duration_seconds / 300.0, 1.0)", "0.0_if_no_signals", "quality_flag", "Safe quality weight/filter."),
        "recording_session_id": ("metadata", "Inferred contiguous recording session ID (>15 min gap starts new session)", "string", "derived", "N/A", "Cumulative sum of inter-window gaps > 900s per subject", "never_missing", "metadata_grouping_only", "Use for session-level diagnostics; inferred from timestamps."),
        "glucose_mg_dl": ("target", "Continuous glucose monitoring (CGM) estimated glucose value", "mg/dL", "dexcom_g5", "1/300 Hz", "Direct from pkl['glucose']; low values clamped at 40 mg/dL by device", "NaN_if_missing", "target_only", "PRIMARY TARGET. Never include in X; not equivalent to lab blood glucose."),
        "glucose_category": ("target", "Clinical 5-class glycemic category derived from glucose_mg_dl", "categorical", "dexcom_g5", "1/300 Hz", "level2_hypo(<54), level1_hypo(54-69), normal(70-180), level1_hyper(181-250), level2_hyper(>250)", "unknown_if_NaN", "target_only", "DERIVED TARGET. Never use as predictive feature."),
        "glucose_severity": ("target", "Ordinal dysglycemia severity (0=normal, 1=level1, 2=level2)", "integer_{0,1,2}", "dexcom_g5", "1/300 Hz", "0 for 70-180; 1 for 54-69 or 181-250; 2 for <54 or >250", "-1_if_NaN", "target_only", "DERIVED TARGET. Never use as predictive feature."),
        "is_glucose_clamped_low": ("target", "Indicator that glucose_mg_dl == 40.0 (Dexcom G5 lower floor)", "binary_{0,1}", "dexcom_g5", "1/300 Hz", "1 if glucose_mg_dl == 40.0 else 0", "never_missing", "target_metadata_only", "TARGET METADATA. Do NOT use as input feature."),
        "hour_of_day": ("temporal", "Hour of day from window timestamp (0-23)", "hour", "derived_from_timestamp", "1/300 Hz", "timestamp.hour", "never_missing", "eligible_with_caution", "Circadian context; verify whether model should rely on time-of-day vs physiology."),
        "day_of_week": ("temporal", "Day of week from window timestamp (0=Mon..6=Sun)", "day_index", "derived_from_timestamp", "1/300 Hz", "timestamp.dayofweek", "never_missing", "eligible_with_caution", "May overfit to short recording spans per subject."),
        "time_of_day_sin": ("temporal", "Sine encoding of time of day", "dimensionless_[-1,1]", "derived_from_timestamp", "1/300 Hz", "sin(2*pi*seconds_since_midnight/86400)", "never_missing", "eligible_with_caution", "Smooth circadian feature; no future leakage."),
        "time_of_day_cos": ("temporal", "Cosine encoding of time of day", "dimensionless_[-1,1]", "derived_from_timestamp", "1/300 Hz", "cos(2*pi*seconds_since_midnight/86400)", "never_missing", "eligible_with_caution", "Smooth circadian feature; no future leakage."),
    }

    rows = []
    for col in columns:
        if col in meta_specs:
            grp, dfn, unit, dev, fs, meth, miss, elig, leak = meta_specs[col]
        elif col.startswith("ecg_hrv_") or col in ("ecg_mean_nn_ms", "ecg_valid_nn_count"):
            grp = "zephyr_ecg_hrv"
            dev, fs = "zephyr_bioharness", "250 Hz"
            meth = "Pan-Tompkins-style 5-18Hz bandpass + adaptive peak detection + NN artifact filter (300-2000ms, +/-25% median); computed only when >=60s ECG and HRConfidence>=50"
            unit = "ms" if col.endswith("_ms") else "count"
            dfn = f"ECG-derived {col.replace('ecg_', '').replace('_', ' ')}"
            miss = "NaN if <60s ECG, <20 valid NN intervals, or HRConfidence<50"
            elig = "eligible_feature"
            leak = "Computed strictly within 300s window; impute using training-fold statistics only."
        elif col.startswith("ecg_noise"):
            grp, dev, fs = "zephyr_summary", "zephyr_bioharness", "1 Hz"
            unit = "zephyr_noise_index"
            dfn = "Mean Zephyr ECGNoise metric over window"
            meth = "Arithmetic mean of finite Summary.ECGNoise samples"
            miss = "NaN if Summary missing"
            elig = "eligible_feature_or_quality"
            leak = "Within-window only."
        elif col.startswith("ecg_"):
            grp, dev, fs = "zephyr_ecg", "zephyr_bioharness", "250 Hz"
            unit = "count" if "count" in col else ("ratio_[0,1]" if "ratio" in col else "raw_ADC_counts")
            dfn = f"Zephyr ECG waveform {col.replace('ecg_', '').replace('_', ' ')}"
            meth = "Summary statistic over finite EcgWaveform samples in window (unfiltered)"
            miss = "NaN if ECG missing (except count=0, missing_ratio=1.0)"
            elig = "eligible_feature"
            leak = "Normalize per-subject or using training-fold stats only."
        elif col.startswith("zephyr_hr_") or col.startswith("hr_confidence_") or col in ("zephyr_posture_mean", "zephyr_activity_mean"):
            grp, dev, fs = "zephyr_summary", "zephyr_bioharness", "1 Hz"
            unit = "bpm" if "hr_" in col and "confidence" not in col else ("percent_[0,100]" if "confidence" in col else ("degrees" if "posture" in col else "VMU_g"))
            dfn = f"Zephyr Summary {col.replace('zephyr_', '').replace('_', ' ')}"
            meth = "Window statistic over finite Zephyr Summary samples"
            miss = "NaN if Summary missing"
            elig = "quality_flag" if "confidence" in col else "eligible_feature"
            leak = "Within-window only; note HR=0 occurs during off-body/low-confidence periods."
        elif col.startswith("breathing_"):
            grp, dev = "zephyr_respiration", "zephyr_bioharness"
            fs = "1 Hz" if col.startswith("breathing_rate_") else "25 Hz"
            unit = "breaths_per_min" if "rate" in col else ("ratio_[0,1]" if "ratio" in col else "raw_ADC_counts")
            dfn = f"Zephyr respiration {col.replace('breathing_', '').replace('_', ' ')}"
            meth = "Window statistic over Summary.BR or BreathingWaveform"
            miss = "NaN if modality missing"
            elig = "eligible_feature"
            leak = "Within-window only; normalize using training-fold stats."
        elif col.startswith("zephyr_acc_"):
            grp, dev, fs = "zephyr_accel", "zephyr_bioharness", "100 Hz"
            unit = "raw_ADC_counts_with_gravity"
            dfn = f"Zephyr chest accelerometer {col.replace('zephyr_acc_', '').replace('_', ' ')}"
            meth = "Axis mean or Euclidean magnitude sqrt(V^2+L^2+S^2) over raw 100Hz counts (includes gravity, unfiltered)"
            miss = "NaN if zephyr.Accel missing"
            elig = "eligible_feature"
            leak = "Within-window only."
        elif col.startswith("bvp_"):
            grp, dev, fs = "e4_bvp", "empatica_e4", "64 Hz"
            unit = "ratio_[0,1]" if "ratio" in col else "arbitrary_PPG_units"
            dfn = f"Empatica E4 BVP {col.replace('bvp_', '').replace('_', ' ')}"
            meth = "Window statistic over finite E4 BVP samples"
            miss = "NaN if E4 BVP missing (~7.67% of windows)"
            elig = "eligible_feature"
            leak = "Within-window only; impute missing E4 using training-fold stats."
        elif col.startswith("e4_hr_"):
            grp, dev, fs = "e4_hr", "empatica_e4", "1 Hz"
            unit = "bpm"
            dfn = f"Empatica E4 heart rate {col.replace('e4_hr_', '').replace('_', ' ')}"
            meth = "Window statistic over E4 HR (kept distinct from Zephyr HR)"
            miss = "NaN if E4 HR missing"
            elig = "eligible_feature"
            leak = "Within-window only."
        elif col.startswith("eda_"):
            grp, dev, fs = "e4_eda", "empatica_e4", "4 Hz"
            unit = "uS/sec" if col == "eda_slope" else ("count" if col == "eda_peak_count" else ("ratio_[0,1]" if "ratio" in col else "microsiemens_uS"))
            meth = "0.05Hz Butterworth lowpass tonic/phasic decomposition + SCR peak detection (height>=0.01uS, dist>=1s)" if any(x in col for x in ("tonic", "phasic", "peak")) else "Window statistic or OLS slope over finite E4 EDA samples"
            dfn = f"Empatica E4 EDA {col.replace('eda_', '').replace('_', ' ')}"
            miss = "NaN if E4 EDA missing"
            elig = "eligible_feature"
            leak = "Within-window only."
        elif col.startswith("temp_"):
            grp, dev, fs = "e4_temp", "empatica_e4", "4 Hz"
            unit = "degC/sec" if col == "temp_slope" else "degC"
            dfn = f"Empatica E4 skin temperature {col.replace('temp_', '').replace('_', ' ')}"
            meth = "Window statistic or OLS slope over finite E4 TEMP samples"
            miss = "NaN if E4 TEMP missing"
            elig = "eligible_feature"
            leak = "Within-window only."
        elif col.startswith("e4_acc_"):
            grp, dev, fs = "e4_accel", "empatica_e4", "32 Hz"
            unit = "raw_1_64_g_with_gravity"
            dfn = f"Empatica E4 wrist accelerometer {col.replace('e4_acc_', '').replace('_', ' ')}"
            meth = "Axis mean or Euclidean magnitude sqrt(x^2+y^2+z^2) over raw 1/64 g units (includes gravity, unfiltered)"
            miss = "NaN if E4 ACC missing"
            elig = "eligible_feature"
            leak = "Within-window only."
        else:
            grp, dev, fs = "quality_flag", "derived", "N/A"
            unit = "score_[0,1]" if col == "signal_quality_score" else "binary_{0,1}"
            dfn = f"Explicit signal availability or quality indicator: {col}"
            meth = "Composite weighted score (0.4*completeness + 0.3*hr_conf + 0.15*has_e4 + 0.15*(1-hr_flatline))" if col == "signal_quality_score" else "Deterministic threshold/presence check"
            miss = "never_missing"
            elig = "quality_flag"
            leak = "Safe for filtering, weighting, or missingness-aware modeling."

        rows.append({
            "column_name": col,
            "feature_group": grp,
            "definition": dfn,
            "unit": unit,
            "source_device": dev,
            "sampling_frequency": fs,
            "extraction_method": meth,
            "missing_value_convention": miss,
            "predictive_eligibility": elig,
            "leakage_considerations": leak,
        })
    return pd.DataFrame(rows)


def write_readme(report: dict, stats_df: pd.DataFrame, feat_df: pd.DataFrame) -> None:
    readme = f"""# PhysioCGM Unified Research Dataset (v{report['processing_version']})

## 1. Dataset Description
A privacy-preserving, ML-ready, multimodal physiological and continuous glucose monitoring (CGM) dataset built from **10 pseudonymous subjects** across two cohorts (`c1s01`–`c1s05`, `c2s01`–`c2s05`), totaling **{report['exported_window_count']:,} synchronized 300-second windows**.

Each row in `tabular/physiocgm_unified_features.csv` corresponds to **one original subject-window observation** (`[window_start, window_end]` immediately preceding the CGM `timestamp`), paired with a lossless `.npz` waveform archive under `signals/<subject_id>/<window_id>/`.

### Directory Layout
- `tabular/physiocgm_unified_features.csv` (and `.parquet`): {report['exported_window_count']:,} rows × {report['missing_values_summary']['total_columns']} columns.
- `tabular/physiocgm_targets.csv`: Target-only table (`subject_id`, `window_id`, `timestamp`, `glucose_mg_dl`, `glucose_category`, `glucose_severity`).
- `signals/<subject_id>/<window_id>/{{zephyr,e4}}/*.npz`: Lossless compressed NumPy archives preserving original sampling frequencies and `Time` arrays (`int64` nanoseconds for `datetime64[ns]`).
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
y_train = train["glucose_category"].replace({{"level2_hypo": "hypo", "level1_hypo": "hypo", "level1_hyper": "hyper", "level2_hyper": "hyper"}})
y_test  = test["glucose_category"].replace({{"level2_hypo": "hypo", "level1_hypo": "hypo", "level1_hyper": "hyper", "level2_hyper": "hyper"}})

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
"""
    (OUT_DIR / "documentation" / "README.md").write_text(readme, encoding="utf-8")


def validate() -> int:
    csv_path = OUT_DIR / "tabular" / "physiocgm_unified_features.csv"
    pq_path = OUT_DIR / "tabular" / "physiocgm_unified_features.parquet"
    tgt_path = OUT_DIR / "tabular" / "physiocgm_targets.csv"
    split_path = OUT_DIR / "evaluation" / "split_manifest.csv"
    stats_path = OUT_DIR / "documentation" / "dataset_statistics.csv"
    rep_path = OUT_DIR / "documentation" / "preprocessing_report.json"

    df = pd.read_csv(csv_path)
    tgt = pd.read_csv(tgt_path)
    splits = pd.read_csv(split_path)
    stats_df = pd.read_csv(stats_path)
    with open(rep_path, "r", encoding="utf-8") as f:
        report = json.load(f)

    # Generate feature_dictionary.csv and README.md
    fdict = build_feature_dictionary(list(df.columns))
    fdict.to_csv(OUT_DIR / "documentation" / "feature_dictionary.csv", index=False)
    write_readme(report, stats_df, fdict)

    # --- Validation Assertions ---
    errors = []
    if df["subject_id"].nunique() != 10:
        errors.append(f"Expected 10 subjects, got {df['subject_id'].nunique()}")
    if report["original_window_count"] != report["exported_window_count"] + report["excluded_window_count"] + report["failed_window_count"]:
        errors.append("Row-count reconciliation failed!")
    if len(df) != report["exported_window_count"]:
        errors.append(f"CSV row count {len(df)} != report {report['exported_window_count']}")
    if df["window_id"].duplicated().any():
        errors.append("Duplicate window_id found!")
    if len(tgt) != len(df) or len(splits) != len(df):
        errors.append("Row count mismatch across unified CSV, targets CSV, and split manifest!")
    if df["glucose_mg_dl"].isna().any():
        errors.append("Found NaN in glucose_mg_dl!")
    try:
        pd.to_datetime(df["timestamp"], format="ISO8601")
    except Exception as exc:
        errors.append(f"Invalid ISO8601 timestamps: {exc}")
    if list(fdict["column_name"]) != list(df.columns):
        errors.append("feature_dictionary.csv columns do not match unified CSV columns!")

    # Privacy scan across documentation & tabular headers/samples
    for check_p in [csv_path, tgt_path, split_path, OUT_DIR / "documentation" / "README.md", OUT_DIR / "documentation" / "feature_dictionary.csv"]:
        head_txt = check_p.read_text(encoding="utf-8", errors="replace")[:50000]
        for forbidden in ("STUDENT", "C:\\Users", "j:\\Physio_net"):
            if forbidden.lower() in head_txt.lower():
                errors.append(f"Privacy/path leak '{forbidden}' found in {check_p.name}")

    # Verify parquet loads cleanly
    df_pq = pd.read_parquet(pq_path)
    if df_pq.shape != df.shape:
        errors.append(f"Parquet shape {df_pq.shape} != CSV shape {df.shape}")

    print("=== VALIDATION SUMMARY ===")
    print(f"Errors: {len(errors)}")
    for e in errors:
        print("  ERROR:", e)
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} cols")
    print(f"Reconciliation: {report['original_window_count']} = {report['exported_window_count']} + {report['excluded_window_count']} + {report['failed_window_count']}")
    print("\n=== GLUCOSE CATEGORY DISTRIBUTION ===")
    print(df["glucose_category"].value_counts().to_string())
    print("\n=== FIRST 10 ROWS (KEY COLUMNS) ===")
    preview_cols = ["subject_id", "window_id", "timestamp", "duration_seconds", "glucose_mg_dl", "glucose_category", "zephyr_hr_mean", "e4_hr_mean", "eda_mean", "temp_mean", "has_e4", "signal_quality_score"]
    print(df[preview_cols].head(10).to_string(index=False))

    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(validate())

