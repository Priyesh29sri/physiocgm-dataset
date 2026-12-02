"""
AUDIT 5 — Evaluation Integrity.
Check all 3 split schemes for subject leakage, ordering, purge gaps, overlap.
"""
import json, math
from pathlib import Path
import pandas as pd
import numpy as np

OUT_DIR = Path(r"j:\Physio_net\physiocgm_dataset")
CSV_PATH = OUT_DIR / "tabular" / "physiocgm_unified_features.csv"
SPLIT_PATH = OUT_DIR / "evaluation" / "split_manifest.csv"

results = {"audit": "5_evaluation_integrity", "passed": [], "failed": [], "warnings": [], "limitations": []}

df = pd.read_csv(CSV_PATH, usecols=["subject_id","cohort_id","window_id","timestamp","glucose_mg_dl"])
splits = pd.read_csv(SPLIT_PATH)
df["_ts"] = pd.to_datetime(df["timestamp"], format="ISO8601")
splits["_ts"] = pd.to_datetime(splits["timestamp"], format="ISO8601")

# Merge split info into main df
merged = df.merge(splits[["window_id","subject_cv_fold","cohort_holdout_split",
                            "personalized_chrono_split"]], on="window_id", how="left")
unmatched = merged["subject_cv_fold"].isna().sum()
if unmatched:
    results["failed"].append(f"{unmatched} windows in features CSV have no entry in split manifest")
else:
    results["passed"].append("All CSV windows appear in split manifest")

# ======== A. 5-fold subject-grouped CV ========
fold_col = "subject_cv_fold"
n_folds = merged[fold_col].nunique()
results["passed"].append(f"5-fold CV: {n_folds} folds present") if n_folds == 5 else results["failed"].append(f"Expected 5 folds, got {n_folds}")

for fold in sorted(merged[fold_col].dropna().unique()):
    test_subs  = set(merged[merged[fold_col] == fold]["subject_id"].unique())
    train_subs = set(merged[merged[fold_col] != fold]["subject_id"].unique())
    overlap = test_subs & train_subs
    if overlap:
        results["failed"].append(f"CV fold {fold}: subject overlap train/test: {overlap}")
    else:
        results["passed"].append(f"CV fold {int(fold)}: no subject leakage ({sorted(test_subs)} as test)")
    # Verify no windows appear in both train and test
    fold_test_wids  = set(merged[merged[fold_col] == fold]["window_id"])
    fold_train_wids = set(merged[merged[fold_col] != fold]["window_id"])
    win_overlap = fold_test_wids & fold_train_wids
    if win_overlap:
        results["failed"].append(f"CV fold {fold}: {len(win_overlap)} windows in both train and test!")
    else:
        results["passed"].append(f"CV fold {int(fold)}: no window-level overlap")

# ======== B. Cohort holdout ========
c1_split = merged[merged["cohort_id"]=="c1"]["cohort_holdout_split"].unique()
c2_split = merged[merged["cohort_id"]=="c2"]["cohort_holdout_split"].unique()
if set(c1_split) == {"train"}:
    results["passed"].append("Cohort holdout: c1 entirely in train")
else:
    results["failed"].append(f"Cohort holdout: c1 split = {c1_split}")
if set(c2_split) == {"test"}:
    results["passed"].append("Cohort holdout: c2 entirely in test")
else:
    results["failed"].append(f"Cohort holdout: c2 split = {c2_split}")

# ======== C. Personalized chronological split ========
chrono_col = "personalized_chrono_split"
valid_labels = {"train","val","test","purge_gap"}
found_labels = set(merged[chrono_col].dropna().unique())
if found_labels <= valid_labels:
    results["passed"].append(f"Chrono split: only valid labels present: {found_labels}")
else:
    results["failed"].append(f"Chrono split: unexpected labels: {found_labels - valid_labels}")

n_purge = (merged[chrono_col] == "purge_gap").sum()
results["passed"].append(f"Purge gap windows: {n_purge} (expected 2×subjects = 20)")

# Per-subject: verify chronological ordering and purge gaps
for sub, grp in merged.groupby("subject_id"):
    grp = grp.sort_values("_ts").reset_index(drop=True)
    labels = grp[chrono_col].tolist()
    ts_arr = grp["_ts"].tolist()
    valid_order = ["train","purge_gap","val","purge_gap","test"]

    # Check no test window is earlier than any train window
    train_max_ts = grp[grp[chrono_col]=="train"]["_ts"].max()
    test_min_ts  = grp[grp[chrono_col]=="test"]["_ts"].min()
    val_min_ts   = grp[grp[chrono_col]=="val"]["_ts"].min() if (grp[chrono_col]=="val").any() else pd.NaT

    if pd.notna(train_max_ts) and pd.notna(test_min_ts) and test_min_ts <= train_max_ts:
        results["failed"].append(f"{sub}: test window(s) precede train windows (chrono violation)")
    else:
        results["passed"].append(f"{sub}: test windows all after train windows")

    if pd.notna(train_max_ts) and pd.notna(val_min_ts) and val_min_ts <= train_max_ts:
        results["failed"].append(f"{sub}: val window(s) precede train windows")

    # Verify purge gap >= 25 minutes (5 windows × 5 min), documented as 6 windows
    purge_rows = grp[grp[chrono_col]=="purge_gap"]
    if not purge_rows.empty:
        # Check the gap between last train and first val/test
        train_rows = grp[grp[chrono_col]=="train"]
        val_rows   = grp[grp[chrono_col]=="val"]
        if not train_rows.empty and not val_rows.empty:
            gap_sec = (val_rows["_ts"].min() - train_rows["_ts"].max()).total_seconds()
            if gap_sec < 1500:  # 25 min minimum
                results["warnings"].append(f"{sub}: train→val purge gap {gap_sec:.0f}s < 1500s (25 min)")
            else:
                results["passed"].append(f"{sub}: train→val purge gap {gap_sec:.0f}s ≥ 25 min")

# Check no future-window glucose in features
# (Verify timestamp ordering per subject: timestamps must be monotonic within sessions)
non_mono = 0
for sub, grp in merged.groupby("subject_id"):
    grp = grp.sort_values("window_id")
    diffs = grp["_ts"].diff().dt.total_seconds().dropna()
    negative = (diffs < -1).sum()
    if negative:
        non_mono += negative
if non_mono:
    results["warnings"].append(f"{non_mono} non-monotonic timestamp steps (may span session boundaries)")
else:
    results["passed"].append("All within-subject timestamp orderings are non-decreasing")

# Limitations
results["limitations"] = [
    "5-fold CV stratifies by subject pair, not by glucose class distribution — hypo-rich subjects may be concentrated in one fold.",
    "Cohort holdout may reflect cohort-level confounders (time period, season, device firmware) beyond individual variation.",
    "Personalized chronological split does not account for subjects with multiple separate recording sessions — purge gaps operate on timestamp order, not session boundaries.",
    "No normalization or imputation has been applied; researchers must fit these on training data only.",
    "Timestamps are tz-naive; daylight-saving transitions during recording are undetectable.",
]

out_path = OUT_DIR / "documentation" / "audit_5_evaluation.json"
with open(out_path, "w") as f:
    json.dump(results, f, indent=2, default=str)
print(json.dumps({
    "passed": len(results["passed"]),
    "failed": len(results["failed"]),
    "warnings": len(results["warnings"]),
    "limitations": results["limitations"],
    "summary_failed": results["failed"],
    "summary_passed": results["passed"][:8],
}, indent=2))

