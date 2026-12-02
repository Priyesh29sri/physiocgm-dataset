"""
AUDIT 1 — Row-level reconciliation.
For every subject: enumerate original .pkl files and cross-check against CSV.
Checks: missing windows, duplicates, duplicate timestamps, ID correctness, glucose match.
"""
import json, math, pickle
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR  = Path(r"j:\Physio_net\data")
OUT_DIR   = Path(r"j:\Physio_net\physiocgm_dataset")
CSV_PATH  = OUT_DIR / "tabular" / "physiocgm_unified_features.csv"

results = {"audit": "1_reconciliation", "passed": [], "failed": [], "warnings": [], "details": {}}

df = pd.read_csv(CSV_PATH, usecols=[
    "subject_id","window_id","source_index","source_file","timestamp","glucose_mg_dl"])

subjects = sorted(p.name for p in DATA_DIR.iterdir() if p.is_dir())
total_pkl = 0
total_csv_rows = 0
all_window_ids = []

for sub in subjects:
    pkl_dir = DATA_DIR / sub / "processed"
    pkl_files = sorted(pkl_dir.glob("*.pkl"), key=lambda p: int(p.stem) if p.stem.isdigit() else 999999)
    sub_csv = df[df["subject_id"] == sub].copy()
    sub_det = {"pkl_count": len(pkl_files), "csv_count": len(sub_csv)}

    # --- Check counts match ---
    if len(pkl_files) != len(sub_csv):
        results["failed"].append(f"{sub}: pkl_count={len(pkl_files)} != csv_count={len(sub_csv)}")

    # --- Collect CSV window IDs ---
    csv_wids = set(sub_csv["window_id"].tolist())
    all_window_ids.extend(sub_csv["window_id"].tolist())

    # --- Duplicate window IDs ---
    dup_wids = sub_csv[sub_csv["window_id"].duplicated()]["window_id"].tolist()
    sub_det["duplicate_window_ids"] = dup_wids
    if dup_wids:
        results["failed"].append(f"{sub}: duplicate window_ids: {dup_wids[:5]}")

    # --- Duplicate timestamps ---
    dup_ts = sub_csv[sub_csv["timestamp"].duplicated()]["timestamp"].tolist()
    sub_det["duplicate_timestamps"] = dup_ts
    if dup_ts:
        results["warnings"].append(f"{sub}: {len(dup_ts)} duplicate timestamps in CSV")

    # --- Spot-check glucose values and subject IDs ---
    n_mismatch_g = 0
    n_wrong_subid = 0
    n_missing_pkl = 0
    checked = 0
    for pkl_path in pkl_files:
        idx_num = int(pkl_path.stem) if pkl_path.stem.isdigit() else -1
        expected_wid = f"{sub}_{idx_num:05d}" if idx_num >= 0 else f"{sub}_{pkl_path.stem}"
        # Check window ID exists in CSV
        if expected_wid not in csv_wids:
            n_missing_pkl += 1
            continue
        # Sample every 50th for glucose cross-check
        if idx_num % 50 == 0:
            with open(pkl_path, "rb") as f:
                orig = pickle.load(f)
            orig_g = float(orig.get("glucose", math.nan))
            csv_row = sub_csv[sub_csv["window_id"] == expected_wid]
            if csv_row.empty:
                n_missing_pkl += 1
                continue
            csv_g = float(csv_row["glucose_mg_dl"].iloc[0])
            if not math.isnan(orig_g) and not math.isnan(csv_g):
                if abs(orig_g - csv_g) > 0.01:
                    n_mismatch_g += 1
            # Check subject_id field
            if str(csv_row["subject_id"].iloc[0]) != sub:
                n_wrong_subid += 1
            checked += 1

    sub_det.update({
        "glucose_mismatches": n_mismatch_g,
        "wrong_subject_id": n_wrong_subid,
        "pkl_missing_from_csv": n_missing_pkl,
        "spot_checked_windows": checked,
    })
    if n_mismatch_g:
        results["failed"].append(f"{sub}: {n_mismatch_g} glucose value mismatches in spot-check")
    if n_wrong_subid:
        results["failed"].append(f"{sub}: {n_wrong_subid} wrong subject_id entries")
    if n_missing_pkl:
        results["failed"].append(f"{sub}: {n_missing_pkl} pkl windows missing from CSV")
    else:
        results["passed"].append(f"{sub}: all pkl files accounted for in CSV")

    total_pkl += len(pkl_files)
    total_csv_rows += len(sub_csv)
    results["details"][sub] = sub_det

# --- Global duplicate window IDs across all subjects ---
all_wids_series = pd.Series(all_window_ids)
global_dups = all_wids_series[all_wids_series.duplicated()].tolist()
if global_dups:
    results["failed"].append(f"GLOBAL duplicate window_ids: {global_dups[:5]}")
else:
    results["passed"].append("No global duplicate window_ids")

# --- Grand totals ---
results["total_pkl"] = total_pkl
results["total_csv_rows"] = total_csv_rows
if total_pkl == total_csv_rows:
    results["passed"].append(f"Row-count reconciliation: {total_pkl} == {total_csv_rows}")
else:
    results["failed"].append(f"Row-count MISMATCH: pkl={total_pkl}, csv={total_csv_rows}")

out_path = OUT_DIR / "documentation" / "audit_1_reconciliation.json"
with open(out_path, "w") as f:
    json.dump(results, f, indent=2, default=str)
print(json.dumps({
    "passed": len(results["passed"]),
    "failed": len(results["failed"]),
    "warnings": len(results["warnings"]),
    "total_pkl": total_pkl,
    "total_csv_rows": total_csv_rows,
    "summary_failed": results["failed"],
    "summary_warnings": results["warnings"],
}, indent=2))

