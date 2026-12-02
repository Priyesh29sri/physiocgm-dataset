"""
AUDIT 4 — Target correctness.
Recompute glucose_category, glucose_severity, is_glucose_clamped_low for every row.
Verify no target-derived columns appear in predictive feature set.
"""
import json, math
from pathlib import Path
import pandas as pd
import numpy as np

OUT_DIR  = Path(r"j:\Physio_net\physiocgm_dataset")
CSV_PATH = OUT_DIR / "tabular" / "physiocgm_unified_features.csv"
DICT_PATH= OUT_DIR / "documentation" / "feature_dictionary.csv"

results = {"audit": "4_targets", "passed": [], "failed": [], "warnings": []}

df  = pd.read_csv(CSV_PATH)
fdict = pd.read_csv(DICT_PATH)

def classify(g):
    if math.isnan(g): return ("unknown", -1)
    if g < 54:   return ("level2_hypo", 2)
    if g < 70:   return ("level1_hypo",  1)
    if g <= 180: return ("normal",        0)
    if g <= 250: return ("level1_hyper",  1)
    return ("level2_hyper", 2)

# Recompute labels
df["_ref_cat"] = df["glucose_mg_dl"].apply(lambda g: classify(g)[0])
df["_ref_sev"] = df["glucose_mg_dl"].apply(lambda g: classify(g)[1])
df["_ref_clamp"] = (df["glucose_mg_dl"] == 40.0).astype(int)

# Check glucose_category
cat_mismatch = (df["glucose_category"] != df["_ref_cat"]).sum()
sev_mismatch = (df["glucose_severity"] != df["_ref_sev"]).sum()
clamp_mismatch = (df["is_glucose_clamped_low"] != df["_ref_clamp"]).sum()

if cat_mismatch == 0:
    results["passed"].append(f"glucose_category: all {len(df)} rows correct")
else:
    bad = df[df["glucose_category"] != df["_ref_cat"]][["window_id","glucose_mg_dl","glucose_category","_ref_cat"]].head(5)
    results["failed"].append(f"glucose_category: {cat_mismatch} mismatches. Sample: {bad.to_dict('records')}")

if sev_mismatch == 0:
    results["passed"].append(f"glucose_severity: all {len(df)} rows correct")
else:
    results["failed"].append(f"glucose_severity: {sev_mismatch} mismatches")

if clamp_mismatch == 0:
    results["passed"].append(f"is_glucose_clamped_low: all {len(df)} rows correct")
else:
    results["failed"].append(f"is_glucose_clamped_low: {clamp_mismatch} mismatches")

# --- Check no NaN in glucose_mg_dl ---
nan_g = df["glucose_mg_dl"].isna().sum()
if nan_g == 0:
    results["passed"].append("No NaN values in glucose_mg_dl")
else:
    results["failed"].append(f"{nan_g} NaN in glucose_mg_dl")

# --- Verify target columns are not in eligible predictive feature set ---
target_cols = set(fdict[fdict["predictive_eligibility"].str.contains("target", na=False)]["column_name"])
eligible_cols = set(fdict[fdict["predictive_eligibility"] == "eligible_feature"]["column_name"])
leaking = target_cols & eligible_cols
if not leaking:
    results["passed"].append("No target-derived columns appear in eligible_feature set")
else:
    results["failed"].append(f"TARGET LEAKAGE: target cols in eligible set: {leaking}")

# --- Verify glucose_category and glucose_severity not in eligible set ---
for bad_col in ["glucose_category","glucose_severity","is_glucose_clamped_low"]:
    if bad_col in eligible_cols:
        results["failed"].append(f"LEAKAGE: '{bad_col}' classified as eligible_feature!")
    else:
        results["passed"].append(f"'{bad_col}' correctly excluded from eligible_feature set")

# --- Confirm no future-looking features (timestamp shift, lag features) ---
future_suspicious = [c for c in df.columns if any(x in c.lower() for x in ["next_","future_","lag_","shift_","t+"])]
if future_suspicious:
    results["failed"].append(f"Suspicious future-looking column names: {future_suspicious}")
else:
    results["passed"].append("No future-looking feature column names detected")

# --- Glucose value range sanity ---
g = df["glucose_mg_dl"]
out_of_range = ((g < 40) | (g > 600)).sum()
if out_of_range == 0:
    results["passed"].append(f"All glucose values in plausible range [40, 600] mg/dL")
else:
    results["warnings"].append(f"{out_of_range} glucose values outside plausible range")

out_path = OUT_DIR / "documentation" / "audit_4_targets.json"
with open(out_path, "w") as f:
    json.dump(results, f, indent=2, default=str)
print(json.dumps({
    "passed": len(results["passed"]),
    "failed": len(results["failed"]),
    "warnings": len(results["warnings"]),
    "cat_mismatch": int(cat_mismatch),
    "sev_mismatch": int(sev_mismatch),
    "clamp_mismatch": int(clamp_mismatch),
    "nan_glucose": int(nan_g),
    "summary_failed": results["failed"],
    "summary_passed": results["passed"],
}, indent=2))

