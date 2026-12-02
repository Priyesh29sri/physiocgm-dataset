"""
AUDIT 7 — Scientific Documentation Completeness.
Verify every column in unified CSV has a complete feature_dictionary entry with
all required fields: definition, unit, source, extraction_method, missing_convention,
predictive_eligibility, leakage_considerations.
"""
import json
from pathlib import Path
import pandas as pd

OUT_DIR   = Path(r"j:\Physio_net\physiocgm_dataset")
CSV_PATH  = OUT_DIR / "tabular" / "physiocgm_unified_features.csv"
DICT_PATH = OUT_DIR / "documentation" / "feature_dictionary.csv"

results = {"audit": "7_documentation", "passed": [], "failed": [], "warnings": []}

df   = pd.read_csv(CSV_PATH, nrows=1)
fdict = pd.read_csv(DICT_PATH, keep_default_na=False)

csv_cols  = list(df.columns)
dict_cols = list(fdict["column_name"])

REQUIRED_FIELDS = [
    "column_name", "feature_group", "definition", "unit",
    "source_device", "sampling_frequency", "extraction_method",
    "missing_value_convention", "predictive_eligibility", "leakage_considerations"
]

# 1. Check required fields exist
for field in REQUIRED_FIELDS:
    if field not in fdict.columns:
        results["failed"].append(f"feature_dictionary.csv missing required column: '{field}'")
    else:
        results["passed"].append(f"Required field present: '{field}'")

# 2. Every CSV column has a dictionary entry
csv_set  = set(csv_cols)
dict_set = set(dict_cols)
in_csv_not_dict = csv_set - dict_set
in_dict_not_csv = dict_set - csv_set
if in_csv_not_dict:
    results["failed"].append(f"CSV columns NOT in feature_dictionary: {sorted(in_csv_not_dict)}")
else:
    results["passed"].append("Every CSV column has a feature_dictionary entry")
if in_dict_not_csv:
    results["warnings"].append(f"feature_dictionary entries NOT in CSV (orphaned): {sorted(in_dict_not_csv)}")

# 3. Order matches
if dict_cols == csv_cols:
    results["passed"].append("feature_dictionary column order matches CSV column order exactly")
else:
    results["warnings"].append("feature_dictionary column order differs from CSV column order")

# 4. Check for blank/missing required fields per row
for _, row in fdict.iterrows():
    col_name = row["column_name"]
    for field in REQUIRED_FIELDS:
        val = str(row.get(field, "")).strip()
        # "N/A" is an explicit, valid declaration that the field is not applicable
        if not val or val.lower() in ("nan", "none", ""):
            results["failed"].append(f"'{col_name}': field '{field}' is empty/NaN")
        elif val.upper() == "N/A" and field == "sampling_frequency":
            # Acceptable: metadata, derived, target columns have no sensor sampling rate
            pass

# 5. Validate predictive_eligibility is one of the defined values
valid_elig = {
    "eligible_feature", "eligible_feature_or_quality", "eligible_with_caution",
    "quality_flag", "metadata_grouping_only", "target_only",
    "target_metadata_only", "metadata_only"
}
for _, row in fdict.iterrows():
    e = str(row.get("predictive_eligibility","")).strip()
    if e not in valid_elig:
        results["warnings"].append(f"'{row['column_name']}': non-standard predictive_eligibility='{e}'")

# 6. Count features by group
grp_counts = fdict["feature_group"].value_counts()
results["feature_group_counts"] = grp_counts.to_dict()

# 7. Check units are not 'unknown' or empty
empty_units = fdict[fdict["unit"].isna() | (fdict["unit"].astype(str).str.strip() == "")]["column_name"].tolist()
if empty_units:
    results["failed"].append(f"Columns with empty unit field: {empty_units}")
else:
    results["passed"].append("All columns have a unit specified")

# 8. Check extraction_method is not generic placeholder
vague = fdict[fdict["extraction_method"].astype(str).str.lower().isin(["tbd","todo","n/a","na","none"])]["column_name"].tolist()
if vague:
    results["warnings"].append(f"Vague extraction_method in: {vague}")

out_path = OUT_DIR / "documentation" / "audit_7_documentation.json"
with open(out_path, "w") as f:
    json.dump(results, f, indent=2, default=str)
print(json.dumps({
    "passed": len(results["passed"]),
    "failed": len(results["failed"]),
    "warnings": len(results["warnings"]),
    "csv_cols": len(csv_cols),
    "dict_entries": len(dict_cols),
    "in_csv_not_dict": sorted(in_csv_not_dict),
    "in_dict_not_csv": sorted(in_dict_not_csv),
    "feature_group_counts": results.get("feature_group_counts",{}),
    "summary_failed": results["failed"][:10],
}, indent=2))
