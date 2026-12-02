"""
AUDIT 2 — Independent Feature Verification.
Sample 3 windows per subject (first, middle, last).
Recompute features independently from raw pkl and compare vs CSV values.
"""
import json, math, pickle
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import signal as sp_signal

DATA_DIR = Path(r"j:\Physio_net\data")
OUT_DIR  = Path(r"j:\Physio_net\physiocgm_dataset")
CSV_PATH = OUT_DIR / "tabular" / "physiocgm_unified_features.csv"

TOL = 1e-4  # absolute tolerance for float comparison
results = {"audit": "2_feature_verification", "passed": [], "failed": [], "warnings": [], "discrepancies": []}

df = pd.read_csv(CSV_PATH)
df = df.set_index("window_id")

def safe_arr(v): return np.asarray(v, dtype=np.float64)
def finite(a): return a[np.isfinite(a)]

def recompute(d):
    """Independently recompute a subset of features from raw pkl dict."""
    feats = {}
    # ECG
    ecg = finite(safe_arr(d["zephyr"].get("ECG",{}).get("EcgWaveform",[])))
    feats["ecg_mean"] = float(np.mean(ecg)) if ecg.size else math.nan
    feats["ecg_std"]  = float(np.std(ecg))  if ecg.size else math.nan
    feats["ecg_min"]  = float(np.min(ecg))  if ecg.size else math.nan
    feats["ecg_max"]  = float(np.max(ecg))  if ecg.size else math.nan
    feats["ecg_rms"]  = float(np.sqrt(np.mean(ecg**2))) if ecg.size else math.nan
    feats["ecg_valid_sample_count"] = float(ecg.size)

    # Zephyr Summary HR
    z_hr = finite(safe_arr(d["zephyr"].get("Summary",{}).get("HR",[])))
    feats["zephyr_hr_mean"] = float(np.mean(z_hr)) if z_hr.size else math.nan
    feats["zephyr_hr_std"]  = float(np.std(z_hr))  if z_hr.size else math.nan
    feats["hr_confidence_mean"] = float(np.mean(finite(safe_arr(d["zephyr"].get("Summary",{}).get("HRConfidence",[]))))) if finite(safe_arr(d["zephyr"].get("Summary",{}).get("HRConfidence",[]))).size else math.nan

    # Breathing
    br = finite(safe_arr(d["zephyr"].get("Summary",{}).get("BR",[])))
    feats["breathing_rate_mean"] = float(np.mean(br)) if br.size else math.nan
    feats["breathing_rate_std"]  = float(np.std(br))  if br.size else math.nan

    # E4 BVP
    bvp = finite(safe_arr(d["e4"].get("BVP",{}).get("BVP",[])))
    feats["bvp_mean"] = float(np.mean(bvp)) if bvp.size else math.nan
    feats["bvp_std"]  = float(np.std(bvp))  if bvp.size else math.nan
    feats["bvp_rms"]  = float(np.sqrt(np.mean(bvp**2))) if bvp.size else math.nan

    # E4 EDA
    eda = finite(safe_arr(d["e4"].get("EDA",{}).get("EDA",[])))
    feats["eda_mean"]   = float(np.mean(eda)) if eda.size else math.nan
    feats["eda_std"]    = float(np.std(eda))  if eda.size else math.nan
    feats["eda_min"]    = float(np.min(eda))  if eda.size else math.nan
    feats["eda_max"]    = float(np.max(eda))  if eda.size else math.nan
    feats["eda_range"]  = (float(np.max(eda))-float(np.min(eda))) if eda.size else math.nan

    # E4 TEMP
    tmp = finite(safe_arr(d["e4"].get("TEMP",{}).get("TEMP",[])))
    feats["temp_mean"]   = float(np.mean(tmp)) if tmp.size else math.nan
    feats["temp_std"]    = float(np.std(tmp))  if tmp.size else math.nan
    feats["temp_min"]    = float(np.min(tmp))  if tmp.size else math.nan
    feats["temp_max"]    = float(np.max(tmp))  if tmp.size else math.nan

    # E4 HR
    e4hr = finite(safe_arr(d["e4"].get("HR",{}).get("HR",[])))
    feats["e4_hr_mean"] = float(np.mean(e4hr)) if e4hr.size else math.nan
    feats["e4_hr_std"]  = float(np.std(e4hr))  if e4hr.size else math.nan

    # Zephyr Accel magnitude
    zv = finite(safe_arr(d["zephyr"].get("Accel",{}).get("Vertical",[])))
    zl = finite(safe_arr(d["zephyr"].get("Accel",{}).get("Lateral",[])))
    zs = finite(safe_arr(d["zephyr"].get("Accel",{}).get("Sagittal",[])))
    n = min(zv.size, zl.size, zs.size)
    if n > 0:
        zmag = np.sqrt(zv[:n]**2 + zl[:n]**2 + zs[:n]**2)
        feats["zephyr_acc_magnitude_mean"] = float(np.mean(zmag))
        feats["zephyr_acc_magnitude_std"]  = float(np.std(zmag))
        feats["zephyr_acc_vertical_mean"]  = float(np.mean(zv[:n]))
    else:
        feats["zephyr_acc_magnitude_mean"] = math.nan
        feats["zephyr_acc_magnitude_std"]  = math.nan
        feats["zephyr_acc_vertical_mean"]  = math.nan

    # E4 ACC magnitude
    ex = finite(safe_arr(d["e4"].get("ACC",{}).get("x",[])))
    ey = finite(safe_arr(d["e4"].get("ACC",{}).get("y",[])))
    ez = finite(safe_arr(d["e4"].get("ACC",{}).get("z",[])))
    ne = min(ex.size, ey.size, ez.size)
    if ne > 0:
        emag = np.sqrt(ex[:ne]**2 + ey[:ne]**2 + ez[:ne]**2)
        feats["e4_acc_magnitude_mean"] = float(np.mean(emag))
        feats["e4_acc_magnitude_std"]  = float(np.std(emag))
    else:
        feats["e4_acc_magnitude_mean"] = math.nan
        feats["e4_acc_magnitude_std"]  = math.nan

    return feats

subjects = sorted(p.name for p in DATA_DIR.iterdir() if p.is_dir())
n_checked = 0
n_mismatch = 0

for sub in subjects:
    pkl_dir = DATA_DIR / sub / "processed"
    pkl_files = sorted(pkl_dir.glob("*.pkl"), key=lambda p: int(p.stem) if p.stem.isdigit() else 999999)
    # pick first, middle, last
    picks = []
    if pkl_files:
        picks.append(pkl_files[0])
        picks.append(pkl_files[len(pkl_files)//2])
        picks.append(pkl_files[-1])

    for pkl_path in picks:
        idx_num = int(pkl_path.stem) if pkl_path.stem.isdigit() else -1
        wid = f"{sub}_{idx_num:05d}" if idx_num >= 0 else f"{sub}_{pkl_path.stem}"
        if wid not in df.index:
            results["failed"].append(f"{wid}: window_id not found in CSV")
            continue
        with open(pkl_path,"rb") as f:
            d = pickle.load(f)

        recomp = recompute(d)
        csv_row = df.loc[wid]

        for feat, ref_val in recomp.items():
            if feat not in csv_row.index:
                results["warnings"].append(f"{wid}: feature '{feat}' missing from CSV")
                continue
            csv_val = csv_row[feat]
            if math.isnan(ref_val) and (pd.isna(csv_val) or math.isnan(float(csv_val))):
                continue  # both NaN: OK
            if math.isnan(ref_val) != (pd.isna(csv_val) or math.isnan(float(csv_val))):
                results["failed"].append(f"{wid}.{feat}: NaN mismatch ref={ref_val} csv={csv_val}")
                n_mismatch += 1
                continue
            diff = abs(float(ref_val) - float(csv_val))
            rel_tol = max(TOL, abs(ref_val) * 1e-5)
            if diff > rel_tol:
                results["discrepancies"].append({
                    "window_id": wid, "feature": feat,
                    "ref": round(ref_val, 8), "csv": round(float(csv_val), 8),
                    "abs_diff": round(diff, 10)
                })
                n_mismatch += 1
            n_checked += 1

results["total_features_checked"] = n_checked
results["total_mismatches"] = n_mismatch
if n_mismatch == 0:
    results["passed"].append(f"All {n_checked} feature spot-checks passed within tolerance {TOL}")
else:
    results["failed"].append(f"{n_mismatch} feature mismatches in {n_checked} checks")

out_path = OUT_DIR / "documentation" / "audit_2_features.json"
with open(out_path, "w") as f:
    json.dump(results, f, indent=2, default=str)
print(json.dumps({
    "passed": len(results["passed"]),
    "failed": len(results["failed"]),
    "warnings": len(results["warnings"]),
    "features_checked": n_checked,
    "mismatches": n_mismatch,
    "discrepancies": results["discrepancies"][:10],
    "summary_failed": results["failed"],
}, indent=2))

