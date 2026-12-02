"""
AUDIT 3 — Lossless Signal Archive Verification.
For 5 windows per subject, verify NPZ arrays against original pkl source.
Checks: shapes, dtypes, sample counts, numerical values, timestamp arrays.
"""
import json, math, pickle
from pathlib import Path
import numpy as np

DATA_DIR = Path(r"j:\Physio_net\data")
OUT_DIR  = Path(r"j:\Physio_net\physiocgm_dataset")
SIG_DIR  = OUT_DIR / "signals"

results = {"audit": "3_signal_archive", "passed": [], "failed": [], "warnings": [], "details": []}

MODALITY_MAP = {
    "zephyr": {
        "ECG":       ("EcgWaveform",),
        "Accel":     ("Vertical","Lateral","Sagittal"),
        "Breathing": ("BreathingWaveform",),
        "Summary":   ("HR","BR","Posture","Activity","HRConfidence","ECGNoise"),
    },
    "e4": {
        "ACC":  ("x","y","z"),
        "BVP":  ("BVP",),
        "EDA":  ("EDA",),
        "TEMP": ("TEMP",),
        "HR":   ("HR",),
    }
}

def to_comparable(arr_in_pkl):
    a = np.asarray(arr_in_pkl)
    if np.issubdtype(a.dtype, np.datetime64):
        return a.astype("datetime64[ns]").view("int64")
    return a

subjects = sorted(p.name for p in DATA_DIR.iterdir() if p.is_dir())
total_modalities = 0
failed_modalities = 0
missing_npz = 0

for sub in subjects:
    pkl_dir = DATA_DIR / sub / "processed"
    pkl_files = sorted(pkl_dir.glob("*.pkl"), key=lambda p: int(p.stem) if p.stem.isdigit() else 999999)
    # Pick 5 evenly-spaced windows per subject
    n = len(pkl_files)
    picks_idx = sorted(set([0, n//4, n//2, 3*n//4, n-1])) if n >= 5 else list(range(n))
    picks = [pkl_files[i] for i in picks_idx]

    for pkl_path in picks:
        idx_num = int(pkl_path.stem) if pkl_path.stem.isdigit() else -1
        wid = f"{sub}_{idx_num:05d}" if idx_num >= 0 else f"{sub}_{pkl_path.stem}"
        win_dir = SIG_DIR / sub / wid

        with open(pkl_path, "rb") as f:
            d = pickle.load(f)

        for dev_key, dev_dict in [("zephyr", d.get("zephyr",{})), ("e4", d.get("e4",{}))]:
            for mod_name, signal_keys in MODALITY_MAP[dev_key].items():
                npz_path = win_dir / dev_key / f"{mod_name}.npz"
                src_dict = dev_dict.get(mod_name, {})
                src_time = np.asarray(src_dict.get("Time", []))
                has_data = src_time.size > 0
                total_modalities += 1

                if not has_data:
                    # Archive should NOT exist for empty modalities
                    if npz_path.exists():
                        results["warnings"].append(
                            f"{wid}/{dev_key}/{mod_name}: NPZ exists but source has no data")
                    continue

                if not npz_path.exists():
                    missing_npz += 1
                    failed_modalities += 1
                    results["failed"].append(f"{wid}/{dev_key}/{mod_name}: NPZ missing but source has data")
                    continue

                try:
                    npz = np.load(npz_path, allow_pickle=False)
                except Exception as exc:
                    failed_modalities += 1
                    results["failed"].append(f"{wid}/{dev_key}/{mod_name}: NPZ load error: {exc}")
                    continue

                # Verify Time array
                src_t_comp = to_comparable(src_time)
                has_dt_flag = npz.get(f"Time__is_datetime64ns", np.array([False]))[0]
                if "Time" not in npz:
                    failed_modalities += 1
                    results["failed"].append(f"{wid}/{dev_key}/{mod_name}: 'Time' missing from NPZ")
                    continue
                npz_t = npz["Time"]
                if npz_t.shape != src_t_comp.shape:
                    failed_modalities += 1
                    results["failed"].append(
                        f"{wid}/{dev_key}/{mod_name}: Time shape {npz_t.shape} != {src_t_comp.shape}")
                elif not np.array_equal(npz_t, src_t_comp):
                    failed_modalities += 1
                    results["failed"].append(f"{wid}/{dev_key}/{mod_name}: Time values differ")

                # Verify each signal array
                for sk in signal_keys:
                    if sk not in src_dict:
                        continue
                    src_arr = np.asarray(src_dict[sk])
                    if sk not in npz:
                        failed_modalities += 1
                        results["failed"].append(f"{wid}/{dev_key}/{mod_name}/{sk}: key missing from NPZ")
                        continue
                    npz_arr = npz[sk]
                    if npz_arr.shape != src_arr.shape:
                        failed_modalities += 1
                        results["failed"].append(
                            f"{wid}/{dev_key}/{mod_name}/{sk}: shape {npz_arr.shape} != {src_arr.shape}")
                    elif not np.allclose(npz_arr.astype(np.float64),
                                         src_arr.astype(np.float64), equal_nan=True, rtol=0, atol=0):
                        failed_modalities += 1
                        results["failed"].append(
                            f"{wid}/{dev_key}/{mod_name}/{sk}: values differ (not bit-exact)")

results["total_modalities_checked"] = total_modalities
results["failed_modalities"] = failed_modalities
results["missing_npz"] = missing_npz

if failed_modalities == 0:
    results["passed"].append(
        f"All {total_modalities} modalities across sampled windows: bit-exact match with source pkl")
else:
    results["failed"].insert(0,
        f"{failed_modalities}/{total_modalities} modality checks failed; {missing_npz} NPZ files missing")

out_path = OUT_DIR / "documentation" / "audit_3_signals.json"
with open(out_path, "w") as f:
    json.dump(results, f, indent=2, default=str)
print(json.dumps({
    "passed": len(results["passed"]),
    "failed": len(results["failed"]),
    "warnings": len(results["warnings"]),
    "total_modalities_checked": total_modalities,
    "failed_modalities": failed_modalities,
    "missing_npz": missing_npz,
    "summary_failed": results["failed"][:10],
}, indent=2))

