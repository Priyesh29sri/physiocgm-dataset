"""
Build the Privacy-Preserving, Research-Grade PhysioCGM Unified Dataset.

Processes all 10 subjects (c1s01-c1s05, c2s01-c2s05) from data/<subject>/processed/*.pkl
in deterministic, resumable batches, producing:
  - physiocgm_dataset/tabular/physiocgm_unified_features.csv (+ .parquet)
  - physiocgm_dataset/tabular/physiocgm_targets.csv
  - physiocgm_dataset/signals/<subject_id>/<window_id>/{zephyr,e4}/*.npz
  - physiocgm_dataset/documentation/{feature_dictionary.csv,dataset_statistics.csv,
        quality_report.csv,preprocessing_report.json,README.md}
  - physiocgm_dataset/evaluation/split_manifest.csv
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import pickle
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import signal as sp_signal

PROCESSING_VERSION = "1.0.0"
EXPECTED_DURATION_SEC = 300.0
EXPECTED_SAMPLES = {
    ("zephyr", "ECG"): 300 * 250,
    ("zephyr", "Accel"): 300 * 100,
    ("zephyr", "Breathing"): 300 * 25,
    ("zephyr", "Summary"): 300 * 1,
    ("e4", "BVP"): 300 * 64,
    ("e4", "ACC"): 300 * 32,
    ("e4", "EDA"): 300 * 4,
    ("e4", "TEMP"): 300 * 4,
    ("e4", "HR"): 300 * 1,
}

ROOT_DIR = Path(r"j:\Physio_net")
DATA_DIR = ROOT_DIR / "data"
OUT_DIR = ROOT_DIR / "physiocgm_dataset"
CHECKPOINT_DIR = OUT_DIR / "_checkpoints"


def _safe_float_array(arr: Any) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 0:
        return a
    return a[np.isfinite(a)]


def _basic_stats(arr: np.ndarray) -> dict[str, float]:
    if arr.size == 0:
        return {
            "mean": math.nan,
            "std": math.nan,
            "min": math.nan,
            "max": math.nan,
            "median": math.nan,
            "rms": math.nan,
            "range": math.nan,
        }
    vmin = float(np.min(arr))
    vmax = float(np.max(arr))
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": vmin,
        "max": vmax,
        "median": float(np.median(arr)),
        "rms": float(np.sqrt(np.mean(arr * arr))),
        "range": vmax - vmin,
    }


def _linear_slope(arr: np.ndarray, fs: float) -> float:
    if arr.size < 2 or np.std(arr) == 0.0:
        return 0.0 if arr.size >= 2 else math.nan
    t = np.arange(arr.size, dtype=np.float64) / fs
    t_centered = t - np.mean(t)
    denom = float(np.dot(t_centered, t_centered))
    if denom == 0.0:
        return math.nan
    return float(np.dot(t_centered, arr - np.mean(arr)) / denom)


def _compute_ecg_hrv(ecg: np.ndarray, fs: float = 250.0) -> dict[str, float]:
    """Validated Pan-Tompkins-style R-peak detection & NN-interval HRV."""
    nan_res = {
        "ecg_hrv_rmssd_ms": math.nan,
        "ecg_hrv_sdnn_ms": math.nan,
        "ecg_mean_nn_ms": math.nan,
        "ecg_valid_nn_count": 0.0,
    }
    # Require >= 60 s of valid signal and non-flatline amplitude
    if ecg.size < int(60 * fs) or np.std(ecg) < 1e-6:
        return nan_res
    try:
        nyq = 0.5 * fs
        b, a = sp_signal.butter(3, [5.0 / nyq, 18.0 / nyq], btype="bandpass")
        filtered = sp_signal.filtfilt(b, a, ecg - np.mean(ecg))
        diff_sq = np.diff(filtered, prepend=filtered[0]) ** 2
        win = max(1, int(0.15 * fs))
        integrated = np.convolve(diff_sq, np.ones(win) / win, mode="same")

        prom = max(float(np.percentile(integrated, 75)) * 0.5, float(np.std(integrated)) * 0.5)
        if prom <= 0:
            return nan_res
        peaks, _ = sp_signal.find_peaks(
            integrated,
            distance=int(0.30 * fs),  # max 200 bpm
            prominence=prom,
        )
        if peaks.size < 25:
            return nan_res

        rr_ms = np.diff(peaks) * (1000.0 / fs)
        # Physiological bounds: 300 ms (200 bpm) to 2000 ms (30 bpm)
        phys_mask = (rr_ms >= 300.0) & (rr_ms <= 2000.0)
        rr_phys = rr_ms[phys_mask]
        if rr_phys.size < 20:
            return nan_res

        # Artifact rejection: within 25% of median NN interval
        med_nn = float(np.median(rr_phys))
        clean_nn = rr_phys[np.abs(rr_phys - med_nn) <= 0.25 * med_nn]
        if clean_nn.size < 20:
            return nan_res

        diff_nn = np.diff(clean_nn)
        rmssd = float(np.sqrt(np.mean(diff_nn ** 2)))
        sdnn = float(np.std(clean_nn, ddof=1))
        mean_nn = float(np.mean(clean_nn))
        return {
            "ecg_hrv_rmssd_ms": rmssd,
            "ecg_hrv_sdnn_ms": sdnn,
            "ecg_mean_nn_ms": mean_nn,
            "ecg_valid_nn_count": float(clean_nn.size),
        }
    except Exception:
        return nan_res


def _compute_eda_components(eda: np.ndarray, fs: float = 4.0) -> dict[str, float]:
    """Decompose EDA into tonic (low-pass <=0.05 Hz) and phasic components."""
    nan_res = {
        "eda_tonic_mean": math.nan,
        "eda_phasic_mean": math.nan,
        "eda_peak_count": math.nan,
        "eda_peak_amplitude_mean": math.nan,
    }
    if eda.size < 40:  # >= 10 seconds at 4 Hz
        return nan_res
    if np.std(eda) < 1e-8:
        return {
            "eda_tonic_mean": float(np.mean(eda)),
            "eda_phasic_mean": 0.0,
            "eda_peak_count": 0.0,
            "eda_peak_amplitude_mean": math.nan,
        }
    try:
        nyq = 0.5 * fs
        b, a = sp_signal.butter(2, 0.05 / nyq, btype="lowpass")
        padlen = min(len(eda) - 1, 3 * max(len(a), len(b)))
        tonic = sp_signal.filtfilt(b, a, eda, padlen=padlen)
        phasic = eda - tonic
        peaks, props = sp_signal.find_peaks(phasic, height=0.01, distance=max(1, int(1.0 * fs)))
        amp_mean = float(np.mean(props["peak_heights"])) if peaks.size > 0 else math.nan
        return {
            "eda_tonic_mean": float(np.mean(tonic)),
            "eda_phasic_mean": float(np.mean(phasic)),
            "eda_peak_count": float(peaks.size),
            "eda_peak_amplitude_mean": amp_mean,
        }
    except Exception:
        return nan_res


def _classify_glucose(g: float) -> tuple[str, int]:
    if math.isnan(g):
        return ("unknown", -1)
    if g < 54.0:
        return ("level2_hypo", 2)
    if g < 70.0:
        return ("level1_hypo", 1)
    if g <= 180.0:
        return ("normal", 0)
    if g <= 250.0:
        return ("level1_hyper", 1)
    return ("level2_hyper", 2)


def _archive_modality(dest_npz: Path, mdict: dict) -> None:
    if dest_npz.exists():
        return
    dest_npz.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for k, v in mdict.items():
        arr = np.asarray(v)
        if np.issubdtype(arr.dtype, np.datetime64):
            arrays[k] = arr.astype("datetime64[ns]").view("int64")
            arrays[f"{k}__is_datetime64ns"] = np.array([True], dtype=bool)
        else:
            arrays[k] = arr
    tmp = dest_npz.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(dest_npz)


def process_subject(subject_id: str) -> dict:
    sub_dir = DATA_DIR / subject_id
    proc_dir = sub_dir / "processed"
    ckpt_parquet = CHECKPOINT_DIR / f"{subject_id}.parquet"
    ckpt_meta = CHECKPOINT_DIR / f"{subject_id}_meta.json"

    pkl_files = sorted(
        proc_dir.glob("*.pkl"),
        key=lambda p: int(p.stem) if p.stem.isdigit() else 999999999,
    )

    if ckpt_parquet.exists() and ckpt_meta.exists():
        with open(ckpt_meta, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if meta.get("version") == PROCESSING_VERSION and meta.get("source_count") == len(pkl_files):
            return meta

    cohort_id = subject_id[:2]
    rows = []
    failed_files = []
    feature_errors = 0

    for p in pkl_files:
        idx_num = int(p.stem) if p.stem.isdigit() else -1
        window_id = f"{subject_id}_{idx_num:05d}" if idx_num >= 0 else f"{subject_id}_{p.stem}"
        source_file = f"{subject_id}/processed/{p.name}"
        archive_rel = f"signals/{subject_id}/{window_id}"

        try:
            with open(p, "rb") as f:
                d = pickle.load(f)
        except Exception as exc:
            failed_files.append({"file": source_file, "error": str(exc)})
            continue

        ts = pd.Timestamp(d["Timestamp"])
        ts_iso = ts.isoformat()
        sec_of_day = ts.hour * 3600 + ts.minute * 60 + ts.second + ts.microsecond / 1e6
        angle = 2.0 * math.pi * (sec_of_day / 86400.0)

        glucose_val = float(d.get("glucose", math.nan))
        g_cat, g_sev = _classify_glucose(glucose_val)

        zeph = d.get("zephyr") or {}
        e4 = d.get("e4") or {}

        # Determine window_start and window_end across all available sensor Time arrays
        t_mins = []
        t_maxs = []
        for dev_dict in (zeph, e4):
            for mdict in dev_dict.values():
                if isinstance(mdict, dict):
                    t_arr = np.asarray(mdict.get("Time", []))
                    if t_arr.size > 0:
                        t_mins.append(pd.Timestamp(t_arr[0]))
                        t_maxs.append(pd.Timestamp(t_arr[-1]))

        if t_mins:
            w_start = min(t_mins)
            w_end = max(t_maxs)
            dur_sec = float((w_end - w_start).total_seconds())
            w_start_iso = w_start.isoformat()
            w_end_iso = w_end.isoformat()
        else:
            dur_sec = 0.0
            w_start_iso = ""
            w_end_iso = ""

        comp_ratio = min(dur_sec / EXPECTED_DURATION_SEC, 1.0) if dur_sec > 0 else 0.0

        # Archive raw signal arrays losslessly per modality
        sig_win_dir = OUT_DIR / archive_rel
        for mod_name, mdict in zeph.items():
            if isinstance(mdict, dict) and len(mdict.get("Time", [])) > 0:
                _archive_modality(sig_win_dir / "zephyr" / f"{mod_name}.npz", mdict)
        for mod_name, mdict in e4.items():
            if isinstance(mdict, dict) and len(mdict.get("Time", [])) > 0:
                _archive_modality(sig_win_dir / "e4" / f"{mod_name}.npz", mdict)

        # --- Extract features per modality ---
        # 1. Zephyr ECG
        ecg_dict = zeph.get("ECG", {})
        ecg_raw = np.asarray(ecg_dict.get("EcgWaveform", []), dtype=np.float64)
        ecg_valid = ecg_raw[np.isfinite(ecg_raw)]
        has_ecg = int(ecg_valid.size > 0)
        ecg_st = _basic_stats(ecg_valid)
        ecg_miss = 1.0 - min(ecg_valid.size / EXPECTED_SAMPLES[("zephyr", "ECG")], 1.0)

        # 2. Zephyr Summary
        sum_dict = zeph.get("Summary", {})
        z_hr = _safe_float_array(sum_dict.get("HR", []))
        z_hc = _safe_float_array(sum_dict.get("HRConfidence", []))
        z_noise = _safe_float_array(sum_dict.get("ECGNoise", []))
        z_br = _safe_float_array(sum_dict.get("BR", []))
        z_posture = _safe_float_array(sum_dict.get("Posture", []))
        z_act = _safe_float_array(sum_dict.get("Activity", []))
        has_z_sum = int(len(sum_dict.get("Time", [])) > 0)

        z_hr_st = _basic_stats(z_hr)
        hr_conf_mean = float(np.mean(z_hc)) if z_hc.size > 0 else math.nan
        hr_conf_min = float(np.min(z_hc)) if z_hc.size > 0 else math.nan
        ecg_noise_mean = float(np.mean(z_noise)) if z_noise.size > 0 else math.nan
        z_br_st = _basic_stats(z_br)

        # Compute ECG HRV only when signal & confidence support it
        if has_ecg and (math.isnan(hr_conf_mean) or hr_conf_mean >= 50.0):
            hrv = _compute_ecg_hrv(ecg_valid, fs=250.0)
        else:
            hrv = {
                "ecg_hrv_rmssd_ms": math.nan,
                "ecg_hrv_sdnn_ms": math.nan,
                "ecg_mean_nn_ms": math.nan,
                "ecg_valid_nn_count": 0.0,
            }

        # 3. Zephyr Breathing
        br_dict = zeph.get("Breathing", {})
        br_wave = _safe_float_array(br_dict.get("BreathingWaveform", []))
        has_breathing = int(br_wave.size > 0)
        br_wave_st = _basic_stats(br_wave)
        br_miss = 1.0 - min(br_wave.size / EXPECTED_SAMPLES[("zephyr", "Breathing")], 1.0)

        # 4. Zephyr Accel
        z_acc = zeph.get("Accel", {})
        zv = _safe_float_array(z_acc.get("Vertical", []))
        zl = _safe_float_array(z_acc.get("Lateral", []))
        zs = _safe_float_array(z_acc.get("Sagittal", []))
        n_zacc = min(zv.size, zl.size, zs.size)
        has_z_acc = int(n_zacc > 0)
        if has_z_acc:
            z_mag = np.sqrt(zv[:n_zacc] ** 2 + zl[:n_zacc] ** 2 + zs[:n_zacc] ** 2)
            z_mag_st = _basic_stats(z_mag)
            z_v_mean = float(np.mean(zv[:n_zacc]))
            z_l_mean = float(np.mean(zl[:n_zacc]))
            z_s_mean = float(np.mean(zs[:n_zacc]))
        else:
            z_mag_st = _basic_stats(np.array([], dtype=np.float64))
            z_v_mean = z_l_mean = z_s_mean = math.nan

        has_zephyr = int(any([has_ecg, has_z_acc, has_breathing, has_z_sum]))

        # 5. E4 BVP
        bvp = _safe_float_array(e4.get("BVP", {}).get("BVP", []))
        has_bvp = int(bvp.size > 0)
        bvp_st = _basic_stats(bvp)
        bvp_miss = 1.0 - min(bvp.size / EXPECTED_SAMPLES[("e4", "BVP")], 1.0)

        # 6. E4 HR
        e4_hr = _safe_float_array(e4.get("HR", {}).get("HR", []))
        has_e4_hr = int(e4_hr.size > 0)
        e4_hr_st = _basic_stats(e4_hr)

        # 7. E4 EDA
        eda = _safe_float_array(e4.get("EDA", {}).get("EDA", []))
        has_eda = int(eda.size > 0)
        eda_st = _basic_stats(eda)
        eda_slope = _linear_slope(eda, fs=4.0)
        eda_miss = 1.0 - min(eda.size / EXPECTED_SAMPLES[("e4", "EDA")], 1.0)
        eda_comp = _compute_eda_components(eda, fs=4.0) if has_eda else {
            "eda_tonic_mean": math.nan,
            "eda_phasic_mean": math.nan,
            "eda_peak_count": math.nan,
            "eda_peak_amplitude_mean": math.nan,
        }

        # 8. E4 TEMP
        temp = _safe_float_array(e4.get("TEMP", {}).get("TEMP", []))
        has_temp = int(temp.size > 0)
        temp_st = _basic_stats(temp)
        temp_slope = _linear_slope(temp, fs=4.0)

        # 9. E4 ACC
        e4_acc = e4.get("ACC", {})
        ex = _safe_float_array(e4_acc.get("x", []))
        ey = _safe_float_array(e4_acc.get("y", []))
        ez = _safe_float_array(e4_acc.get("z", []))
        n_e4acc = min(ex.size, ey.size, ez.size)
        has_e4_acc = int(n_e4acc > 0)
        if has_e4_acc:
            e4_mag = np.sqrt(ex[:n_e4acc] ** 2 + ey[:n_e4acc] ** 2 + ez[:n_e4acc] ** 2)
            e4_mag_st = _basic_stats(e4_mag)
            e4_x_mean = float(np.mean(ex[:n_e4acc]))
            e4_y_mean = float(np.mean(ey[:n_e4acc]))
            e4_z_mean = float(np.mean(ez[:n_e4acc]))
        else:
            e4_mag_st = _basic_stats(np.array([], dtype=np.float64))
            e4_x_mean = e4_y_mean = e4_z_mean = math.nan

        has_e4 = int(any([has_bvp, has_e4_acc, has_eda, has_temp, has_e4_hr]))

        # --- Quality indicators ---
        is_partial = int(dur_sec < 0.8 * EXPECTED_DURATION_SEC)
        is_hr_flatline = int(bool(has_z_sum and not math.isnan(z_hr_st["std"]) and z_hr_st["std"] < 1e-6))
        is_eda_flatline = int(bool(has_eda and not math.isnan(eda_st["std"]) and eda_st["std"] < 1e-6))
        is_acc_flatline = int(
            (bool(has_z_acc and not math.isnan(z_mag_st["std"]) and z_mag_st["std"] < 1e-6))
            or (bool(has_e4_acc and not math.isnan(e4_mag_st["std"]) and e4_mag_st["std"] < 1e-6))
        )
        is_ecg_noisy = int(bool(has_z_sum and not math.isnan(ecg_noise_mean) and ecg_noise_mean > 0.001))
        low_hr_conf = int(bool(has_z_sum and not math.isnan(hr_conf_mean) and hr_conf_mean < 50.0))

        hc_norm = (hr_conf_mean / 100.0) if (has_z_sum and not math.isnan(hr_conf_mean)) else 0.0
        sig_q_score = (
            0.40 * comp_ratio
            + 0.30 * hc_norm
            + 0.15 * float(has_e4)
            + 0.15 * float(1 - is_hr_flatline)
        )

        rows.append({
            # Metadata
            "subject_id": subject_id,
            "cohort_id": cohort_id,
            "window_id": window_id,
            "source_index": float(d.get("Index", math.nan)),
            "source_file": source_file,
            "signal_archive_path": archive_rel,
            "timestamp": ts_iso,
            "window_start": w_start_iso,
            "window_end": w_end_iso,
            "duration_seconds": dur_sec,
            "expected_duration_seconds": EXPECTED_DURATION_SEC,
            "window_completeness_ratio": comp_ratio,
            # Targets
            "glucose_mg_dl": glucose_val,
            "glucose_category": g_cat,
            "glucose_severity": g_sev,
            "is_glucose_clamped_low": int(glucose_val == 40.0),
            # Temporal
            "hour_of_day": int(ts.hour),
            "day_of_week": int(ts.dayofweek),
            "time_of_day_sin": math.sin(angle),
            "time_of_day_cos": math.cos(angle),
            # Zephyr ECG
            "ecg_mean": ecg_st["mean"],
            "ecg_std": ecg_st["std"],
            "ecg_min": ecg_st["min"],
            "ecg_max": ecg_st["max"],
            "ecg_median": ecg_st["median"],
            "ecg_rms": ecg_st["rms"],
            "ecg_signal_range": ecg_st["range"],
            "ecg_valid_sample_count": int(ecg_valid.size),
            "ecg_missing_ratio": ecg_miss,
            "ecg_hrv_rmssd_ms": hrv["ecg_hrv_rmssd_ms"],
            "ecg_hrv_sdnn_ms": hrv["ecg_hrv_sdnn_ms"],
            "ecg_mean_nn_ms": hrv["ecg_mean_nn_ms"],
            "ecg_valid_nn_count": hrv["ecg_valid_nn_count"],
            # Zephyr HR & Summary
            "zephyr_hr_mean": z_hr_st["mean"],
            "zephyr_hr_std": z_hr_st["std"],
            "zephyr_hr_min": z_hr_st["min"],
            "zephyr_hr_max": z_hr_st["max"],
            "zephyr_hr_median": z_hr_st["median"],
            "hr_confidence_mean": hr_conf_mean,
            "hr_confidence_min": hr_conf_min,
            "ecg_noise_mean": ecg_noise_mean,
            "zephyr_posture_mean": float(np.mean(z_posture)) if z_posture.size > 0 else math.nan,
            "zephyr_activity_mean": float(np.mean(z_act)) if z_act.size > 0 else math.nan,
            # Zephyr Respiration
            "breathing_rate_mean": z_br_st["mean"],
            "breathing_rate_std": z_br_st["std"],
            "breathing_rate_min": z_br_st["min"],
            "breathing_rate_max": z_br_st["max"],
            "breathing_amplitude_mean": br_wave_st["mean"],
            "breathing_amplitude_std": br_wave_st["std"],
            "breathing_signal_range": br_wave_st["range"],
            "breathing_missing_ratio": br_miss,
            # Zephyr Accel
            "zephyr_acc_vertical_mean": z_v_mean,
            "zephyr_acc_lateral_mean": z_l_mean,
            "zephyr_acc_sagittal_mean": z_s_mean,
            "zephyr_acc_magnitude_mean": z_mag_st["mean"],
            "zephyr_acc_magnitude_std": z_mag_st["std"],
            "zephyr_acc_magnitude_min": z_mag_st["min"],
            "zephyr_acc_magnitude_max": z_mag_st["max"],
            "zephyr_acc_magnitude_rms": z_mag_st["rms"],
            # E4 BVP
            "bvp_mean": bvp_st["mean"],
            "bvp_std": bvp_st["std"],
            "bvp_min": bvp_st["min"],
            "bvp_max": bvp_st["max"],
            "bvp_median": bvp_st["median"],
            "bvp_rms": bvp_st["rms"],
            "bvp_missing_ratio": bvp_miss,
            # E4 HR
            "e4_hr_mean": e4_hr_st["mean"],
            "e4_hr_std": e4_hr_st["std"],
            "e4_hr_min": e4_hr_st["min"],
            "e4_hr_max": e4_hr_st["max"],
            # E4 EDA
            "eda_mean": eda_st["mean"],
            "eda_std": eda_st["std"],
            "eda_min": eda_st["min"],
            "eda_max": eda_st["max"],
            "eda_median": eda_st["median"],
            "eda_range": eda_st["range"],
            "eda_slope": eda_slope,
            "eda_missing_ratio": eda_miss,
            "eda_tonic_mean": eda_comp["eda_tonic_mean"],
            "eda_phasic_mean": eda_comp["eda_phasic_mean"],
            "eda_peak_count": eda_comp["eda_peak_count"],
            "eda_peak_amplitude_mean": eda_comp["eda_peak_amplitude_mean"],
            # E4 TEMP
            "temp_mean": temp_st["mean"],
            "temp_std": temp_st["std"],
            "temp_min": temp_st["min"],
            "temp_max": temp_st["max"],
            "temp_median": temp_st["median"],
            "temp_slope": temp_slope,
            "temp_range": temp_st["range"],
            # E4 ACC
            "e4_acc_x_mean": e4_x_mean,
            "e4_acc_y_mean": e4_y_mean,
            "e4_acc_z_mean": e4_z_mean,
            "e4_acc_magnitude_mean": e4_mag_st["mean"],
            "e4_acc_magnitude_std": e4_mag_st["std"],
            "e4_acc_magnitude_min": e4_mag_st["min"],
            "e4_acc_magnitude_max": e4_mag_st["max"],
            "e4_acc_magnitude_rms": e4_mag_st["rms"],
            # Quality & Missingness Flags
            "has_zephyr": has_zephyr,
            "has_e4": has_e4,
            "has_ecg": has_ecg,
            "has_zephyr_acc": has_z_acc,
            "has_breathing": has_breathing,
            "has_zephyr_summary": has_z_sum,
            "has_bvp": has_bvp,
            "has_e4_acc": has_e4_acc,
            "has_eda": has_eda,
            "has_temp": has_temp,
            "has_e4_hr": has_e4_hr,
            "is_partial_window": is_partial,
            "is_hr_flatline": is_hr_flatline,
            "is_eda_flatline": is_eda_flatline,
            "is_acc_flatline": is_acc_flatline,
            "is_ecg_noisy": is_ecg_noisy,
            "low_hr_confidence": low_hr_conf,
            "signal_quality_score": sig_q_score,
        })

    df = pd.DataFrame(rows)
    # Sort chronologically within subject and assign recording_session_id (>15 min gap = new session)
    if not df.empty:
        df["_ts_dt"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values(["_ts_dt", "window_id"]).reset_index(drop=True)
        gaps = df["_ts_dt"].diff().dt.total_seconds().fillna(0.0)
        sess_num = (gaps > 900.0).cumsum() + 1
        df.insert(12, "recording_session_id", [f"{subject_id}_sess_{int(s):03d}" for s in sess_num])
        df = df.drop(columns=["_ts_dt"])

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_pq = ckpt_parquet.with_suffix(".tmp.parquet")
    df.to_parquet(tmp_pq, index=False)
    tmp_pq.replace(ckpt_parquet)

    meta = {
        "version": PROCESSING_VERSION,
        "subject_id": subject_id,
        "source_count": len(pkl_files),
        "exported_count": len(df),
        "excluded_count": 0,
        "failed_count": len(failed_files),
        "failed_files": failed_files,
        "feature_errors": feature_errors,
    }
    with open(ckpt_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def main():
    t0 = time.time()
    for sub_dir_name in ("tabular", "signals", "documentation", "evaluation", "_checkpoints"):
        (OUT_DIR / sub_dir_name).mkdir(parents=True, exist_ok=True)

    subjects = sorted(p.name for p in DATA_DIR.iterdir() if p.is_dir())
    print(f"Processing {len(subjects)} subjects: {subjects}", flush=True)

    metas = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=5) as ex:
        futs = {ex.submit(process_subject, s): s for s in subjects}
        for fut in concurrent.futures.as_completed(futs):
            s = futs[fut]
            m = fut.result()
            metas.append(m)
            print(
                f"  Done {s}: source={m['source_count']}, exported={m['exported_count']}, failed={m['failed_count']}",
                flush=True,
            )

    # Concatenate all subject checkpoints deterministically
    dfs = [pd.read_parquet(CHECKPOINT_DIR / f"{s}.parquet") for s in subjects]
    full_df = pd.concat(dfs, ignore_index=True)

    # 1. physiocgm_unified_features.csv & .parquet
    csv_path = OUT_DIR / "tabular" / "physiocgm_unified_features.csv"
    pq_path = OUT_DIR / "tabular" / "physiocgm_unified_features.parquet"
    full_df.to_csv(csv_path, index=False)
    full_df.to_parquet(pq_path, index=False)

    # 2. physiocgm_targets.csv
    targets_df = full_df[["subject_id", "window_id", "timestamp", "glucose_mg_dl", "glucose_category", "glucose_severity"]]
    targets_df.to_csv(OUT_DIR / "tabular" / "physiocgm_targets.csv", index=False)

    # 3. quality_report.csv
    qual_cols = [
        "subject_id", "window_id", "timestamp", "duration_seconds", "window_completeness_ratio",
        "has_zephyr", "has_e4", "has_ecg", "has_zephyr_acc", "has_breathing", "has_zephyr_summary",
        "has_bvp", "has_e4_acc", "has_eda", "has_temp", "has_e4_hr",
        "is_partial_window", "is_hr_flatline", "is_eda_flatline", "is_acc_flatline",
        "is_ecg_noisy", "low_hr_confidence", "signal_quality_score",
    ]
    q_df = full_df[qual_cols].copy()
    warnings = []
    for row in q_df.itertuples(index=False):
        w = []
        if not row.has_e4:
            w.append("missing_e4")
        if row.is_partial_window:
            w.append("partial_window")
        if row.is_hr_flatline:
            w.append("hr_flatline")
        if row.is_eda_flatline:
            w.append("eda_flatline")
        if row.is_acc_flatline:
            w.append("acc_flatline")
        if row.is_ecg_noisy:
            w.append("ecg_noisy")
        if row.low_hr_confidence:
            w.append("low_hr_confidence")
        warnings.append(";".join(w) if w else "ok")
    q_df["quality_warnings"] = warnings
    q_df.to_csv(OUT_DIR / "documentation" / "quality_report.csv", index=False)

    # 4. dataset_statistics.csv
    stat_rows = []
    for sub, g in full_df.groupby("subject_id", sort=True):
        n = len(g)
        stat_rows.append({
            "subject_id": sub,
            "cohort_id": g["cohort_id"].iloc[0],
            "window_count": n,
            "glucose_mean": round(float(g["glucose_mg_dl"].mean()), 2),
            "glucose_std": round(float(g["glucose_mg_dl"].std()), 2),
            "glucose_min": float(g["glucose_mg_dl"].min()),
            "glucose_median": float(g["glucose_mg_dl"].median()),
            "glucose_max": float(g["glucose_mg_dl"].max()),
            "pct_level2_hypo": round(100.0 * float((g["glucose_category"] == "level2_hypo").mean()), 2),
            "pct_level1_hypo": round(100.0 * float((g["glucose_category"] == "level1_hypo").mean()), 2),
            "pct_normal": round(100.0 * float((g["glucose_category"] == "normal").mean()), 2),
            "pct_level1_hyper": round(100.0 * float((g["glucose_category"] == "level1_hyper").mean()), 2),
            "pct_level2_hyper": round(100.0 * float((g["glucose_category"] == "level2_hyper").mean()), 2),
            "pct_has_zephyr": round(100.0 * float(g["has_zephyr"].mean()), 2),
            "pct_has_e4": round(100.0 * float(g["has_e4"].mean()), 2),
            "pct_partial_window": round(100.0 * float(g["is_partial_window"].mean()), 2),
            "pct_low_hr_conf": round(100.0 * float(g["low_hr_confidence"].mean()), 2),
            "pct_hr_flatline": round(100.0 * float(g["is_hr_flatline"].mean()), 2),
            "mean_quality_score": round(float(g["signal_quality_score"].mean()), 3),
        })
    pd.DataFrame(stat_rows).to_csv(OUT_DIR / "documentation" / "dataset_statistics.csv", index=False)

    # 5. evaluation/split_manifest.csv
    fold_map = {
        "c1s01": 0, "c2s04": 0,
        "c1s02": 1, "c2s02": 1,
        "c1s03": 2, "c2s05": 2,
        "c1s04": 3, "c2s01": 3,
        "c1s05": 4, "c2s03": 4,
    }
    split_df = full_df[["subject_id", "cohort_id", "window_id", "timestamp", "recording_session_id", "glucose_category"]].copy()
    split_df["subject_cv_fold"] = split_df["subject_id"].map(fold_map)
    split_df["cohort_holdout_split"] = np.where(split_df["cohort_id"] == "c1", "train", "test")

    # Personalized chronological split with 6-window (30-min) purge gaps
    chrono_splits = []
    for sub, g in split_df.groupby("subject_id", sort=False):
        n = len(g)
        i_tr_end = int(0.70 * n)
        i_val_start = min(n, i_tr_end + 6)
        i_val_end = int(0.85 * n)
        i_te_start = min(n, i_val_end + 6)
        labels = []
        for idx in range(n):
            if idx < i_tr_end:
                labels.append("train")
            elif idx < i_val_start:
                labels.append("purge_gap")
            elif idx < i_val_end:
                labels.append("val")
            elif idx < i_te_start:
                labels.append("purge_gap")
            else:
                labels.append("test")
        chrono_splits.extend(labels)
    split_df["personalized_chrono_split"] = chrono_splits
    split_df.to_csv(OUT_DIR / "evaluation" / "split_manifest.csv", index=False)

    # 6. preprocessing_report.json
    total_src = sum(m["source_count"] for m in metas)
    total_exp = sum(m["exported_count"] for m in metas)
    total_exc = sum(m["excluded_count"] for m in metas)
    total_fail = sum(m["failed_count"] for m in metas)
    report = {
        "processing_version": PROCESSING_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 2),
        "original_window_count": total_src,
        "exported_window_count": total_exp,
        "excluded_window_count": total_exc,
        "exclusion_reasons": {},
        "failed_window_count": total_fail,
        "failed_files": [f for m in metas for f in m["failed_files"]],
        "feature_extraction_errors": sum(m["feature_errors"] for m in metas),
        "missing_values_summary": {
            "total_rows": int(len(full_df)),
            "total_columns": int(full_df.shape[1]),
            "columns_with_missing": {
                col: int(cnt) for col, cnt in full_df.isna().sum().items() if cnt > 0
            },
        },
        "subjects": sorted(metas, key=lambda x: x["subject_id"]),
    }
    with open(OUT_DIR / "documentation" / "preprocessing_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"COMPLETED in {time.time() - t0:.1f}s | rows={len(full_df)}, cols={full_df.shape[1]}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

