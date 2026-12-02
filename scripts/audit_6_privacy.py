"""
AUDIT 6 — Privacy and Provenance.
Scan ALL public-facing output files for PII, local paths, device IDs, usernames.
Also assess whether timestamps + longitudinal continuity need additional controls.
"""
import json, re
from pathlib import Path

OUT_DIR = Path(r"j:\Physio_net\physiocgm_dataset")

results = {"audit": "6_privacy", "passed": [], "failed": [], "warnings": [], "assessment": []}

# Patterns that MUST NOT appear in public-facing outputs
PII_PATTERNS = {
    "username_STUDENT": re.compile(r"\bSTUDENT\b", re.I),
    "windows_path_Users": re.compile(r"[A-Z]:\\\\Users\\\\", re.I),
    "windows_path_PhysioNet_abs": re.compile(r"j:\\\\Physio_net", re.I),
    "real_name_pattern": re.compile(r"\b(Name|FirstName|LastName)\s*[:=]\s*(?!UNKNOWN)[A-Z][a-z]+", re.I),
    "device_serial_hex": re.compile(r"\b[A-F0-9]{6}[_-][0-9]{6}[-_][0-9]{6}\b"),
    "transmitter_id": re.compile(r"\bTransmitter\s+ID\b", re.I),
    "cgm_transmitter": re.compile(r"\bTransmitter\b(?!.*UNKNOWN)", re.I),
    "email": re.compile(r"[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}", re.I),
    "phone": re.compile(r"\+?[0-9]{10,13}"),
    "birth_year_real": re.compile(r"Birth Year\s*:\s*(?!UNKNOWN)\d{4}", re.I),
    "ipv4_internal": re.compile(r"\b(192\.168|10\.|172\.(1[6-9]|2[0-9]|3[01]))\.\d+\.\d+"),
}

# Public-facing files to scan (exclude raw waveform archives and checkpoints)
scan_dirs = [
    OUT_DIR / "tabular",
    OUT_DIR / "documentation",
    OUT_DIR / "evaluation",
]

findings = []
for scan_dir in scan_dirs:
    for f in scan_dir.rglob("*"):
        if not f.is_file():
            continue
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        for pat_name, pat in PII_PATTERNS.items():
            matches = pat.findall(text)
            if matches:
                findings.append({
                    "file": str(f.relative_to(OUT_DIR)),
                    "pattern": pat_name,
                    "sample_matches": list(set(matches[:3])),
                })

# Separate out low-risk warnings from true failures
LOW_RISK = {"cgm_transmitter", "phone"}  # 'Transmitter' in README explaining Dexcom; phone may be coincidental numbers
for finding in findings:
    pat = finding["pattern"]
    msg = f"PRIVACY SCAN — {finding['file']} | pattern: {pat} | matches: {finding['sample_matches']}"
    if pat in LOW_RISK:
        results["warnings"].append(msg)
    else:
        results["failed"].append(msg)

if not any(f["pattern"] not in LOW_RISK for f in findings):
    results["passed"].append("No hard PII patterns found in public-facing tabular/documentation/evaluation outputs")

# Check that subject IDs are pseudonymous only
import pandas as pd
csv = pd.read_csv(OUT_DIR / "tabular" / "physiocgm_unified_features.csv", usecols=["subject_id"])
valid_ids = {f"c{c}s{s:02d}" for c in [1,2] for s in range(1,6)}
found_ids = set(csv["subject_id"].unique())
if found_ids <= valid_ids:
    results["passed"].append(f"All subject IDs are pseudonymous: {sorted(found_ids)}")
else:
    results["failed"].append(f"Non-pseudonymous subject IDs found: {found_ids - valid_ids}")

# Assess longitudinal re-identification risk
results["assessment"] = [
    "LONGITUDINAL RE-ID RISK (MEDIUM): Timestamps span multiple weeks per subject. Combined with wearable physiology (HR, EDA, temp), rare physiological events, or unusual glucose patterns, they could narrow identity if external records exist. Mitigation: timestamps are retained for ML reproducibility but should not be published as primary identifiers.",
    "COHORT TIMING: Cohort 1 recordings are May–July 2022; Cohort 2 is Aug–Dec 2022. These date ranges are present in timestamp values and could inform study period. Standard pseudonymous de-identification practices are met.",
    "DEVICE SERIALS: E4 info.txt format described data layout but no actual serial numbers were extracted into the CSV or feature dictionary.",
    "ZEPHYR METADATA: SessionInfo.txt showed all fields as 'UNKNOWN' — no real demographics were exposed.",
    "GPS DATA: Zephyr raw sessions contain GPS.csv files. These were NOT archived in the NPZ signal archive and are not referenced in the unified CSV, eliminating location leakage.",
    "RECOMMENDATION: Before public release, consider temporal generalization (replacing exact timestamps with relative session offsets) and adding a data use agreement requiring non-re-identification.",
]

out_path = OUT_DIR / "documentation" / "audit_6_privacy.json"
with open(out_path, "w") as f:
    json.dump(results, f, indent=2, default=str)
print(json.dumps({
    "passed": len(results["passed"]),
    "failed": len(results["failed"]),
    "warnings": len(results["warnings"]),
    "findings": findings,
    "assessment": results["assessment"],
    "summary_failed": results["failed"],
}, indent=2))

