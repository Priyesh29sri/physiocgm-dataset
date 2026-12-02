# PhysioCGM Unified Research Dataset (v1.0.0)

A privacy-preserving, leakage-free, ML-ready multimodal physiological and continuous glucose monitoring (CGM) benchmark dataset built from **10 pseudonymous subjects** (`c1s01`–`c1s05`, `c2s01`–`c2s05`), totaling **33,434 synchronized 300-second windows**.

> **Note:** This repository contains the lightweight tabular features, targets, evaluation splits, documentation, and reproducible build/audit scripts (~67 MB total). The raw/processed waveform archives (~236 GB source / ~23.2 GB `.npz`) are excluded via `.gitignore` and can be regenerated locally from the official PhysioNet source using [`scripts/build_physiocgm_dataset.py`](scripts/build_physiocgm_dataset.py).

## Repository Structure

```
├── physiocgm_dataset/
│   ├── tabular/
│   │   ├── physiocgm_unified_features.parquet   # 17.0 MB (33,434 rows x 116 cols)
│   │   ├── physiocgm_unified_features.csv       # 43.7 MB (33,434 rows x 116 cols)
│   │   └── physiocgm_targets.csv                #  1.8 MB (targets & clinical categories)
│   ├── evaluation/
│   │   └── split_manifest.csv                   # 5-fold subject CV, cohort holdout, purged chrono splits
│   └── documentation/
│       ├── README.md                            # Full usage guide & ML workflows
│       ├── feature_dictionary.csv               # All 116 columns documented
│       ├── dataset_statistics.csv               # Per-subject summary
│       ├── quality_report.csv                   # Per-window missingness & quality flags
│       └── preprocessing_report.json            # Full row-count reconciliation
├── scripts/
│   ├── build_physiocgm_dataset.py               # Resumable feature & NPZ archive builder
│   ├── generate_docs_and_validate.py            # Documentation generator & validator
│   └── audit_*.py                               # Independent scientific validation suite (Audits 1-7)
├── CITATION.cff
└── .gitignore
```

## Quick Start

```python
import pandas as pd

df = pd.read_parquet("physiocgm_dataset/tabular/physiocgm_unified_features.parquet")
splits = pd.read_csv("physiocgm_dataset/evaluation/split_manifest.csv")
feat_dict = pd.read_csv("physiocgm_dataset/documentation/feature_dictionary.csv", keep_default_na=False)

feature_cols = feat_dict.loc[
    feat_dict["predictive_eligibility"].isin(["eligible_feature", "eligible_feature_or_quality"]),
    "column_name",
].tolist()
```

See [`physiocgm_dataset/documentation/README.md`](physiocgm_dataset/documentation/README.md) for full regression/classification examples, missing-data guidance, and limitations.
