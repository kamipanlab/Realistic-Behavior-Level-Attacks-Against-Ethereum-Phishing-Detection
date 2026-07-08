# KamiPan Lab 2026

This repository is provided for reference only; the final released materials may differ slightly in minor details from the version uploaded to GitHub. Enjoy.

## Realistic Behavior-Level Attacks Against Ethereum Phishing Detection

This repository contains the public research artifacts for the paper *Realistic Behavior-Level Attacks Against Ethereum Phishing Detection*. The project studies append-only behavior manipulation attacks against Ethereum phishing detectors, including detectors based on handcrafted behavioral features and graph representation learning.

The release is designed to help readers inspect the experimental data, reproduce the main analyses, and regenerate the paper figures/tables without exposing large raw crawl folders or model checkpoints.

## Contents

- `paper/`: final paper PDF for reference.
- `scripts/`: data processing, detector training, feature-importance analysis, behavior-attack evaluation, and paper-figure generation scripts.
- `data/`: derived account-level datasets and address/label metadata used in the paper experiments.
- `results/`: clean detector results, SHAP importance outputs, behavior-attack summaries, graph-detector attack outputs, and LaTeX/CSV table data.
- `figures/`: publication figures and the CSV data used to generate them.
- `docs/`: reproduction notes and audit notes that explain important experimental choices.
- `MANIFEST.csv`: file-level inventory of the public release.
- `SKIPPED_FILES.csv`: list of large model/cache files intentionally excluded from the release.

## Uploaded File Structure

```text
.
├── README.md
├── requirements.txt
├── MANIFEST.csv
├── SKIPPED_FILES.csv
├── paper/
│   └── realistic_behavior_level_attacks_final.pdf
├── data/
│   ├── dataset.csv
│   ├── dataset_result_132.csv
│   ├── dataset_result_p.csv
│   └── graph/topology and download summary CSV files
├── scripts/
│   ├── extract_features.py
│   ├── train_clean_baselines.py
│   ├── experiments/
│   │   ├── train_clean_baselines.py
│   │   ├── run_behavior_attacks.py
│   │   ├── run_graph2vec_behavior_attacks.py
│   │   ├── run_paperstyle_diffpool_behavior_attacks.py
│   │   ├── analyze_feature_importance.py
│   │   └── paper figure/table generation scripts
│   └── TSGN/
│       └── data conversion helpers
├── results/
│   ├── behavior_distribution_out/
│   ├── importance_out/
│   ├── shap_out/
│   └── experiments/results/
│       ├── clean_baselines_132/
│       ├── feature_importance_132/
│       ├── feasible_attack_targets_132/
│       ├── behavior_attacks_main/
│       ├── attack_resource_feasibility/
│       ├── graph_attack_section55/
│       ├── temporal_tsgn_graph2vec_attacks/
│       ├── temporal_tsgn_diffpool_attacks_token_log1p/
│       └── paperstyle TSGN/DiffPool result folders
├── figures/
│   ├── fig_feature_importance_top10.pdf
│   ├── fig_feature_importance_top10_data.csv
│   ├── fig_ml_attack_global_asr.pdf
│   └── fig_graph_attack_global_asr.pdf
└── docs/
    └── reproduction and audit notes
```

## Main Artifacts

- Clean detector performance: `results/experiments/results/clean_baselines_132/`
- SHAP feature importance: `results/experiments/results/feature_importance_132/`
- Feature controllability and attackability data: `results/experiments/results/feasible_attack_targets_132/`
- Handcrafted-detector behavior attacks: `results/experiments/results/behavior_attacks_main/`
- Attack resource/cost summaries: `results/experiments/results/attack_resource_feasibility/`
- Graph-representation attack results: `results/experiments/results/graph_attack_section55/`, `results/experiments/results/temporal_tsgn_graph2vec_attacks/`, and `results/experiments/results/temporal_tsgn_diffpool_attacks_token_log1p/`
- Paper-ready figures: `figures/`

## Main Entry Points

1. Train clean handcrafted baselines: `scripts/experiments/train_clean_baselines.py`
2. Analyze SHAP feature importance: `scripts/experiments/analyze_feature_importance.py`
3. Run handcrafted behavior attacks: `scripts/experiments/run_behavior_attacks.py`
4. Run graph-representation attacks: `scripts/experiments/run_graph2vec_behavior_attacks.py` and `scripts/experiments/run_paperstyle_diffpool_behavior_attacks.py`
5. Recreate paper figures/tables: `scripts/experiments/make_paper_figures.py`, `scripts/experiments/make_feature_importance_topk_figure.py`, and `scripts/experiments/make_graph_attack_section55_artifacts.py`

## Data and Size Notes

Raw per-address transaction JSON folders are not included because they are large and can be re-collected from Etherscan-style APIs. Model checkpoints, pickled classifiers, Graph2Vec model files, and graph caches are also excluded from this GitHub-oriented package.

Large row-level CSV files are stored as `.csv.gz` to avoid GitHub file-size limits while preserving the experimental records. They can be decompressed with:

```bash
gunzip -k path/to/file.csv.gz
```

All copied scripts include the `KamiPan Lab 2026` header.

## Environment

The paper experiments used Python 3.9.6 with the package versions listed in `requirements.txt`.
