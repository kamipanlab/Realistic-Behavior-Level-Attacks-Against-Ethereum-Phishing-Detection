# KamiPan Lab 2026
"""Collect paper-related scripts and derived data for a public release."""

from __future__ import annotations

import csv
import gzip
import shutil
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "paper_github_release"
PAPER_FIGURES = Path("/Users/kamipan/Library/CloudStorage/Dropbox/Working/mlvdl/figures")
FINAL_PAPER = Path("/Users/kamipan/Desktop/Realistic Behavior-Level Attacks Against Ethereum Phishing Detection \uff08Final\uff09.pdf")

SCRIPT_HEADER = "KamiPan Lab 2026"
SCRIPT_SUFFIXES = {".py", ".sh"}
DATA_SUFFIXES = {".csv", ".json", ".md", ".txt", ".tex", ".pdf", ".png"}
SKIP_SUFFIXES = {".pkl", ".pt", ".model", ".npy", ".npz", ".DS_Store"}
SKIP_PARTS = {"graph_cache", "__pycache__", ".git", ".shards"}
COMPRESS_CSV_OVER = 25 * 1024 * 1024


@dataclass
class ManifestRow:
    release_path: str
    source_path: str
    kind: str
    size_bytes: int
    note: str = ""


manifest: list[ManifestRow] = []
skipped: list[ManifestRow] = []


def has_skip_part(path: Path) -> bool:
    return any(part in SKIP_PARTS for part in path.parts)


def add_script_header(dst: Path) -> None:
    if dst.suffix not in SCRIPT_SUFFIXES:
        return
    text = dst.read_text(encoding="utf-8")
    first_lines = text.splitlines()[:5]
    if any(SCRIPT_HEADER in line for line in first_lines):
        return
    header = f"# {SCRIPT_HEADER}\n"
    if text.startswith("#!"):
        parts = text.splitlines(keepends=True)
        parts.insert(1, header)
        dst.write_text("".join(parts), encoding="utf-8")
    else:
        dst.write_text(header + text, encoding="utf-8")


def record(dst: Path, src: Path, kind: str, note: str = "") -> None:
    manifest.append(
        ManifestRow(
            release_path=str(dst.relative_to(RELEASE)),
            source_path=str(src.relative_to(ROOT)) if src.is_relative_to(ROOT) else str(src),
            kind=kind,
            size_bytes=dst.stat().st_size,
            note=note,
        )
    )


def copy_file(src: Path, dst: Path, kind: str) -> None:
    if not src.exists() or not src.is_file():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix == ".csv" and src.stat().st_size > COMPRESS_CSV_OVER:
        gz_dst = dst.with_suffix(dst.suffix + ".gz")
        with src.open("rb") as fin, gzip.open(gz_dst, "wb", compresslevel=6) as fout:
            shutil.copyfileobj(fin, fout)
        record(gz_dst, src, kind, "compressed large CSV for GitHub upload")
        return
    shutil.copy2(src, dst)
    add_script_header(dst)
    record(dst, src, kind)


def copy_tree(src: Path, dst: Path, kind: str) -> None:
    if not src.exists() or not src.is_dir():
        return
    for path in sorted(src.rglob("*")):
        if not path.is_file() or has_skip_part(path.relative_to(src)):
            continue
        if path.suffix in SKIP_SUFFIXES:
            skipped.append(ManifestRow("", str(path.relative_to(ROOT)), "skipped", path.stat().st_size, "binary/model/cache"))
            continue
        if path.suffix not in DATA_SUFFIXES:
            skipped.append(ManifestRow("", str(path.relative_to(ROOT)), "skipped", path.stat().st_size, "unsupported suffix"))
            continue
        copy_file(path, dst / path.relative_to(src), kind)


def write_readme() -> None:
    readme = """# KamiPan Lab 2026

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
"""
    (RELEASE / "README.md").write_text(readme, encoding="utf-8")
    record(RELEASE / "README.md", RELEASE / "README.md", "metadata")


def write_requirements() -> None:
    requirements = """numpy==2.0.2
pandas==2.3.3
scikit-learn==1.6.1
xgboost==2.1.4
lightgbm==4.6.0
shap==0.49.1
matplotlib==3.9.4
networkx==3.2.1
torch==2.8.0
torch-geometric==2.6.1
"""
    (RELEASE / "requirements.txt").write_text(requirements, encoding="utf-8")
    record(RELEASE / "requirements.txt", RELEASE / "requirements.txt", "metadata")


def write_gitignore() -> None:
    gitignore = """.DS_Store
__pycache__/
*.pyc
*.pkl
*.pt
*.model
*.npy
*.npz
graph_cache/
normal_transactions/
internal_transactions/
erc20_token_transactions/
erc721_token_transactions/
erc1155_token_transactions/
*.log
"""
    (RELEASE / ".gitignore").write_text(gitignore, encoding="utf-8")
    record(RELEASE / ".gitignore", RELEASE / ".gitignore", "metadata")


def write_manifest() -> None:
    manifest_path = RELEASE / "MANIFEST.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["release_path", "source_path", "kind", "size_bytes", "note"])
        writer.writeheader()
        for row in sorted(manifest, key=lambda r: r.release_path):
            writer.writerow(row.__dict__)
    skipped_path = RELEASE / "SKIPPED_FILES.csv"
    with skipped_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["release_path", "source_path", "kind", "size_bytes", "note"])
        writer.writeheader()
        for row in sorted(skipped, key=lambda r: r.source_path):
            writer.writerow(row.__dict__)


def main() -> None:
    RELEASE.mkdir(parents=True, exist_ok=True)

    script_files = [
        "extract_features.py",
        "train_clean_baselines.py",
        "feature_importance_for_extracted_features.py",
        "shap_analysis_for_extracted_features.py",
        "analyze_behavior_distributions.py",
        "download_etherscan_txlists.py",
        "download_etherscan_token_transfers.py",
        "TSGN/extract_unique_addresses.py",
        "TSGN/merge_tsgn_with_ethershield.py",
        "experiments/train_clean_baselines.py",
        "experiments/run_behavior_attacks.py",
        "experiments/run_graph2vec_behavior_attacks.py",
        "experiments/run_diffpool_behavior_attacks.py",
        "experiments/run_tsgn_behavior_attacks.py",
        "experiments/run_paperstyle_tsgn_behavior_attacks.py",
        "experiments/run_paperstyle_diffpool_behavior_attacks.py",
        "experiments/analyze_feature_importance.py",
        "experiments/analyze_attack_resources.py",
        "experiments/analyze_feasible_attack_targets.py",
        "experiments/make_paper_figures.py",
        "experiments/make_feature_importance_topk_figure.py",
        "experiments/make_feature_importance_top20_figure.py",
        "experiments/make_paper_cost_and_importance_tables.py",
        "experiments/make_graph_attack_section55_artifacts.py",
        "experiments/debug_feature_sets.py",
        "experiments/test_diffpool_normalization.py",
        "experiments/test_graph2vec_classifier_pipeline.py",
        "experiments/test_transaction_scope_graphs.py",
        "experiments/prepare_public_release.py",
    ]
    for rel in script_files:
        copy_file(ROOT / rel, RELEASE / "scripts" / rel, "script")

    data_files = [
        "dataset.csv",
        "dataset_result_132.csv",
        "dataset_result_p.csv",
        "token_download_summary.csv",
        "graph2vec_flat_asr_bug_audit.csv",
        "graph2vec_topology_budget_statistics.csv",
        "graph2vec_topology_correlations.csv",
    ]
    for rel in data_files:
        copy_file(ROOT / rel, RELEASE / "data" / rel, "data")

    result_dirs = [
        "behavior_distribution_out",
        "importance_out",
        "shap_out",
        "experiments/results/clean_baselines_132",
        "experiments/results/feature_importance_132",
        "experiments/results/feasible_attack_targets_132",
        "experiments/results/behavior_attacks_main",
        "experiments/results/attack_resource_feasibility",
        "experiments/results/paper_cost_and_importance",
        "experiments/results/graph_attack_section55",
        "experiments/results/ml_graph2vec_diffpool_comparison_v2",
        "experiments/results/temporal_tsgn_graph2vec_attacks",
        "experiments/results/temporal_tsgn_graph2vec_topology_aware_attacks",
        "experiments/results/temporal_tsgn_diffpool_attacks_token_log1p",
        "experiments/results/paperstyle_tsgn_diffpool_token_attacks",
        "experiments/results/paperstyle_tsgn_diffpool_topology_aware_attacks",
    ]
    for rel in result_dirs:
        copy_tree(ROOT / rel, RELEASE / "results" / rel, "result")

    docs = [
        "reproduction_notes.md",
        "scientific_equivalence_report.md",
        "graph2vec_flat_asr_bug_audit.md",
        "graph2vec_topology_final_audit.md",
        "experiments/ORIGINAL_TSGN_EVALUATION_LIMITATION.md",
        "experiments/TEMPORAL_TSGN_GRAPH_FEATURE_BASELINE.md",
        "experiments/graph_baseline_end_to_end_audit.md",
        "experiments/temporal_tsgn_deep_equivalence_audit.md",
        "experiments/temporal_tsgn_preflight_audit.md",
    ]
    for rel in docs:
        copy_file(ROOT / rel, RELEASE / "docs" / rel, "doc")

    copy_file(FINAL_PAPER, RELEASE / "paper" / "realistic_behavior_level_attacks_final.pdf", "paper")

    if PAPER_FIGURES.exists():
        for fig in sorted(PAPER_FIGURES.iterdir()):
            if fig.is_file() and fig.suffix in {".pdf", ".png", ".csv"}:
                copy_file(fig, RELEASE / "figures" / fig.name, "figure")

    write_readme()
    write_requirements()
    write_gitignore()
    write_manifest()

    total_size = sum(path.stat().st_size for path in RELEASE.rglob("*") if path.is_file())
    print(f"Release directory: {RELEASE}")
    print(f"Included files: {len(manifest)}")
    print(f"Skipped files: {len(skipped)}")
    print(f"Total size: {total_size / (1024 * 1024):.2f} MiB")


if __name__ == "__main__":
    main()
