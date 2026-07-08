#!/usr/bin/env python3
# KamiPan Lab 2026
"""Generate paper figures from the finalized experiment CSV files."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]


PALETTE = {
    "blue": "#2F5597",
    "orange": "#C55A11",
    "green": "#548235",
    "red": "#A23B3B",
    "gray": "#666666",
    "purple": "#6B4E9B",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def as_float(row: dict[str, str], key: str) -> float:
    return float(row[key])


def save(fig: plt.Figure, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.titlesize": 10.8,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linewidth": 0.5,
        }
    )


def figure_clean_performance(out_dir: Path) -> None:
    ml_rows = read_csv(ROOT / "experiments/results/clean_baselines_132/clean_detection_metrics.csv")
    diff_rows = read_csv(
        ROOT
        / "experiments/results/paperstyle_tsgn_diffpool_token_attacks/paperstyle_diffpool_clean_performance.csv"
    )
    graph2vec_rows = read_csv(
        ROOT / "experiments/results/temporal_tsgn_graph2vec_attacks/graph2vec_clean_performance.csv"
    )

    rows = {
        "XGBoost": next(r for r in ml_rows if r["model"] == "xgboost"),
        "LightGBM": next(r for r in ml_rows if r["model"] == "lightgbm"),
        "TSGN+G2V": graph2vec_rows[0],
        "TSGN+DiffPool": diff_rows[0],
    }
    metrics = [
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro-F1"),
        ("phishing_f1", "Phish. F1"),
        ("roc_auc", "ROC-AUC"),
    ]
    colors = [PALETTE["blue"], PALETTE["orange"], PALETTE["purple"], PALETTE["green"]]

    fig, ax = plt.subplots(figsize=(6.7, 2.45))
    width = 0.18
    x = list(range(len(metrics)))
    for i, (model, row) in enumerate(rows.items()):
        offsets = [v + (i - 1.5) * width for v in x]
        values = [as_float(row, key) for key, _ in metrics]
        ax.bar(offsets, values, width=width, label=model, color=colors[i], edgecolor="white", linewidth=0.4)

    ax.set_ylim(0.6, 1.0)
    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics])
    ax.legend(loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.13))
    save(fig, out_dir / "fig_clean_performance.pdf")


def figure_attackability(out_dir: Path) -> None:
    rows = read_csv(ROOT / "experiments/results/feasible_attack_targets_132/top_feasible_attack_targets.csv")
    target_features = [
        ("average_number_of_incoming_transactions_per_day_normal", "Incoming tx/day (normal)"),
        ("average_number_of_incoming_transactions_per_day_all", "Incoming tx/day (all)"),
        ("time_since_first_until_last_transaction_all", "Activity span (all)"),
        ("average_time_between_incoming_transactions_all", "Mean incoming interval (all)"),
        (
            "proportion_of_unique_incoming_addresses_out_of_all_incoming_transactions_normal",
            "Unique incoming-address ratio",
        ),
        (
            "proportion_of_amount_sent_by_normal_transactions_out_of_all_amount_transferred",
            "Normal-sent amount ratio",
        ),
        ("minimum_amount_ever_sent_normal", "Minimum sent amount"),
    ]

    selected: list[dict[str, str]] = []
    labels: list[str] = []
    for feature, label in target_features:
        candidates = [row for row in rows if row["feature"] == feature]
        if not candidates:
            continue
        selected.append(max(candidates, key=lambda row: as_float(row, "attackability_score")))
        labels.append(label)

    scores = [as_float(row, "attackability_score") for row in selected]
    def color_for_operator(operator: str) -> str:
        if "O4" in operator:
            return PALETTE["red"]
        if "O3" in operator:
            return PALETTE["green"]
        if "O1" in operator and "O2" in operator:
            return PALETTE["purple"]
        if "O2" in operator:
            return PALETTE["orange"]
        return PALETTE["blue"]

    colors = [color_for_operator(row["feasible_operator"]) for row in selected]

    fig, ax = plt.subplots(figsize=(6.4, 2.65))
    y = list(range(len(selected)))
    ax.barh(y, scores, color=colors, edgecolor="white", linewidth=0.4)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Attackability score")
    for yi, value in zip(y, scores):
        ax.text(value + 0.00025, yi, f"{value:.3f}", va="center", fontsize=6.7)
    ax.set_xlim(0, max(scores) * 1.18)
    save(fig, out_dir / "fig_attackability_scores.pdf")


def figure_ml_attack_curves(out_dir: Path) -> None:
    rows = read_csv(ROOT / "experiments/results/ml_vs_paperstyle_tsgn_diffpool_token/ml_vs_paperstyle_diffpool_attack_summary.csv")
    operators = ["incoming", "outgoing", "diversification", "value", "combined"]
    labels = {
        "incoming": "Incoming",
        "outgoing": "Outgoing",
        "diversification": "Diversification",
        "value": "Value",
        "combined": "Combined",
    }
    colors = {
        "incoming": PALETTE["gray"],
        "outgoing": PALETTE["blue"],
        "diversification": PALETTE["green"],
        "value": PALETTE["orange"],
        "combined": PALETTE["red"],
    }
    markers = {"incoming": "o", "outgoing": "s", "diversification": "^", "value": "D", "combined": "P"}

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.95), sharey=True)
    for ax, model, title in zip(
        axes,
        ["xgboost", "lightgbm"],
        ["EtherShield-XGB", "EtherShield-LGBM"],
    ):
        model_rows = [r for r in rows if r["model"] == model]
        for op in operators:
            op_rows = sorted((r for r in model_rows if r["operator"] == op), key=lambda r: int(r["budget"]))
            budgets = [int(r["budget"]) for r in op_rows]
            global_asr = [as_float(r, "global_ASR") * 100 for r in op_rows]
            ax.plot(
                budgets,
                global_asr,
                marker=markers[op],
                markersize=4.4,
                linewidth=1.55,
                label=labels[op],
                color=colors[op],
            )
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20, 50, 100])
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.set_xlabel("Attack budget")
        ax.set_title(title)
        ax.set_ylim(0, 62)
    axes[0].set_ylabel("Global attack success rate (%)")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    save(fig, out_dir / "fig_ml_attack_global_asr.pdf")


def figure_diffpool_attack_curves(out_dir: Path) -> None:
    rows = read_csv(
        ROOT / "experiments/results/paperstyle_tsgn_diffpool_token_attacks/paperstyle_diffpool_attack_summary.csv"
    )
    operators = ["incoming", "outgoing", "diversification", "value", "combined"]
    labels = {
        "incoming": "Incoming",
        "outgoing": "Outgoing",
        "diversification": "Diversification",
        "value": "Value",
        "combined": "Combined",
    }
    colors = {
        "incoming": PALETTE["gray"],
        "outgoing": PALETTE["blue"],
        "diversification": PALETTE["green"],
        "value": PALETTE["orange"],
        "combined": PALETTE["red"],
    }
    markers = {"incoming": "o", "outgoing": "s", "diversification": "^", "value": "D", "combined": "P"}

    fig, ax = plt.subplots(figsize=(6.4, 2.55))
    for op in operators:
        op_rows = sorted((r for r in rows if r["operator"] == op), key=lambda r: int(r["budget"]))
        budgets = [int(r["budget"]) for r in op_rows]
        global_asr = [as_float(r, "global_ASR") for r in op_rows]
        ax.plot(
            budgets,
            global_asr,
            marker=markers[op],
            markersize=3.5,
            linewidth=1.25,
            label=labels[op],
            color=colors[op],
        )

    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("Attack budget")
    ax.set_ylabel("Global ASR")
    ax.set_ylim(0, 0.42)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    save(fig, out_dir / "fig_diffpool_primary_global_asr.pdf")


def figure_diffpool_topology(out_dir: Path) -> None:
    primary = read_csv(
        ROOT / "experiments/results/paperstyle_tsgn_diffpool_token_attacks/paperstyle_diffpool_attack_summary.csv"
    )
    topology = read_csv(
        ROOT
        / "experiments/results/paperstyle_tsgn_diffpool_topology_aware_attacks/paperstyle_diffpool_attack_summary.csv"
    )
    operators = ["incoming", "outgoing", "diversification", "value", "combined"]
    labels = ["Incoming", "Outgoing", "Divers.", "Value", "Combined"]

    def get(rows: list[dict[str, str]], op: str) -> float:
        row = next(r for r in rows if r["operator"] == op and r["budget"] == "2")
        return as_float(row, "global_ASR")

    primary_values = [get(primary, op) for op in operators]
    topology_values = [get(topology, op) for op in operators]

    fig, ax = plt.subplots(figsize=(6.2, 2.45))
    x = list(range(len(operators)))
    width = 0.34
    ax.bar(
        [v - width / 2 for v in x],
        primary_values,
        width=width,
        label="Primary",
        color=PALETTE["blue"],
        edgecolor="white",
        linewidth=0.4,
    )
    ax.bar(
        [v + width / 2 for v in x],
        topology_values,
        width=width,
        label="Topology-aware",
        color=PALETTE["orange"],
        edgecolor="white",
        linewidth=0.4,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Global ASR")
    ax.set_ylim(0, 0.43)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    for xpos, value in zip([v + width / 2 for v in x], topology_values):
        ax.text(xpos, value + 0.012, f"{value:.2f}", ha="center", va="bottom", fontsize=6.5)
    save(fig, out_dir / "fig_diffpool_topology_budget2.pdf")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()

    setup_style()
    figure_clean_performance(args.out_dir)
    figure_attackability(args.out_dir)
    figure_ml_attack_curves(args.out_dir)
    figure_diffpool_attack_curves(args.out_dir)
    figure_diffpool_topology(args.out_dir)


if __name__ == "__main__":
    main()
