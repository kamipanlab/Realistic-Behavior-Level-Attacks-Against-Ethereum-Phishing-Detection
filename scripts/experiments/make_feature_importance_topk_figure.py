#!/usr/bin/env python3
# KamiPan Lab 2026
"""Create the paper figure for top-k normalized SHAP feature importance."""

from __future__ import annotations

import argparse
import math
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for import_path in (SCRIPT_DIR, REPO_ROOT):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

MODEL_LABELS = {
    "xgboost": "EtherShield-XGB",
    "lightgbm": "EtherShield-LGBM",
}

BAR_COLOR = "#4c78a8"

DISPLAY_NAME_OVERRIDES = {
    "proportion_of_amount_sent_by_normal_transactions_out_of_all_amount_transferred":
        "Normal sent amount / all transferred amount",
    "proportion_of_amount_received_by_normal_transactions_out_of_all_amount_transferred":
        "Normal received amount / all transferred amount",
    "proportion_of_amount_sent_by_internal_transactions_out_of_all_amount_transferred":
        "Internal sent amount / all transferred amount",
    "proportion_of_amount_received_by_internal_transactions_out_of_all_transferred_amount":
        "Internal received amount / all transferred amount",
    "proportion_of_all_outgoing_transactions_out_of_all_transactions":
        "Outgoing transaction share",
    "proportion_of_all_incoming_transactions_out_of_all_transactions":
        "Incoming transaction share",
    "proportion_of_unique_incoming_addresses_out_of_all_incoming_transactions":
        "Unique incoming address ratio",
    "proportion_of_unique_outgoing_addresses_out_of_all_outgoing_transactions":
        "Unique outgoing address ratio",
    "average_number_of_incoming_transactions_per_day":
        "Average incoming transactions per day",
    "average_number_of_outgoing_transactions_per_day":
        "Average outgoing transactions per day",
    "average_number_of_transactions_per_day":
        "Average transactions per day",
    "average_time_between_incoming_transactions":
        "Average time between incoming transactions",
    "average_time_between_outgoing_transactions":
        "Average time between outgoing transactions",
    "time_since_first_until_last_transaction":
        "Time from first to last transaction",
    "total_number_of_incoming_transactions":
        "Incoming transaction count",
    "number_of_unique_incoming_addresses":
        "Unique incoming addresses",
    "number_of_unique_outgoing_addresses":
        "Unique outgoing addresses",
    "minimum_amount_ever_received":
        "Minimum received amount",
    "maximum_amount_ever_received":
        "Maximum received amount",
    "minimum_amount_ever_sent":
        "Minimum sent amount",
    "maximum_amount_ever_sent":
        "Maximum sent amount",
    "total_amount_ever_received":
        "Total received amount",
    "total_amount_ever_sent":
        "Total sent amount",
    "average_amount_received_for_each_transaction":
        "Average received amount per transaction",
    "average_amount_sent_for_each_transaction":
        "Average sent amount per transaction",
    "shortest_interval_between_two_transactions":
        "Shortest transaction interval",
    "longest_interval_between_two_transactions":
        "Longest transaction interval",
}

SCOPE_LABELS = {
    "normal": "normal",
    "internal": "internal",
    "all": "all aggregate",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=REPO_ROOT / "experiments/results/feature_importance_132/shap_feature_importance.csv",
        help="SHAP feature-importance CSV containing normalized_importance.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "experiments/results/feature_importance_132",
        help="Directory for PDF, PNG, and plotted-data CSV outputs.",
    )
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument("--top-k", type=int, default=10)
    return parser.parse_args()


def strip_scope(feature: str) -> tuple[str, str | None]:
    for scope in SCOPE_LABELS:
        suffix = f"_{scope}"
        if feature.endswith(suffix):
            return feature[: -len(suffix)], scope
    return feature, None


def humanize_feature(feature: str) -> str:
    if feature in DISPLAY_NAME_OVERRIDES:
        return DISPLAY_NAME_OVERRIDES[feature]

    base, scope = strip_scope(feature)
    base_label = DISPLAY_NAME_OVERRIDES.get(base)
    if base_label is None:
        base_label = base.replace("_", " ")
        base_label = base_label.replace("out of all", "ratio of")
        base_label = base_label[0].upper() + base_label[1:]

    if scope is not None:
        return f"{base_label} ({SCOPE_LABELS[scope]})"
    return base_label


def wrapped_labels(labels: list[str], width: int = 30) -> list[str]:
    return [
        "\n".join(textwrap.wrap(label, width=width, break_long_words=False))
        for label in labels
    ]


def load_plot_data(input_csv: Path, split: str, top_k: int) -> pd.DataFrame:
    data = pd.read_csv(input_csv)
    required = {
        "model",
        "split",
        "rank",
        "feature",
        "semantic_category",
        "normalized_importance",
    }
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    selected_parts = []
    for model in MODEL_LABELS:
        selected = data[(data["model"] == model) & (data["split"] == split)].copy()
        if selected.empty:
            raise ValueError(f"No rows found for {model}/{split}")
        total_importance = selected["normalized_importance"].sum()
        if not math.isclose(total_importance, 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(
                f"Normalized importance for {model}/{split} sums to {total_importance}"
            )
        selected = selected.sort_values("normalized_importance", ascending=False).head(top_k)
        selected["rank"] = range(1, len(selected) + 1)
        selected["model_label"] = selected["model"].map(MODEL_LABELS)
        selected["feature_label"] = selected["feature"].map(humanize_feature)
        selected_parts.append(selected)

    return pd.concat(selected_parts, ignore_index=True)


def save_plotted_csv(plot_data: pd.DataFrame, output_dir: Path, top_k: int) -> Path:
    output = plot_data[
        ["model_label", "rank", "feature_label", "normalized_importance"]
    ].rename(
        columns={
            "model_label": "model",
            "feature_label": "feature",
            "normalized_importance": "importance",
        }
    )
    csv_path = output_dir / f"fig_feature_importance_top{top_k}_data.csv"
    output.to_csv(csv_path, index=False)
    return csv_path


def make_figure(plot_data: pd.DataFrame, output_dir: Path, top_k: int) -> tuple[Path, Path]:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.4,
            "ytick.labelsize": 9.2,
            "legend.fontsize": 9.4,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    max_importance = float(plot_data["normalized_importance"].max())
    x_max = math.ceil((max_importance * 1.22) / 0.005) * 0.005

    figure_height = 5.35 if top_k <= 10 else 8.1
    fig, axes = plt.subplots(1, 2, figsize=(8.4, figure_height), sharex=True)
    fig.subplots_adjust(left=0.18, right=0.985, top=0.86, bottom=0.13, wspace=0.78)

    for axis, model, panel in zip(axes, MODEL_LABELS.values(), ("(a)", "(b)")):
        subset = plot_data[plot_data["model_label"] == model].copy()
        subset = subset.sort_values("normalized_importance", ascending=True)
        positions = list(range(len(subset)))

        axis.barh(
            positions,
            subset["normalized_importance"],
            color=BAR_COLOR,
            edgecolor="white",
            linewidth=0.6,
            height=0.72,
        )
        axis.set_yticks(positions)
        axis.set_yticklabels(wrapped_labels(subset["feature_label"].tolist(), width=32))
        axis.set_xlim(0, x_max)
        axis.set_xlabel("SHAP importance")
        axis.set_title(f"{panel} {model}", fontweight="bold", pad=8)
        axis.grid(axis="x", color="#d9d9d9", linewidth=0.6, alpha=0.8)
        axis.set_axisbelow(True)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.spines["left"].set_color("#666666")
        axis.spines["bottom"].set_color("#666666")
        axis.tick_params(axis="y", length=0)

        for position, importance in zip(positions, subset["normalized_importance"]):
            axis.text(
                importance + x_max * 0.012,
                position,
                f"{importance:.4f}",
                va="center",
                ha="left",
                fontsize=8.8,
                color="#222222",
            )

    pdf_path = output_dir / f"fig_feature_importance_top{top_k}.pdf"
    png_path = output_dir / f"fig_feature_importance_top{top_k}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return pdf_path, png_path


def print_summary(plot_data: pd.DataFrame) -> None:
    print("Top 5 features by model:")
    for model in MODEL_LABELS.values():
        subset = plot_data[plot_data["model_label"] == model].sort_values("rank")
        print(f"\n{model}")
        for row in subset.head(5).itertuples(index=False):
            print(
                f"  {int(row.rank)}. {row.feature_label} "
                f"({row.normalized_importance:.4f})"
            )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    plot_data = load_plot_data(args.input_csv, args.split, args.top_k)
    csv_path = save_plotted_csv(plot_data, args.output_dir, args.top_k)
    pdf_path, png_path = make_figure(plot_data, args.output_dir, args.top_k)

    print(f"Saved PDF: {pdf_path}")
    print(f"Saved PNG: {png_path}")
    print(f"Saved CSV: {csv_path}")
    print_summary(plot_data)


if __name__ == "__main__":
    main()
