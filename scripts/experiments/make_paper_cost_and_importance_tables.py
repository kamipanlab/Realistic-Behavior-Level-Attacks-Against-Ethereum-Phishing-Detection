#!/usr/bin/env python3
# KamiPan Lab 2026
"""Build paper-ready cost and feature-importance tables from saved results."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


FEATURE_LABELS = {
    "average_number_of_incoming_transactions_per_day_normal": "Average incoming transactions per day (normal)",
    "average_number_of_incoming_transactions_per_day_all": "Average incoming transactions per day (all aggregate)",
    "time_since_first_until_last_transaction_all": "Time from first to last transaction (all aggregate)",
    "maximum_amount_ever_received_all": "Maximum received amount (all aggregate)",
    "average_time_between_incoming_transactions_all": "Average time between incoming transactions (all aggregate)",
    "proportion_of_unique_incoming_addresses_out_of_all_incoming_transactions_normal": "Unique incoming address ratio (normal)",
    "proportion_of_amount_sent_by_normal_transactions_out_of_all_amount_transferred": "Normal sent amount / all transferred amount",
    "average_time_between_incoming_transactions_normal": "Average time between incoming transactions (normal)",
    "minimum_amount_ever_received_normal": "Minimum received amount (normal)",
    "total_number_of_incoming_transactions_normal": "Incoming transaction count (normal)",
}

MODEL_LABELS = {
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "paperstyle_temporal_tsgn_diffpool_rf": "TSGN+DiffPool",
}
MODEL_ORDER = {"xgboost": 0, "lightgbm": 1}

OPERATOR_LABELS = {
    "incoming": "Incoming",
    "outgoing": "Outgoing",
    "diversification": "Diversification",
    "value": "Value",
    "combined": "Combined",
}


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def normalize_success(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().map({"true": True, "false": False})


def format_eth(value: float) -> str:
    if value < 1e-12:
        return r"$<10^{-12}$"
    if value < 0.01:
        return f"{value:.2e}"
    if value < 10:
        return f"{value:.3f}"
    return f"{value:.1f}"


def make_top10_feature_importance(out_dir: Path) -> pd.DataFrame:
    importance = read_csv(ROOT / "experiments/results/feature_importance_132/shap_feature_importance.csv")
    train = importance[importance["split"] == "train"].copy()
    pivot = (
        train.pivot_table(
            index=["feature", "scope_group", "semantic_category"],
            columns="model",
            values="normalized_importance",
        )
        .reset_index()
        .rename_axis(None, axis=1)
    )
    pivot["average_importance"] = pivot[["xgboost", "lightgbm"]].mean(axis=1)
    top10 = pivot.sort_values("average_importance", ascending=False).head(10).copy()
    top10.insert(0, "rank", range(1, len(top10) + 1))
    top10["display_feature"] = top10["feature"].map(FEATURE_LABELS).fillna(top10["feature"])
    top10 = top10[
        [
            "rank",
            "display_feature",
            "semantic_category",
            "xgboost",
            "lightgbm",
            "average_importance",
        ]
    ]
    top10.to_csv(out_dir / "feature_importance_top10_train.csv", index=False)
    return top10


def make_ml_cost_table(out_dir: Path) -> pd.DataFrame:
    result_dir = ROOT / "experiments/results/behavior_attacks_main"
    summary = read_csv(result_dir / "attack_summary.csv")
    cost = read_csv(result_dir / "attack_cost_summary.csv")
    keys = ["model", "operator", "strategy", "budget", "combined_allocation"]
    frame = summary.merge(cost, on=keys, validate="one_to_one")
    frame = frame[(frame["budget"] == 50) & frame["operator"].isin(OPERATOR_LABELS)].copy()
    frame["model_order"] = frame["model"].map(MODEL_ORDER).fillna(99)
    frame["operator_order"] = frame["operator"].map({op: i for i, op in enumerate(OPERATOR_LABELS)})
    frame = frame.sort_values(["model_order", "operator_order"])
    frame["model_label"] = frame["model"].map(MODEL_LABELS).fillna(frame["model"])
    frame["operator_label"] = frame["operator"].map(OPERATOR_LABELS).fillna(frame["operator"])
    frame["avg_span_days"] = frame["avg_attack_time_span_seconds"] / 86400.0
    output = frame[
        [
            "model_label",
            "operator_label",
            "eligible_targets",
            "conditional_ASR",
            "global_ASR",
            "avg_added_tx",
            "median_added_tx",
            "avg_aux_addresses",
            "avg_total_transferred_eth",
            "median_total_transferred_eth",
            "avg_span_days",
        ]
    ].rename(
        columns={
            "model_label": "model",
            "operator_label": "operator",
            "conditional_ASR": "conditional_asr",
            "global_ASR": "global_asr",
            "avg_added_tx": "avg_added_transactions",
            "median_added_tx": "median_added_transactions",
            "avg_aux_addresses": "avg_auxiliary_addresses",
            "avg_total_transferred_eth": "avg_transferred_eth",
            "median_total_transferred_eth": "median_transferred_eth",
        }
    )
    output.to_csv(out_dir / "ml_attack_cost_budget50.csv", index=False)
    return output


def summarize_diffpool_cost(name: str, result_dir: Path, out_dir: Path) -> pd.DataFrame:
    summary = read_csv(result_dir / "paperstyle_diffpool_attack_summary.csv")
    results = read_csv(result_dir / "paperstyle_diffpool_attack_results.csv")
    summary = summary[summary["budget"] == 2].copy()
    results = results[results["budget"] == 2].copy()
    results["success"] = normalize_success(results["success"])
    for column in [
        "actual_added_tx_count",
        "auxiliary_address_count",
        "total_transferred_value_eth",
        "attack_time_span_seconds",
    ]:
        results[column] = pd.to_numeric(results[column], errors="coerce")
    resource = (
        results.groupby(["operator", "combined_allocation"], dropna=False)
        .agg(
            avg_added_transactions=("actual_added_tx_count", "mean"),
            median_added_transactions=("actual_added_tx_count", "median"),
            avg_auxiliary_addresses=("auxiliary_address_count", "mean"),
            median_auxiliary_addresses=("auxiliary_address_count", "median"),
            avg_transferred_eth=("total_transferred_value_eth", "mean"),
            median_transferred_eth=("total_transferred_value_eth", "median"),
            avg_span_days=("attack_time_span_seconds", lambda s: s.mean() / 86400.0),
        )
        .reset_index()
    )
    merged = summary.merge(resource, on=["operator", "combined_allocation"], validate="one_to_one")
    merged["setting"] = name
    merged["operator_label"] = merged["operator"].map(OPERATOR_LABELS).fillna(merged["operator"])
    output = merged[
        [
            "setting",
            "operator_label",
            "eligible_targets",
            "conditional_ASR",
            "global_ASR",
            "avg_added_transactions",
            "median_added_transactions",
            "avg_auxiliary_addresses",
            "avg_transferred_eth",
            "median_transferred_eth",
            "avg_span_days",
        ]
    ].rename(
        columns={
            "operator_label": "operator",
            "conditional_ASR": "conditional_asr",
            "global_ASR": "global_asr",
        }
    )
    output.to_csv(out_dir / f"diffpool_{name.lower().replace('-', '_')}_cost_budget2.csv", index=False)
    return output


def make_diffpool_cost_table(out_dir: Path) -> pd.DataFrame:
    primary = summarize_diffpool_cost(
        "Primary",
        ROOT / "experiments/results/paperstyle_tsgn_diffpool_token_attacks",
        out_dir,
    )
    topology = summarize_diffpool_cost(
        "Topology-aware",
        ROOT / "experiments/results/paperstyle_tsgn_diffpool_topology_aware_attacks",
        out_dir,
    )
    output = pd.concat([primary, topology], ignore_index=True)
    output.to_csv(out_dir / "diffpool_attack_cost_budget2.csv", index=False)
    return output


def print_latex_rows(top10: pd.DataFrame, ml_cost: pd.DataFrame, diffpool_cost: pd.DataFrame) -> None:
    print("% Top-10 feature importance rows")
    for row in top10.itertuples(index=False):
        print(
            f"{row.rank} & {row.display_feature} & {row.semantic_category} & "
            f"{row.xgboost:.4f} & {row.lightgbm:.4f} & {row.average_importance:.4f} \\\\"
        )
    print("\n% ML cost rows")
    for row in ml_cost.itertuples(index=False):
        print(
            f"{row.model} & {row.operator} & {row.conditional_asr:.4f} & {row.global_asr:.4f} & "
            f"{row.avg_added_transactions:.2f} & {row.avg_auxiliary_addresses:.2f} & "
            f"{format_eth(row.avg_transferred_eth)} \\\\"
        )
    print("\n% DiffPool cost rows")
    for row in diffpool_cost.itertuples(index=False):
        print(
            f"{row.setting} & {row.operator} & {row.conditional_asr:.4f} & {row.global_asr:.4f} & "
            f"{row.avg_added_transactions:.2f} & {row.avg_auxiliary_addresses:.2f} & "
            f"{format_eth(row.avg_transferred_eth)} \\\\"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "experiments/results/paper_cost_and_importance",
    )
    args = parser.parse_args()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    top10 = make_top10_feature_importance(out_dir)
    ml_cost = make_ml_cost_table(out_dir)
    diffpool_cost = make_diffpool_cost_table(out_dir)
    print_latex_rows(top10, ml_cost, diffpool_cost)


if __name__ == "__main__":
    main()
