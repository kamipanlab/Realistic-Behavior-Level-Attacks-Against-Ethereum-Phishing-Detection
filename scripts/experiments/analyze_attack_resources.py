#!/usr/bin/env python3
# KamiPan Lab 2026
"""Section 5.4: Attack Resource and Feasibility Analysis.

This script consumes the saved Section 5.3 behavior-attack outputs. It does
not rerun attacks and deliberately keeps transaction, address, and capital
resources separate. No weighted attack-cost score is created.
"""

import argparse
import math
import os
import tempfile
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "eth_phishing_matplotlib")
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = SCRIPT_DIR / "results" / "behavior_attacks_main"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "results" / "attack_resource_feasibility"

GROUP_COLUMNS = [
    "model",
    "operator",
    "strategy",
    "combined_allocation",
    "budget",
]
OPERATOR_ORDER = ["incoming", "outgoing", "diversification", "value", "combined"]
OPERATOR_COLORS = {
    "incoming": "#4C78A8",
    "outgoing": "#F58518",
    "diversification": "#54A24B",
    "value": "#E45756",
    "combined": "#B279A2",
}
MODEL_MARKERS = {"xgboost": "o", "lightgbm": "s"}
MODEL_LINESTYLES = {"xgboost": "-", "lightgbm": "--"}
DEFAULT_MIN_MEANINGFUL_ETH = 1e-12
SIGNIFICANT_RELATIVE_RESOURCE_INCREASE = 0.50
MARGINAL_ABSOLUTE_ASR_GAIN = 0.01
MARGINAL_RELATIVE_ASR_GAIN = 0.05


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Analyze independent transaction, address, and ETH resource dimensions "
            "from saved Section 5.3 behavior attacks."
        )
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing Section 5.3 CSV outputs.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for Section 5.4 tables, figures, and discussion.",
    )
    parser.add_argument(
        "--moderate_budget",
        type=int,
        default=20,
        help="Budget used for the practical-feasibility comparison (default: 20).",
    )
    parser.add_argument(
        "--saturation_budgets",
        default="20,50,100",
        help="Three comma-separated budgets for saturation analysis.",
    )
    parser.add_argument(
        "--min_meaningful_eth",
        type=float,
        default=DEFAULT_MIN_MEANINGFUL_ETH,
        help=(
            "Minimum average transferred ETH used as a valid denominator for "
            "capital-efficiency ratios (default: 1e-12 ETH)."
        ),
    )
    args = parser.parse_args()
    try:
        budgets = tuple(int(value.strip()) for value in args.saturation_budgets.split(","))
    except ValueError as error:
        raise SystemExit("--saturation_budgets must contain integers") from error
    if len(budgets) != 3 or sorted(budgets) != list(budgets):
        raise SystemExit("--saturation_budgets must contain three increasing budgets")
    if args.min_meaningful_eth <= 0:
        raise SystemExit("--min_meaningful_eth must be positive")
    args.saturation_budgets = budgets
    args.input_dir = args.input_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    return args


def require_columns(frame, columns, filename):
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{filename} is missing required columns: {missing}")


def coerce_boolean(series):
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    normalized = series.astype(str).str.strip().str.lower()
    mapping = {"true": True, "1": True, "yes": True, "false": False, "0": False, "no": False}
    invalid = sorted(set(normalized.dropna()) - set(mapping))
    if invalid:
        raise ValueError(f"Unrecognized Boolean values: {invalid[:5]}")
    return normalized.map(mapping).fillna(False).astype(bool)


def load_inputs(input_dir):
    paths = {
        "results": input_dir / "attack_results.csv",
        "summary": input_dir / "attack_summary.csv",
        "generated": input_dir / "generated_transactions.csv",
        "cost": input_dir / "attack_cost_summary.csv",
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing Section 5.3 outputs:\n" + "\n".join(missing))

    results = pd.read_csv(paths["results"], low_memory=False)
    summary = pd.read_csv(paths["summary"], low_memory=False)
    cost = pd.read_csv(paths["cost"], low_memory=False)
    generated_usecols = [
        "model",
        "operator",
        "strategy",
        "budget",
        "address",
        "combined_allocation",
    ]
    generated_header = pd.read_csv(paths["generated"], nrows=0).columns.tolist()
    generated = pd.read_csv(
        paths["generated"],
        usecols=[column for column in generated_usecols if column in generated_header],
        low_memory=False,
    )
    return results, summary, generated, cost


def prepare_results(results):
    required = [
        "model",
        "operator",
        "strategy",
        "budget",
        "address",
        "success",
        "auxiliary_address_count",
        "clean_phishing_prob",
        "adv_phishing_prob",
    ]
    require_columns(results, required, "attack_results.csv")

    if "combined_allocation" not in results:
        results["combined_allocation"] = "not_applicable"
    results["combined_allocation"] = results["combined_allocation"].fillna("not_applicable")

    tx_column = (
        "actual_added_tx_count"
        if "actual_added_tx_count" in results
        else "added_tx_count"
    )
    if tx_column not in results:
        raise ValueError("attack_results.csv has no actual transaction-count column")
    results["actual_added_tx_count"] = pd.to_numeric(results[tx_column], errors="coerce")

    eth_columns = {
        "incoming_eth": ("total_incoming_value_eth", "total_incoming_value"),
        "outgoing_eth": ("total_outgoing_value_eth", "total_outgoing_value"),
        "transferred_eth": ("total_transferred_value_eth", "total_transferred_value"),
    }
    for destination, (eth_column, wei_column) in eth_columns.items():
        if eth_column in results:
            results[destination] = pd.to_numeric(results[eth_column], errors="coerce")
        elif wei_column in results:
            results[destination] = pd.to_numeric(results[wei_column], errors="coerce") / 1e18
        else:
            raise ValueError(f"attack_results.csv has neither {eth_column} nor {wei_column}")

    numeric_columns = [
        "budget",
        "actual_added_tx_count",
        "auxiliary_address_count",
        "incoming_eth",
        "outgoing_eth",
        "transferred_eth",
        "clean_phishing_prob",
        "adv_phishing_prob",
    ]
    for column in numeric_columns:
        results[column] = pd.to_numeric(results[column], errors="coerce")
    results["success"] = coerce_boolean(results["success"])
    results["probability_drop"] = (
        results["clean_phishing_prob"] - results["adv_phishing_prob"]
    )
    changed_feature_column = (
        "number_of_changed_features"
        if "number_of_changed_features" in results
        else "l0_feature_delta"
    )
    if changed_feature_column in results:
        results["changed_feature_count"] = pd.to_numeric(
            results[changed_feature_column], errors="coerce"
        )
    else:
        results["changed_feature_count"] = np.nan

    finite_columns = [
        "actual_added_tx_count",
        "auxiliary_address_count",
        "incoming_eth",
        "outgoing_eth",
        "transferred_eth",
        "probability_drop",
    ]
    finite = np.isfinite(results[finite_columns].to_numpy(dtype=float)).all(axis=1)
    if not finite.all():
        bad = int((~finite).sum())
        raise ValueError(f"attack_results.csv contains {bad} rows with NaN/Inf resources")
    if (results[["actual_added_tx_count", "auxiliary_address_count", "transferred_eth"]] < 0).any().any():
        raise ValueError("Resource values must be non-negative")
    if (results["actual_added_tx_count"] > results["budget"]).any():
        raise ValueError("Actual added transaction count exceeds the maximum budget")
    if results.duplicated(GROUP_COLUMNS + ["address"]).any():
        duplicates = int(results.duplicated(GROUP_COLUMNS + ["address"]).sum())
        raise ValueError(f"Found {duplicates} duplicate target/configuration result rows")
    return results


def validate_source_consistency(results, summary, generated, cost):
    """Cross-check saved Section 5.3 outputs without changing their values."""
    require_columns(summary, ["model", "operator", "strategy", "budget"], "attack_summary.csv")
    require_columns(cost, ["model", "operator", "strategy", "budget"], "attack_cost_summary.csv")
    if "combined_allocation" not in summary:
        summary["combined_allocation"] = "not_applicable"
    if "combined_allocation" not in cost:
        cost["combined_allocation"] = "not_applicable"
    summary["combined_allocation"] = summary["combined_allocation"].fillna("not_applicable")
    cost["combined_allocation"] = cost["combined_allocation"].fillna("not_applicable")
    summary["budget"] = pd.to_numeric(summary["budget"], errors="coerce")
    cost["budget"] = pd.to_numeric(cost["budget"], errors="coerce")

    computed = (
        results.groupby(GROUP_COLUMNS, dropna=False)
        .agg(computed_asr=("success", "mean"), computed_added_tx=("actual_added_tx_count", "mean"))
        .reset_index()
    )
    asr_column = "conditional_ASR" if "conditional_ASR" in summary else "ASR"
    if asr_column in summary:
        check = computed.merge(
            summary[GROUP_COLUMNS + [asr_column]], on=GROUP_COLUMNS, how="left", validate="one_to_one"
        )
        if check[asr_column].isna().any() or not np.allclose(
            check["computed_asr"], check[asr_column], atol=1e-10, rtol=1e-8
        ):
            raise ValueError("Per-target ASR does not match attack_summary.csv")

    if "avg_added_tx" in cost:
        check = computed.merge(
            cost[GROUP_COLUMNS + ["avg_added_tx"]], on=GROUP_COLUMNS, how="left", validate="one_to_one"
        )
        if check["avg_added_tx"].isna().any() or not np.allclose(
            check["computed_added_tx"], check["avg_added_tx"], atol=1e-10, rtol=1e-8
        ):
            raise ValueError("Per-target transaction means do not match attack_cost_summary.csv")

    generated_required = ["model", "operator", "strategy", "budget", "address"]
    require_columns(generated, generated_required, "generated_transactions.csv")
    if "combined_allocation" not in generated:
        generated["combined_allocation"] = "not_applicable"
    generated["combined_allocation"] = generated["combined_allocation"].fillna("not_applicable")
    generated["budget"] = pd.to_numeric(generated["budget"], errors="coerce")
    tx_counts = (
        generated.groupby(GROUP_COLUMNS + ["address"], dropna=False)
        .size()
        .rename("generated_row_count")
        .reset_index()
    )
    check = results[GROUP_COLUMNS + ["address", "actual_added_tx_count"]].merge(
        tx_counts, on=GROUP_COLUMNS + ["address"], how="left", validate="one_to_one"
    )
    check["generated_row_count"] = check["generated_row_count"].fillna(0)
    if not np.array_equal(
        check["actual_added_tx_count"].to_numpy(dtype=int),
        check["generated_row_count"].to_numpy(dtype=int),
    ):
        raise ValueError("generated_transactions.csv count does not match actual_added_tx_count")


def describe_resource(grouped, column, prefix):
    return grouped[column].agg(
        **{
            f"average_{prefix}": "mean",
            f"median_{prefix}": "median",
            f"minimum_{prefix}": "min",
            f"maximum_{prefix}": "max",
            f"std_{prefix}": "std",
        }
    )


def build_resource_summaries(results):
    grouped = results.groupby(GROUP_COLUMNS, dropna=False)
    common = grouped.agg(
        attack_attempts=("address", "size"),
        successful_attacks=("success", "sum"),
        conditional_ASR=("success", "mean"),
        average_probability_drop=("probability_drop", "mean"),
    )

    transaction = common.join(
        describe_resource(grouped, "actual_added_tx_count", "actual_added_transactions")
    ).reset_index()
    address = common.join(
        describe_resource(grouped, "auxiliary_address_count", "auxiliary_addresses")
    ).reset_index()

    capital = common.copy()
    for source, prefix in [
        ("incoming_eth", "incoming_eth"),
        ("outgoing_eth", "outgoing_eth"),
        ("transferred_eth", "total_transferred_eth"),
    ]:
        capital = capital.join(describe_resource(grouped, source, prefix))
        capital[f"aggregate_{prefix}"] = grouped[source].sum()
    capital = capital.reset_index()

    configuration = common.join(
        grouped.agg(
            average_added_transactions=("actual_added_tx_count", "mean"),
            median_added_transactions=("actual_added_tx_count", "median"),
            average_auxiliary_addresses=("auxiliary_address_count", "mean"),
            median_auxiliary_addresses=("auxiliary_address_count", "median"),
            average_incoming_eth=("incoming_eth", "mean"),
            average_outgoing_eth=("outgoing_eth", "mean"),
            average_transferred_eth=("transferred_eth", "mean"),
            median_transferred_eth=("transferred_eth", "median"),
            average_changed_features=("changed_feature_count", "mean"),
        )
    ).reset_index()
    return transaction, address, capital, configuration


def safe_ratio(numerator, denominator, minimum_denominator=0.0):
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    output = np.full_like(numerator, np.nan, dtype=float)
    valid = np.isfinite(denominator) & (denominator > minimum_denominator)
    return np.divide(numerator, denominator, out=output, where=valid)


def build_efficiency_summary(configuration, min_meaningful_eth):
    efficiency = configuration.copy()
    # Explicit aliases retain the terminology used in the Section 5.3 files.
    efficiency["avg_actual_added_tx_count"] = efficiency["average_added_transactions"]
    efficiency["avg_auxiliary_address_count"] = efficiency["average_auxiliary_addresses"]
    efficiency["avg_total_transferred_value_eth"] = efficiency[
        "average_transferred_eth"
    ]
    efficiency["asr_per_added_transaction"] = safe_ratio(
        efficiency["conditional_ASR"], efficiency["average_added_transactions"]
    )
    efficiency["asr_per_auxiliary_address"] = safe_ratio(
        efficiency["conditional_ASR"], efficiency["average_auxiliary_addresses"]
    )
    efficiency["asr_per_transferred_eth"] = safe_ratio(
        efficiency["conditional_ASR"],
        efficiency["average_transferred_eth"],
        minimum_denominator=min_meaningful_eth,
    )
    efficiency["asr_per_eth"] = efficiency["asr_per_transferred_eth"]
    efficiency["probability_drop_per_added_transaction"] = safe_ratio(
        efficiency["average_probability_drop"], efficiency["average_added_transactions"]
    )
    efficiency["probability_drop_per_eth"] = safe_ratio(
        efficiency["average_probability_drop"],
        efficiency["average_transferred_eth"],
        minimum_denominator=min_meaningful_eth,
    )
    efficiency["capital_efficiency_denominator_valid"] = (
        efficiency["average_transferred_eth"] > min_meaningful_eth
    )
    efficiency["minimum_meaningful_eth_threshold"] = min_meaningful_eth
    return efficiency


def correlation_pair(x, y):
    pair = pd.DataFrame({"x": x, "y": y}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(pair) < 2 or pair["x"].nunique() < 2 or pair["y"].nunique() < 2:
        return np.nan, np.nan, len(pair)
    pearson = float(pair["x"].corr(pair["y"], method="pearson"))
    spearman = float(pair["x"].rank(method="average").corr(pair["y"].rank(method="average")))
    return pearson, spearman, len(pair)


def build_correlation_summary(configuration):
    resources = {
        "added_transactions": "average_added_transactions",
        "auxiliary_addresses": "average_auxiliary_addresses",
        "transferred_eth": "average_transferred_eth",
    }
    rows = []
    scopes = [("all_models", "all", configuration)]
    scopes.extend(("model", model, frame) for model, frame in configuration.groupby("model"))
    for scope, scope_value, frame in scopes:
        for resource_name, resource_column in resources.items():
            pearson, spearman, sample_size = correlation_pair(
                frame[resource_column], frame["conditional_ASR"]
            )
            rows.append(
                {
                    "scope": scope,
                    "scope_value": scope_value,
                    "resource_dimension": resource_name,
                    "configuration_count": sample_size,
                    "pearson_correlation_with_asr": pearson,
                    "spearman_correlation_with_asr": spearman,
                }
            )
    return pd.DataFrame(rows)


def relative_change(old_value, new_value):
    if not np.isfinite(old_value) or not np.isfinite(new_value) or abs(old_value) <= 1e-15:
        return np.nan
    return (new_value - old_value) / abs(old_value)


def build_saturation_summary(
    configuration, saturation_budgets, min_meaningful_eth
):
    b1, b2, b3 = saturation_budgets
    rows = []
    identity_columns = ["model", "operator", "strategy", "combined_allocation"]
    metrics = {
        "asr": "conditional_ASR",
        "added_transactions": "average_added_transactions",
        "auxiliary_addresses": "average_auxiliary_addresses",
        "transferred_eth": "average_transferred_eth",
    }
    for identity, frame in configuration.groupby(identity_columns, dropna=False):
        by_budget = frame.set_index("budget")
        if not all(budget in by_budget.index for budget in saturation_budgets):
            continue
        row = dict(zip(identity_columns, identity))
        # Preserve the original 20/50/100 analysis and add the preceding
        # moderate step (normally 10->20) when it is available.
        earlier_budgets = sorted(
            int(budget) for budget in by_budget.index.unique() if budget < b1
        )
        consecutive_budgets = (
            [earlier_budgets[-1], b1, b2, b3]
            if earlier_budgets
            else [b1, b2, b3]
        )
        for metric_name, column in metrics.items():
            values = [float(by_budget.loc[budget, column]) for budget in saturation_budgets]
            for budget, value in zip(saturation_budgets, values):
                row[f"{metric_name}_budget_{budget}"] = value
            row[f"{metric_name}_increase_{b1}_to_{b2}"] = values[1] - values[0]
            row[f"{metric_name}_increase_{b2}_to_{b3}"] = values[2] - values[1]
            row[f"{metric_name}_increase_{b1}_to_{b3}"] = values[2] - values[0]

            for budget in consecutive_budgets:
                row[f"{metric_name}_budget_{budget}"] = float(
                    by_budget.loc[budget, column]
                )

        diminishing_intervals = []
        for from_budget, to_budget in zip(
            consecutive_budgets[:-1], consecutive_budgets[1:]
        ):
            interval = f"{from_budget}_to_{to_budget}"
            old_asr = row[f"asr_budget_{from_budget}"]
            new_asr = row[f"asr_budget_{to_budget}"]
            absolute_asr_gain = new_asr - old_asr
            relative_asr_gain = relative_change(old_asr, new_asr)
            row[f"asr_increase_{interval}"] = absolute_asr_gain
            row[f"relative_asr_gain_{interval}"] = relative_asr_gain

            significant_dimensions = []
            for resource_name in [
                "added_transactions",
                "auxiliary_addresses",
                "transferred_eth",
            ]:
                old_resource = row[f"{resource_name}_budget_{from_budget}"]
                new_resource = row[f"{resource_name}_budget_{to_budget}"]
                absolute_increase = new_resource - old_resource
                relative_increase = relative_change(old_resource, new_resource)
                row[f"{resource_name}_increase_{interval}"] = absolute_increase
                row[f"relative_{resource_name}_increase_{interval}"] = relative_increase
                significant = bool(
                    np.isfinite(relative_increase)
                    and relative_increase >= SIGNIFICANT_RELATIVE_RESOURCE_INCREASE
                )
                if resource_name == "transferred_eth" and new_resource <= min_meaningful_eth:
                    significant = False
                row[f"significant_{resource_name}_increase_{interval}"] = significant
                if significant:
                    significant_dimensions.append(resource_name)

            marginal_asr = bool(
                absolute_asr_gain <= MARGINAL_ABSOLUTE_ASR_GAIN
                or (
                    np.isfinite(relative_asr_gain)
                    and relative_asr_gain <= MARGINAL_RELATIVE_ASR_GAIN
                )
            )
            diminishing = bool(marginal_asr and significant_dimensions)
            row[f"marginal_asr_improvement_{interval}"] = marginal_asr
            row[f"significant_resource_dimensions_{interval}"] = ";".join(
                significant_dimensions
            )
            row[f"diminishing_returns_{interval}"] = diminishing
            if diminishing:
                diminishing_intervals.append(f"{from_budget}->{to_budget}")

        early_gain = max(row[f"asr_increase_{b1}_to_{b2}"], 0.0)
        late_gain = max(row[f"asr_increase_{b2}_to_{b3}"], 0.0)
        ratio = late_gain / early_gain if early_gain > 0 else np.nan
        absolute_plateau = late_gain <= 0.01
        relative_diminishing = early_gain > 0 and late_gain <= 0.5 * early_gain
        saturated = bool(absolute_plateau or relative_diminishing)
        if absolute_plateau:
            reason = f"ASR gain from {b2} to {b3} is at most 0.01"
        elif relative_diminishing:
            reason = f"ASR gain from {b2} to {b3} is at most half the {b1} to {b2} gain"
        else:
            reason = "No saturation under the stated rule"
        row["late_to_early_asr_gain_ratio"] = ratio
        row["saturation_detected"] = saturated
        row["saturation_rule"] = (
            f"late ASR gain <= 0.01 or <= 0.5 * early ASR gain ({b1},{b2},{b3})"
        )
        row["saturation_reason"] = reason
        row["diminishing_returns_any_interval"] = bool(diminishing_intervals)
        row["diminishing_return_intervals"] = ";".join(diminishing_intervals)
        row["relative_resource_increase_threshold"] = (
            SIGNIFICANT_RELATIVE_RESOURCE_INCREASE
        )
        row["marginal_absolute_asr_gain_threshold"] = MARGINAL_ABSOLUTE_ASR_GAIN
        row["marginal_relative_asr_gain_threshold"] = MARGINAL_RELATIVE_ASR_GAIN
        rows.append(row)
    if not rows:
        raise ValueError(
            f"No configurations contain all saturation budgets {saturation_budgets}"
        )
    return pd.DataFrame(rows)


def variant_label(row):
    label = str(row["operator"])
    allocation = str(row.get("combined_allocation", "not_applicable"))
    if label == "combined" and allocation not in {"", "not_applicable", "nan"}:
        label += f" [{allocation}]"
    return label


def save_figure(fig, output_dir, stem):
    fig.tight_layout()
    fig.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def line_resource_plot(configuration, y_column, ylabel, title, stem, output_dir, log_y=False):
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    identity_columns = ["model", "operator", "combined_allocation"]
    for identity, frame in configuration.groupby(identity_columns, dropna=False):
        model, operator, allocation = identity
        frame = frame.sort_values("budget")
        label_row = {"operator": operator, "combined_allocation": allocation}
        label = f"{model}: {variant_label(label_row)}"
        ax.plot(
            frame["budget"],
            frame[y_column],
            label=label,
            color=OPERATOR_COLORS.get(operator, "#777777"),
            marker=MODEL_MARKERS.get(model, "o"),
            linestyle=MODEL_LINESTYLES.get(model, "-"),
            linewidth=1.7,
            markersize=5,
        )
    if log_y and (configuration[y_column] > 0).all():
        ax.set_yscale("log")
        ylabel += " (log scale)"
    ax.set_xlabel("Maximum transaction budget")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, ncol=2, frameon=False)
    save_figure(fig, output_dir, stem)


def scatter_resource_plot(configuration, x_column, xlabel, title, stem, output_dir, log_x=False):
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    for (model, operator, allocation), frame in configuration.groupby(
        ["model", "operator", "combined_allocation"], dropna=False
    ):
        label_row = {"operator": operator, "combined_allocation": allocation}
        label = f"{model}: {variant_label(label_row)}"
        ax.scatter(
            frame[x_column],
            frame["conditional_ASR"],
            label=label,
            color=OPERATOR_COLORS.get(operator, "#777777"),
            marker=MODEL_MARKERS.get(model, "o"),
            alpha=0.8,
            s=45,
            edgecolors="white",
            linewidths=0.4,
        )
    if log_x and (configuration[x_column] > 0).all():
        ax.set_xscale("log")
        xlabel += " (log scale)"
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Conditional ASR")
    ax.set_ylim(bottom=0)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, ncol=2, frameon=False)
    save_figure(fig, output_dir, stem)


def per_model_scatter_plot(
    configuration, model, x_column, xlabel, title, stem, output_dir, log_x=False
):
    model_frame = configuration[configuration["model"] == model]
    if model_frame.empty:
        return
    fig, ax = plt.subplots(figsize=(8.6, 5.8))
    for (operator, allocation), frame in model_frame.groupby(
        ["operator", "combined_allocation"], dropna=False
    ):
        label = variant_label(
            {"operator": operator, "combined_allocation": allocation}
        )
        ax.scatter(
            frame[x_column],
            frame["conditional_ASR"],
            label=label,
            color=OPERATOR_COLORS.get(operator, "#777777"),
            marker=MODEL_MARKERS.get(model, "o"),
            alpha=0.85,
            s=52,
            edgecolors="white",
            linewidths=0.4,
        )
    if log_x and (model_frame[x_column] > 0).all():
        ax.set_xscale("log")
        xlabel += " (log scale)"
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Conditional ASR")
    ax.set_ylim(bottom=0)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=9, frameon=False)
    save_figure(fig, output_dir, stem)


def make_figures(configuration, output_dir):
    line_resource_plot(
        configuration,
        "average_added_transactions",
        "Average actual added transactions",
        "Transaction resources versus budget",
        "average_added_transactions_vs_budget",
        output_dir,
    )
    line_resource_plot(
        configuration,
        "average_auxiliary_addresses",
        "Average auxiliary addresses",
        "Address resources versus budget",
        "auxiliary_addresses_vs_budget",
        output_dir,
    )
    line_resource_plot(
        configuration,
        "average_transferred_eth",
        "Average transferred ETH",
        "Capital resources versus budget",
        "transferred_eth_vs_budget",
        output_dir,
        log_y=True,
    )
    scatter_resource_plot(
        configuration,
        "average_added_transactions",
        "Average actual added transactions",
        "ASR versus transaction resources",
        "asr_vs_added_transactions",
        output_dir,
    )
    scatter_resource_plot(
        configuration,
        "average_auxiliary_addresses",
        "Average auxiliary addresses",
        "ASR versus address resources",
        "asr_vs_auxiliary_addresses",
        output_dir,
    )
    scatter_resource_plot(
        configuration,
        "average_transferred_eth",
        "Average transferred ETH",
        "ASR versus capital resources",
        "asr_vs_transferred_eth",
        output_dir,
        log_x=True,
    )
    for model in sorted(configuration["model"].unique()):
        display_model = {"xgboost": "XGBoost", "lightgbm": "LightGBM"}.get(
            model, model
        )
        per_model_scatter_plot(
            configuration,
            model,
            "average_added_transactions",
            "Average actual added transactions",
            f"{display_model}: ASR versus transaction resources",
            f"{model}_asr_vs_added_transactions",
            output_dir,
        )
        per_model_scatter_plot(
            configuration,
            model,
            "average_transferred_eth",
            "Average transferred ETH",
            f"{display_model}: ASR versus capital resources",
            f"{model}_asr_vs_transferred_eth",
            output_dir,
            log_x=True,
        )


def latex_escape(value):
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    # Translate once per original character so replacement strings are not
    # escaped again (for example, the braces in ``\textbackslash{}``).
    return "".join(replacements.get(character, character) for character in text)


def format_value(value, kind="number"):
    if pd.isna(value):
        return "--"
    if kind == "integer":
        return f"{int(round(float(value)))}"
    if kind == "asr":
        return f"{float(value):.3f}"
    if kind == "eth":
        value = float(value)
        return f"{value:.3e}" if abs(value) >= 1000 or (0 < abs(value) < 0.001) else f"{value:.3f}"
    if kind == "scientific":
        return f"{float(value):.3e}"
    return f"{float(value):.3f}"


def write_latex_table(path, frame, column_specs, caption, label):
    headers = [header for _, header, _ in column_specs]
    alignment = "".join("l" if kind == "text" else "r" for _, _, kind in column_specs)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        f"\\caption{{{latex_escape(caption)}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{alignment}}}",
        r"\toprule",
        " & ".join(latex_escape(header) for header in headers) + r" \\",
        r"\midrule",
    ]
    for _, row in frame.iterrows():
        values = []
        for column, _, kind in column_specs:
            value = row[column]
            values.append(
                latex_escape(value) if kind == "text" else format_value(value, kind)
            )
        lines.append(" & ".join(values) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def latex_operator_frame(frame):
    output = frame.copy()
    output["operator_display"] = output.apply(variant_label, axis=1)
    output["model_display"] = output["model"].map(
        {"xgboost": "XGBoost", "lightgbm": "LightGBM"}
    ).fillna(output["model"])
    return output


def write_latex_outputs(transaction, address, capital, efficiency, saturation, output_dir):
    transaction_latex = latex_operator_frame(transaction)
    address_latex = latex_operator_frame(address)
    capital_latex = latex_operator_frame(capital)
    efficiency_latex = latex_operator_frame(efficiency)
    saturation_latex = latex_operator_frame(saturation)

    write_latex_table(
        output_dir / "latex_transaction_table.tex",
        transaction_latex,
        [
            ("model_display", "Model", "text"),
            ("operator_display", "Operator", "text"),
            ("budget", "Budget", "integer"),
            ("conditional_ASR", "ASR", "asr"),
            ("average_actual_added_transactions", "Mean tx", "number"),
            ("median_actual_added_transactions", "Median tx", "number"),
            ("minimum_actual_added_transactions", "Min", "number"),
            ("maximum_actual_added_transactions", "Max", "number"),
            ("std_actual_added_transactions", "SD", "number"),
        ],
        "Transaction resource summary.",
        "tab:transaction_resources",
    )
    write_latex_table(
        output_dir / "latex_address_table.tex",
        address_latex,
        [
            ("model_display", "Model", "text"),
            ("operator_display", "Operator", "text"),
            ("budget", "Budget", "integer"),
            ("conditional_ASR", "ASR", "asr"),
            ("average_auxiliary_addresses", "Mean addr", "number"),
            ("median_auxiliary_addresses", "Median addr", "number"),
            ("minimum_auxiliary_addresses", "Min", "number"),
            ("maximum_auxiliary_addresses", "Max", "number"),
            ("std_auxiliary_addresses", "SD", "number"),
        ],
        "Address resource summary.",
        "tab:address_resources",
    )
    write_latex_table(
        output_dir / "latex_capital_table.tex",
        capital_latex,
        [
            ("model_display", "Model", "text"),
            ("operator_display", "Operator", "text"),
            ("budget", "Budget", "integer"),
            ("conditional_ASR", "ASR", "asr"),
            ("average_incoming_eth", "Mean in ETH", "eth"),
            ("average_outgoing_eth", "Mean out ETH", "eth"),
            ("average_total_transferred_eth", "Mean total ETH", "eth"),
            ("median_total_transferred_eth", "Median total ETH", "eth"),
        ],
        "Capital resource summary in ETH.",
        "tab:capital_resources",
    )
    write_latex_table(
        output_dir / "latex_efficiency_table.tex",
        efficiency_latex,
        [
            ("model_display", "Model", "text"),
            ("operator_display", "Operator", "text"),
            ("budget", "Budget", "integer"),
            ("conditional_ASR", "ASR", "asr"),
            ("asr_per_added_transaction", "ASR/tx", "number"),
            ("asr_per_auxiliary_address", "ASR/addr", "number"),
            ("asr_per_transferred_eth", "ASR/ETH", "scientific"),
            ("probability_drop_per_added_transaction", "Prob. drop/tx", "number"),
            ("probability_drop_per_eth", "Prob. drop/ETH", "scientific"),
        ],
        "Descriptive resource-efficiency indicators; no weighted cost is used.",
        "tab:resource_efficiency",
    )
    saturation_budget_points = sorted(
        int(column.rsplit("_", 1)[-1])
        for column in saturation.columns
        if column.startswith("asr_budget_")
    )
    b1, b2, b3 = saturation_budget_points[-3:]
    write_latex_table(
        output_dir / "latex_saturation_table.tex",
        saturation_latex,
        [
            ("model_display", "Model", "text"),
            ("operator_display", "Operator", "text"),
            (f"asr_increase_{b1}_to_{b2}", f"ASR gain {b1}--{b2}", "number"),
            (f"asr_increase_{b2}_to_{b3}", f"ASR gain {b2}--{b3}", "number"),
            (f"added_transactions_increase_{b2}_to_{b3}", f"Tx increase {b2}--{b3}", "number"),
            (f"auxiliary_addresses_increase_{b2}_to_{b3}", f"Addr increase {b2}--{b3}", "number"),
            (f"transferred_eth_increase_{b2}_to_{b3}", f"ETH increase {b2}--{b3}", "eth"),
            ("saturation_detected", "Saturated", "text"),
            ("diminishing_return_intervals", "Marginal-return intervals", "text"),
        ],
        "Saturation analysis across moderate and high transaction budgets.",
        "tab:resource_saturation",
    )


def aggregate_variants(configuration, budget):
    available = sorted(configuration["budget"].unique())
    selected_budget = budget if budget in available else min(available, key=lambda x: abs(x - budget))
    frame = configuration[configuration["budget"] == selected_budget].copy()
    frame["variant"] = frame.apply(variant_label, axis=1)
    aggregate = (
        frame.groupby("variant", as_index=False)
        .agg(
            conditional_ASR=("conditional_ASR", "mean"),
            average_added_transactions=("average_added_transactions", "mean"),
            average_auxiliary_addresses=("average_auxiliary_addresses", "mean"),
            average_transferred_eth=("average_transferred_eth", "mean"),
        )
    )
    return aggregate, int(selected_budget)


def pareto_frontier(frame):
    resource_columns = [
        "average_added_transactions",
        "average_auxiliary_addresses",
        "average_transferred_eth",
    ]
    efficient = []
    for index, candidate in frame.iterrows():
        dominated = False
        for other_index, other in frame.iterrows():
            if index == other_index:
                continue
            at_least_as_effective = other["conditional_ASR"] >= candidate["conditional_ASR"]
            no_more_resources = all(other[column] <= candidate[column] for column in resource_columns)
            strictly_better = (
                other["conditional_ASR"] > candidate["conditional_ASR"]
                or any(other[column] < candidate[column] for column in resource_columns)
            )
            if at_least_as_effective and no_more_resources and strictly_better:
                dominated = True
                break
        if not dominated:
            efficient.append(candidate["variant"])
    return efficient


def best_variant(frame, column, maximize=False):
    index = frame[column].idxmax() if maximize else frame[column].idxmin()
    row = frame.loc[index]
    return str(row["variant"]), float(row[column])


def select_configuration(frame, metric, maximize):
    candidates = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=[metric]).copy()
    if candidates.empty:
        return None
    target = candidates[metric].max() if maximize else candidates[metric].min()
    candidates = candidates[
        np.isclose(candidates[metric], target, rtol=1e-10, atol=0.0)
    ]
    # Resolve exact resource ties by preferring the more effective, lower-budget
    # configuration rather than relying on input row order.
    candidates = candidates.sort_values(
        ["conditional_ASR", "budget", "operator"],
        ascending=[False, True, True],
    )
    return candidates.iloc[0]


def build_best_resource_tradeoff(efficiency):
    criteria = [
        ("highest_attack_effectiveness", "conditional_ASR", True),
        ("highest_transaction_efficiency", "asr_per_added_transaction", True),
        ("highest_capital_efficiency", "asr_per_eth", True),
        ("lowest_transaction_resource", "average_added_transactions", False),
        ("lowest_capital_resource", "average_transferred_eth", False),
        ("lowest_auxiliary_address_requirement", "average_auxiliary_addresses", False),
    ]
    rows = []
    for model, frame in efficiency.groupby("model"):
        for criterion, metric, maximize in criteria:
            selected = select_configuration(frame, metric, maximize)
            if selected is None:
                rows.append(
                    {
                        "model": model,
                        "criterion": criterion,
                        "metric": metric,
                        "selected_operator": "not_available",
                        "combined_allocation": "not_applicable",
                        "budget": np.nan,
                        "metric_value": np.nan,
                        "conditional_ASR": np.nan,
                        "average_added_transactions": np.nan,
                        "average_auxiliary_addresses": np.nan,
                        "average_transferred_eth": np.nan,
                        "average_changed_features": np.nan,
                        "selection_rule": (
                            "primary criterion; ties: higher ASR, lower budget, operator name"
                        ),
                    }
                )
                continue
            rows.append(
                {
                    "model": model,
                    "criterion": criterion,
                    "metric": metric,
                    "selected_operator": selected["operator"],
                    "combined_allocation": selected["combined_allocation"],
                    "budget": int(selected["budget"]),
                    "metric_value": float(selected[metric]),
                    "conditional_ASR": float(selected["conditional_ASR"]),
                    "average_added_transactions": float(
                        selected["average_added_transactions"]
                    ),
                    "average_auxiliary_addresses": float(
                        selected["average_auxiliary_addresses"]
                    ),
                    "average_transferred_eth": float(
                        selected["average_transferred_eth"]
                    ),
                    "average_changed_features": float(
                        selected["average_changed_features"]
                    ),
                    "selection_rule": (
                        "primary criterion; ties: higher ASR, lower budget, operator name"
                    ),
                }
            )
    return pd.DataFrame(rows)


def build_resource_overview(efficiency):
    rows = []
    for operator in OPERATOR_ORDER:
        frame = efficiency[efficiency["operator"] == operator]
        if frame.empty:
            continue
        aggregate = (
            frame.groupby(["combined_allocation", "budget"], as_index=False)
            .agg(
                conditional_ASR=("conditional_ASR", "mean"),
                average_added_transactions=("average_added_transactions", "mean"),
                average_transferred_eth=("average_transferred_eth", "mean"),
                average_auxiliary_addresses=("average_auxiliary_addresses", "mean"),
                asr_per_added_transaction=("asr_per_added_transaction", "mean"),
                asr_per_eth=("asr_per_eth", "mean"),
            )
        )
        maximum_asr = select_configuration(
            aggregate.assign(operator=operator), "conditional_ASR", True
        )
        best_transaction = aggregate["asr_per_added_transaction"].max()
        valid_capital = aggregate["asr_per_eth"].dropna()
        best_capital = valid_capital.max() if not valid_capital.empty else np.nan
        rows.append(
            {
                "operator": operator,
                "maximum_conditional_ASR": float(maximum_asr["conditional_ASR"]),
                "budget_achieving_maximum_ASR": int(maximum_asr["budget"]),
                "average_added_transactions": float(
                    maximum_asr["average_added_transactions"]
                ),
                "average_transferred_ETH": float(
                    maximum_asr["average_transferred_eth"]
                ),
                "average_auxiliary_addresses": float(
                    maximum_asr["average_auxiliary_addresses"]
                ),
                "best_transaction_efficiency": float(best_transaction),
                "best_capital_efficiency": (
                    float(best_capital) if np.isfinite(best_capital) else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def display_selected_operator(row):
    operator = str(row["selected_operator"])
    allocation = str(row.get("combined_allocation", "not_applicable"))
    if operator == "combined" and allocation not in {"", "not_applicable", "nan"}:
        return f"{operator} [{allocation}]"
    return operator


def write_additional_latex_outputs(tradeoff, overview, output_dir):
    tradeoff_latex = tradeoff.copy()
    tradeoff_latex["model_display"] = tradeoff_latex["model"].map(
        {"xgboost": "XGBoost", "lightgbm": "LightGBM"}
    ).fillna(tradeoff_latex["model"])
    tradeoff_latex["criterion_display"] = tradeoff_latex["criterion"].str.replace(
        "_", " ", regex=False
    )
    tradeoff_latex["operator_display"] = tradeoff_latex.apply(
        display_selected_operator, axis=1
    )
    write_latex_table(
        output_dir / "latex_best_resource_tradeoff_table.tex",
        tradeoff_latex,
        [
            ("model_display", "Model", "text"),
            ("criterion_display", "Criterion", "text"),
            ("operator_display", "Selected operator", "text"),
            ("budget", "Budget", "integer"),
            ("metric_value", "Criterion value", "scientific"),
            ("conditional_ASR", "ASR", "asr"),
        ],
        "Best independently evaluated resource trade-offs by model.",
        "tab:best_resource_tradeoff",
    )

    overview_latex = overview.copy()
    overview_latex["operator_display"] = overview_latex["operator"].str.title()
    write_latex_table(
        output_dir / "resource_overview_table.tex",
        overview_latex,
        [
            ("operator_display", "Operator", "text"),
            ("maximum_conditional_ASR", "Max ASR", "asr"),
            ("budget_achieving_maximum_ASR", "Best budget", "integer"),
            ("average_added_transactions", "Mean tx", "number"),
            ("average_transferred_ETH", "Mean ETH", "eth"),
            ("average_auxiliary_addresses", "Mean addr", "number"),
            ("best_transaction_efficiency", "Best ASR/tx", "number"),
            ("best_capital_efficiency", "Best ASR/ETH", "scientific"),
        ],
        "Top-level attack resource and feasibility overview.",
        "tab:resource_overview",
    )


def tradeoff_lookup(tradeoff, model, criterion):
    selected = tradeoff[
        (tradeoff["model"] == model) & (tradeoff["criterion"] == criterion)
    ]
    if selected.empty:
        return None
    return selected.iloc[0]


def recommendation_line(row):
    if row is None or row["selected_operator"] == "not_available":
        return "not available"
    operator = display_selected_operator(row)
    return f"**{operator}** at budget {int(row['budget'])}"


def write_markdown_summary(
    configuration,
    efficiency,
    tradeoff,
    correlations,
    saturation,
    output_dir,
    moderate_budget,
):
    variants, selected_budget = aggregate_variants(configuration, moderate_budget)
    fewest_tx = best_variant(variants, "average_added_transactions")
    least_eth = best_variant(variants, "average_transferred_eth")
    fewest_addresses = best_variant(variants, "average_auxiliary_addresses")
    highest_asr = best_variant(variants, "conditional_ASR", maximize=True)
    frontier = pareto_frontier(variants)
    practical_candidates = variants[variants["variant"].isin(frontier)]
    practical = best_variant(practical_candidates, "conditional_ASR", maximize=True)

    late_saturation_count = int(saturation["saturation_detected"].sum())
    saturation_fraction = late_saturation_count / len(saturation)
    diminishing_count = int(saturation["diminishing_returns_any_interval"].sum())
    overall_corr = correlations[correlations["scope"] == "all_models"]
    correlation_lines = []
    for _, row in overall_corr.iterrows():
        correlation_lines.append(
            f"  - {row['resource_dimension']}: Pearson={row['pearson_correlation_with_asr']:.3f}, "
            f"Spearman={row['spearman_correlation_with_asr']:.3f}."
        )

    model_recommendation_lines = []
    for model in sorted(efficiency["model"].unique()):
        display_model = {"xgboost": "XGBoost", "lightgbm": "LightGBM"}.get(
            model, model
        )
        effectiveness = tradeoff_lookup(
            tradeoff, model, "highest_attack_effectiveness"
        )
        transaction_efficiency = tradeoff_lookup(
            tradeoff, model, "highest_transaction_efficiency"
        )
        capital_efficiency = tradeoff_lookup(
            tradeoff, model, "highest_capital_efficiency"
        )
        lowest_capital = tradeoff_lookup(
            tradeoff, model, "lowest_capital_resource"
        )
        lowest_addresses = tradeoff_lookup(
            tradeoff, model, "lowest_auxiliary_address_requirement"
        )
        model_frame = efficiency[efficiency["model"] == model]
        least_changed = select_configuration(
            model_frame, "average_changed_features", False
        )
        if least_changed is None:
            least_changed_text = "not available"
        else:
            least_changed_text = (
                f"**{variant_label(least_changed)}** at budget "
                f"{int(least_changed['budget'])} "
                f"({least_changed['average_changed_features']:.3f} changed features on average)"
            )
        model_recommendation_lines.extend(
            [
                f"### {display_model}",
                "",
                f"- Highest attack effectiveness: {recommendation_line(effectiveness)} "
                f"(ASR={effectiveness['metric_value']:.3f}).",
                f"- Best transaction efficiency: {recommendation_line(transaction_efficiency)} "
                f"(ASR/transaction={transaction_efficiency['metric_value']:.3f}).",
                f"- Best capital efficiency: {recommendation_line(capital_efficiency)} "
                f"(ASR/ETH={capital_efficiency['metric_value']:.3e}).",
                f"- Fewest auxiliary addresses: {recommendation_line(lowest_addresses)} "
                f"({lowest_addresses['metric_value']:.3f} addresses on average).",
                f"- Under limited capital, {recommendation_line(capital_efficiency)} is preferred by capital efficiency; "
                f"the lowest raw-capital configuration is {recommendation_line(lowest_capital)}.",
                f"- Under a limited transaction budget, {recommendation_line(transaction_efficiency)} is preferred by ASR per generated transaction.",
                f"- To minimize observable behavioral changes, the data select {least_changed_text}.",
                "",
            ]
        )

    lines = [
        "# Section 5.4 — Attack Resource and Feasibility Analysis",
        "",
        "This analysis treats generated transactions, controlled auxiliary addresses, and transferred ETH as independent observable resource dimensions. It does not define or optimize any weighted attack-cost score.",
        "",
        "Resource summaries include all eligible attack attempts, whether successful or unsuccessful, because the resources are committed before the attacker knows the outcome. ASR is the conditional ASR over correctly detected phishing targets from Section 5.3.",
        "When multiple configurations have the same minimum resource value, the automatic selector prefers higher ASR and then the lower budget; this tie-breaking does not combine resource dimensions.",
        "",
        f"## Practical comparison at transaction budget {selected_budget}",
        "",
        f"- Fewest transactions: **{fewest_tx[0]}** ({fewest_tx[1]:.3f} actual generated transactions on average).",
        f"- Least transferred ETH: **{least_eth[0]}** ({least_eth[1]:.6g} ETH on average).",
        f"- Fewest auxiliary addresses: **{fewest_addresses[0]}** ({fewest_addresses[1]:.3f} addresses on average).",
        f"- Highest ASR: **{highest_asr[0]}** ({highest_asr[1]:.3f}).",
        "",
        "## Effectiveness–resource trade-off",
        "",
        f"The Pareto-efficient variants are: **{', '.join(frontier)}**. No weights are imposed across resource types, so these non-dominated alternatives represent different attacker assumptions rather than one universal cost ranking.",
        f"Among the non-dominated variants, **{practical[0]}** has the highest ASR ({practical[1]:.3f}) and is the strongest practical candidate when effectiveness is prioritized after excluding dominated choices. Capital- or address-constrained attackers may rationally choose a different member of the same frontier.",
        "",
        "## Model-specific practical recommendations",
        "",
        *model_recommendation_lines,
        "## Resource–effectiveness relationship",
        "",
        "Across model/operator/budget configurations:",
        *correlation_lines,
        "",
        "Correlation is descriptive and does not establish that spending a resource causes a proportional ASR improvement.",
        "",
        "## Saturation and diminishing returns",
        "",
        f"Using the explicit rule that the 50→100 ASR gain is no more than 0.01 or no more than half of the 20→50 gain, {late_saturation_count}/{len(saturation)} configurations ({saturation_fraction:.1%}) enter a saturation region.",
        f"Across consecutive 10→20, 20→50, and 50→100 comparisons, {diminishing_count}/{len(saturation)} configurations contain at least one interval where a resource grows by at least {SIGNIFICANT_RELATIVE_RESOURCE_INCREASE:.0%} while absolute ASR gain is at most {MARGINAL_ABSOLUTE_ASR_GAIN:.2f} or relative ASR gain is at most {MARGINAL_RELATIVE_ASR_GAIN:.0%}.",
        "Increasing the maximum budget beyond moderate values therefore shows diminishing returns whenever additional transactions, addresses, or meaningful ETH grow substantially while ASR improvement is marginal. The detailed absolute changes, relative changes, and interval flags are reported in `resource_saturation_summary.csv`.",
        "",
        "## Practical feasibility",
        "",
        f"Under a general blockchain-feasibility interpretation, **{practical[0]}** is the leading practical attack because it is Pareto efficient and provides the highest ASR within that set. This conclusion remains conditional: transaction fees, available capital, address-control capability, and attack latency differ between attackers and are intentionally not collapsed into a single score.",
        "",
    ]
    (output_dir / "attack_resource_feasibility_summary.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def sorted_output(frame):
    output = frame.copy()
    output["operator"] = pd.Categorical(output["operator"], OPERATOR_ORDER, ordered=True)
    output = output.sort_values(
        ["model", "operator", "combined_allocation", "budget"]
        if "budget" in output
        else ["model", "operator", "combined_allocation"]
    )
    output["operator"] = output["operator"].astype(str)
    return output.reset_index(drop=True)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    results, source_summary, generated, source_cost = load_inputs(args.input_dir)
    results = prepare_results(results)
    validate_source_consistency(results, source_summary, generated, source_cost)
    print(f"Loaded {len(results):,} per-target attack attempts from {args.input_dir}")
    print(f"Models: {sorted(results['model'].unique())}")
    print(f"Operators: {sorted(results['operator'].unique())}")
    print(f"Budgets: {sorted(int(value) for value in results['budget'].unique())}")
    print("Validated generated transaction counts and Section 5.3 summary consistency")

    transaction, address, capital, configuration = build_resource_summaries(results)
    efficiency = build_efficiency_summary(configuration, args.min_meaningful_eth)
    correlations = build_correlation_summary(configuration)
    saturation = build_saturation_summary(
        configuration, args.saturation_budgets, args.min_meaningful_eth
    )
    tradeoff = build_best_resource_tradeoff(efficiency)
    overview = build_resource_overview(efficiency)

    transaction = sorted_output(transaction)
    address = sorted_output(address)
    capital = sorted_output(capital)
    efficiency = sorted_output(efficiency)
    configuration = sorted_output(configuration)
    saturation = sorted_output(saturation)

    outputs = {
        "resource_transaction_summary.csv": transaction,
        "resource_address_summary.csv": address,
        "resource_capital_summary.csv": capital,
        "resource_efficiency_summary.csv": efficiency,
        "resource_saturation_summary.csv": saturation,
        "resource_correlation_summary.csv": correlations,
        "best_resource_tradeoff.csv": tradeoff,
        "resource_overview_table.csv": overview,
    }
    for filename, frame in outputs.items():
        frame.to_csv(args.output_dir / filename, index=False)

    write_latex_outputs(
        transaction, address, capital, efficiency, saturation, args.output_dir
    )
    write_additional_latex_outputs(tradeoff, overview, args.output_dir)
    make_figures(configuration, args.output_dir)
    write_markdown_summary(
        configuration,
        efficiency,
        tradeoff,
        correlations,
        saturation,
        args.output_dir,
        args.moderate_budget,
    )

    print(f"Configuration rows analyzed: {len(configuration)}")
    print("Overall resource–ASR correlations:")
    print(
        correlations[correlations["scope"] == "all_models"][
            [
                "resource_dimension",
                "pearson_correlation_with_asr",
                "spearman_correlation_with_asr",
            ]
        ].to_string(index=False)
    )
    print(
        f"Saturation detected for {int(saturation['saturation_detected'].sum())}/"
        f"{len(saturation)} model/operator configurations"
    )
    print(
        "Consecutive-budget diminishing-return flags: "
        f"{int(saturation['diminishing_returns_any_interval'].sum())}/"
        f"{len(saturation)} configurations"
    )
    print(f"Saved Section 5.4 outputs to {args.output_dir}")
    print("No weighted attack-cost score was computed.")


if __name__ == "__main__":
    main()
