#!/usr/bin/env python3
# KamiPan Lab 2026
"""Section 5.3: map important features to feasible behavior-level operators."""

import argparse
import re
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for import_path in (SCRIPT_DIR, REPO_ROOT):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from analyze_feature_importance import (  # noqa: E402
    build_feature_groups,
    resolve_split_addresses,
)
from extract_features import (  # noqa: E402
    FEATURE_COLUMNS_132,
    RATIO_FEATURE_COLUMNS_24,
    SCOPE_NAMES,
)
from train_clean_baselines import load_dataset  # noqa: E402


OPERATORS = {
    "O1": "Incoming manipulation",
    "O2": "Outgoing manipulation",
    "O3": "Interaction diversification",
    "O4": "Value adjustment",
}
CONTROLLABILITY_ORDER = [
    "immutable",
    "partially_controllable",
    "one_way_controllable",
    "controllable",
]
OUTPUT_COLUMNS = [
    "model",
    "split",
    "rank",
    "feature",
    "scope_group",
    "semantic_category",
    "normalized_importance",
    "benign_median",
    "phishing_median",
    "desired_direction",
    "controllability",
    "controllability_weight",
    "direction_feasibility",
    "feasible_operator",
    "attackability_score",
]
SHAP_REQUIRED_COLUMNS = {
    "model",
    "split",
    "rank",
    "feature",
    "scope_group",
    "semantic_category",
    "normalized_importance",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_csv", type=Path, required=True)
    parser.add_argument("--shap_csv", type=Path, required=True)
    parser.add_argument(
        "--split_dir",
        type=Path,
        help=(
            "Directory containing Section 5.1 split artifacts. If omitted, "
            "a deterministic stratified 75/25 split is reconstructed."
        ),
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument(
        "--model", choices=("xgboost", "lightgbm", "both"), default="both"
    )
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument("--top_k", type=int, default=30)
    parser.add_argument("--lambda_partial", type=float, default=0.5)
    parser.add_argument("--lambda_one_way", type=float, default=0.25)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top_k must be at least 1")
    for option in ("lambda_partial", "lambda_one_way"):
        value = getattr(args, option)
        if not 0.0 <= value <= 1.0:
            parser.error(f"--{option} must be in [0, 1]")
    return args


def strip_scope_suffix(feature):
    for scope in SCOPE_NAMES:
        suffix = f"_{scope}"
        if feature.endswith(suffix):
            return feature[: -len(suffix)]
    return feature


def infer_desired_direction(benign_median, phishing_median):
    """Infer the direction that moves a phishing feature toward benign behavior."""
    scale = max(abs(float(benign_median)), abs(float(phishing_median)), 1.0)
    close_tolerance = max(1e-12, 1e-6 * scale)
    difference = float(phishing_median) - float(benign_median)
    if abs(difference) <= close_tolerance:
        return "unclear"
    return "increase" if difference < 0 else "decrease"


def controllability_rule(feature, semantic_category):
    """Return controllability, feasible directions, and temporal constraint flag."""
    base = strip_scope_suffix(feature)

    # Cross-type and within-scope ratios can be shifted only through new history.
    if feature in RATIO_FEATURE_COLUMNS_24 or base.startswith("proportion_of_"):
        return "partially_controllable", {"increase", "decrease"}, False

    # Historical intervals cannot be overwritten. Only future intervals can move them.
    if base.startswith("average_time_between_"):
        return "partially_controllable", {"increase", "decrease"}, True
    if base == "time_since_first_until_last_transaction":
        return "one_way_controllable", {"increase"}, True
    if base == "longest_interval_between_two_transactions":
        return "one_way_controllable", {"increase"}, True
    if base == "shortest_interval_between_two_transactions":
        return "one_way_controllable", {"decrease"}, True

    # Activity rates can move in either direction, but historical counts and time
    # spans remain in their denominators.
    if "_per_day" in base or "_per_hour" in base:
        return "partially_controllable", {"increase", "decrease"}, False

    # Counts can be increased by generated behavior, but past events cannot be removed.
    if base.startswith("total_number_of_"):
        return "controllable", {"increase"}, False
    if base == "number_of_reverted_transactions":
        return "partially_controllable", {"increase"}, False

    # Auxiliary addresses directly diversify future counterparties. Existing unique
    # counterparties still cannot be deleted from history.
    if base.startswith("number_of_unique_"):
        return "controllable", {"increase"}, False

    # Amount extrema and totals have fixed one-way effects under additive transactions.
    if base.startswith("minimum_amount_"):
        return "one_way_controllable", {"decrease"}, False
    if base.startswith("maximum_amount_"):
        return "one_way_controllable", {"increase"}, False
    if base.startswith("total_amount_"):
        return "one_way_controllable", {"increase"}, False
    if base == "total_amount_transferred_by_outgoing_and_incoming_transactions":
        return "one_way_controllable", {"increase"}, False
    if base.startswith("average_amount_"):
        return "partially_controllable", {"increase", "decrease"}, False

    # The explicit cases above should cover the exact 132-feature extractor schema.
    # An unknown historical feature is conservatively treated as immutable.
    return "immutable", set(), semantic_category == "Temporal activity"


def operator_rule(feature, semantic_category, temporal_constraint):
    """Map one feature to the existing O1--O4 operators only."""
    base = strip_scope_suffix(feature)
    operators = []

    if semantic_category == "Address interaction":
        operators = ["O3"]
    elif semantic_category in {"Financial amount", "Amount-type ratio"}:
        # O4 controls values. Received/sent values also require the corresponding
        # incoming/outgoing behavior channel.
        if "received" in base or "incoming_amount" in base:
            operators.append("O1")
        if "sent" in base or "outgoing_amount" in base:
            operators.append("O2")
        if "outgoing_and_incoming" in base:
            operators.extend(["O1", "O2"])
        operators.append("O4")
    elif semantic_category == "Temporal activity":
        if "incoming" in base:
            operators = ["O1"]
        elif "outgoing" in base:
            operators = ["O2"]
        else:
            operators = ["O1", "O2"]
    else:
        # Transaction counts and transaction-type ratios follow their direction.
        has_incoming = "incoming" in base
        has_outgoing = "outgoing" in base
        if has_incoming:
            operators.append("O1")
        if has_outgoing:
            operators.append("O2")
        if not operators:
            # Total/reverted/type-composition features are most realistically
            # influenced through future outgoing and/or incoming activity.
            operators = ["O2"] if "reverted" in base else ["O1", "O2"]

    operators = list(dict.fromkeys(operators))
    if not operators:
        return [], "not_feasible"
    label = ";".join(operators)
    if temporal_constraint:
        label += " [constrained_temporal]"
    return operators, label


def direction_feasibility(desired_direction, controllability, allowed_directions):
    if desired_direction == "unclear" or controllability == "immutable":
        return 0.0
    if desired_direction not in allowed_directions:
        return 0.0
    if controllability == "partially_controllable":
        return 0.5
    return 1.0


def load_and_validate_shap(path, requested_models, split, groups, top_k):
    dataframe = pd.read_csv(path)
    missing = sorted(SHAP_REQUIRED_COLUMNS - set(dataframe.columns))
    if missing:
        raise ValueError(f"SHAP CSV is missing required columns: {missing}")
    if dataframe.duplicated(["model", "split", "feature"]).any():
        raise ValueError("SHAP CSV contains duplicate model/split/feature rows")

    unknown_features = sorted(set(dataframe["feature"]) - set(FEATURE_COLUMNS_132))
    if unknown_features:
        raise ValueError(f"SHAP CSV contains unknown features: {unknown_features[:10]}")
    numeric_columns = ["rank", "normalized_importance"]
    dataframe[numeric_columns] = dataframe[numeric_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    if not np.isfinite(dataframe[numeric_columns].to_numpy(dtype=float)).all():
        raise ValueError("SHAP ranks/importances contain NaN or infinity")
    if (dataframe["normalized_importance"] < 0).any():
        raise ValueError("SHAP normalized importance cannot be negative")

    selected_parts = []
    for model in requested_models:
        selected = dataframe[
            (dataframe["model"] == model) & (dataframe["split"] == split)
        ].copy()
        if len(selected) != 132 or set(selected["feature"]) != set(FEATURE_COLUMNS_132):
            raise ValueError(
                f"Expected 132 SHAP rows for {model}/{split}, found {len(selected)}"
            )
        for feature, metadata in groups.items():
            row = selected[selected["feature"] == feature].iloc[0]
            if row["scope_group"] != metadata["scope_group"]:
                raise ValueError(f"Scope metadata mismatch for {feature}")
            if row["semantic_category"] != metadata["semantic_category"]:
                raise ValueError(f"Semantic metadata mismatch for {feature}")
        selected_parts.append(selected.nsmallest(min(top_k, 132), "rank"))

    result = pd.concat(selected_parts, ignore_index=True)
    return result.reset_index(drop=True)


def class_statistics(features, labels):
    benign = features.loc[labels == 0]
    phishing = features.loc[labels == 1]
    if benign.empty or phishing.empty:
        raise ValueError("Selected split must contain both benign and phishing samples")
    statistics = pd.DataFrame(
        {
            "benign_median": benign.median(axis=0),
            "phishing_median": phishing.median(axis=0),
            "benign_mean": benign.mean(axis=0),
            "phishing_mean": phishing.mean(axis=0),
        }
    )
    if not np.isfinite(statistics.to_numpy(dtype=float)).all():
        raise ValueError("Class-wise feature statistics contain NaN or infinity")
    return statistics


def build_target_rows(
    important_features,
    statistics,
    lambda_partial,
    lambda_one_way,
):
    weights = {
        "immutable": 0.0,
        "partially_controllable": float(lambda_partial),
        "one_way_controllable": float(lambda_one_way),
        "controllable": 1.0,
    }
    rows = []
    for _, shap_row in important_features.iterrows():
        feature = shap_row["feature"]
        stats = statistics.loc[feature]
        desired = infer_desired_direction(
            stats["benign_median"], stats["phishing_median"]
        )
        controllability, allowed_directions, temporal_constraint = (
            controllability_rule(feature, shap_row["semantic_category"])
        )
        operators, operator_label = operator_rule(
            feature, shap_row["semantic_category"], temporal_constraint
        )
        if not operators:
            controllability = "immutable"
            allowed_directions = set()
        feasibility = direction_feasibility(
            desired, controllability, allowed_directions
        )
        weight = weights[controllability]
        score = float(shap_row["normalized_importance"]) * weight * feasibility
        rows.append(
            {
                "model": shap_row["model"],
                "split": shap_row["split"],
                "rank": int(shap_row["rank"]),
                "feature": feature,
                "scope_group": shap_row["scope_group"],
                "semantic_category": shap_row["semantic_category"],
                "normalized_importance": float(shap_row["normalized_importance"]),
                "benign_median": float(stats["benign_median"]),
                "phishing_median": float(stats["phishing_median"]),
                "desired_direction": desired,
                "controllability": controllability,
                "controllability_weight": weight,
                "direction_feasibility": feasibility,
                "feasible_operator": operator_label,
                "attackability_score": score,
            }
        )
    result = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    numeric = result[
        [
            "normalized_importance",
            "benign_median",
            "phishing_median",
            "controllability_weight",
            "direction_feasibility",
            "attackability_score",
        ]
    ].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Feasible-target output contains NaN or infinity")
    return result


def extract_operator_codes(value):
    return re.findall(r"O[1-4]", str(value))


def build_operator_summary(targets):
    """Allocate multi-operator feature importance equally to avoid double counting."""
    rows = []
    for _, target in targets.iterrows():
        operators = extract_operator_codes(target["feasible_operator"])
        if not operators:
            operators = ["not_feasible"]
        allocation = 1.0 / len(operators)
        for operator in operators:
            rows.append(
                {
                    "model": target["model"],
                    "split": target["split"],
                    "feasible_operator": operator,
                    "normalized_importance": target["normalized_importance"]
                    * allocation,
                    "attackability_score": target["attackability_score"]
                    * allocation,
                }
            )
    expanded = pd.DataFrame(rows)
    summary = (
        expanded.groupby(["model", "split", "feasible_operator"], sort=False)
        .agg(
            number_of_features=("feasible_operator", "size"),
            total_normalized_importance=("normalized_importance", "sum"),
            total_attackability_score=("attackability_score", "sum"),
        )
        .reset_index()
    )
    return summary.sort_values(
        ["model", "total_attackability_score"], ascending=[True, False]
    )


def latex_escape(value):
    replacements = {
        "\\": r"\textbackslash{}",
        "_": r"\_",
        "&": r"\&",
        "%": r"\%",
        "#": r"\#",
        "$": r"\$",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(replacements.get(character, character) for character in str(value))


def write_latex_table(path, top_targets):
    lines = [
        r"\begin{tabular}{rlllllrr}",
        r"\toprule",
        r"Rank & Feature & Model & Direction & Controllability & Operator & SHAP imp. & Attackability \\",
        r"\midrule",
    ]
    for model in top_targets["model"].drop_duplicates():
        selected = top_targets[top_targets["model"] == model].head(10)
        for display_rank, (_, row) in enumerate(selected.iterrows(), start=1):
            lines.append(
                " & ".join(
                    [
                        str(display_rank),
                        latex_escape(row["feature"]),
                        latex_escape(model),
                        latex_escape(row["desired_direction"]),
                        latex_escape(row["controllability"]),
                        latex_escape(row["feasible_operator"]),
                        f"{row['normalized_importance']:.4f}",
                        f"{row['attackability_score']:.4f}",
                    ]
                )
                + r" \\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def operator_priority(operator_summary):
    priority = (
        operator_summary[operator_summary["feasible_operator"].isin(OPERATORS)]
        .groupby("feasible_operator")["total_attackability_score"]
        .sum()
        .sort_values(ascending=False)
    )
    return priority


def write_paper_summary(path, targets, top_targets, operator_summary, split_name):
    lines = [
        "# Section 5.3 Feature–Operator Mapping and Feasible Targets",
        "",
        f"Class statistics and SHAP rankings use the **{split_name}** split.",
        "The analysis maps features only to O1–O4 and does not generate transactions.",
        "",
        "## Operator definitions",
        "",
    ]
    lines.extend(f"- {code}: {name}" for code, name in OPERATORS.items())
    lines.append("")

    for model in targets["model"].drop_duplicates():
        selected = targets[targets["model"] == model].sort_values("rank")
        attackable = top_targets[top_targets["model"] == model].head(10)
        constrained = selected[
            (selected["controllability"] != "controllable")
            | (selected["direction_feasibility"] < 1.0)
        ].head(10)
        lines.extend([f"## {model}: top SHAP features", ""])
        for _, row in selected.head(10).iterrows():
            lines.append(
                f"- Rank {int(row['rank'])}: `{row['feature']}` "
                f"(importance={row['normalized_importance']:.4f})."
            )
        lines.extend(["", f"## {model}: feasible attack targets", ""])
        if attackable.empty:
            lines.append("- No positive-scoring feasible targets were found.")
        else:
            for _, row in attackable.iterrows():
                lines.append(
                    f"- `{row['feature']}` → {row['feasible_operator']}; "
                    f"direction={row['desired_direction']}, "
                    f"attackability={row['attackability_score']:.4f}."
                )
        lines.extend(
            ["", f"## {model}: features constrained by immutable history", ""]
        )
        if constrained.empty:
            lines.append("- None among the selected top features.")
        else:
            for _, row in constrained.iterrows():
                reason = row["controllability"]
                if row["direction_feasibility"] == 0:
                    reason += "; desired direction is infeasible or unclear"
                lines.append(f"- `{row['feature']}`: {reason}.")
        lines.append("")

    priority = operator_priority(operator_summary)
    lines.extend(["## Recommended operator priority for Section 5.4", ""])
    if priority.empty:
        lines.append("No operator has positive aggregate attackability.")
    else:
        for position, (operator, score) in enumerate(priority.items(), start=1):
            lines.append(
                f"{position}. **{operator} {OPERATORS[operator]}** "
                f"(aggregate attackability={score:.4f})"
            )
    lines.extend(
        [
            "",
            "For features mapped to multiple operators, aggregate importance and "
            "attackability are divided equally across those operators to avoid double counting.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def print_summary(targets, top_targets, operator_summary):
    for model in targets["model"].drop_duplicates():
        selected = targets[targets["model"] == model]
        print(f"\n{model} top-{len(selected)} feature/operator counts:")
        for operator in OPERATORS:
            count = int(
                selected["feasible_operator"].map(
                    lambda value: operator in extract_operator_codes(value)
                ).sum()
            )
            print(f"  {operator} {OPERATORS[operator]}: {count}")
        not_feasible = int(
            selected["feasible_operator"].eq("not_feasible").sum()
        )
        print(f"  not_feasible: {not_feasible}")

        counts = Counter(selected["controllability"])
        print("  controllability:")
        for category in CONTROLLABILITY_ORDER:
            print(f"    {category}: {counts.get(category, 0)}")

    print("\nTop 10 attackable features:")
    for _, row in top_targets.head(10).iterrows():
        print(
            f"  {row['model']} | {row['feature']} | {row['feasible_operator']} | "
            f"{row['desired_direction']} | score={row['attackability_score']:.6f}"
        )

    priority = operator_priority(operator_summary)
    print("\nRecommended operator order for Section 5.4:")
    for position, (operator, score) in enumerate(priority.items(), start=1):
        print(f"  {position}. {operator} {OPERATORS[operator]} ({score:.6f})")


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    requested_models = (
        ["xgboost", "lightgbm"] if args.model == "both" else [args.model]
    )

    groups, scope_counts, semantic_counts = build_feature_groups()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=pd.errors.DtypeWarning)
        addresses, labels, features, feature_names, invalid_count, infinite_count = (
            load_dataset(args.input_csv)
        )
    if list(feature_names) != list(FEATURE_COLUMNS_132):
        raise ValueError("Dataset feature order differs from FEATURE_COLUMNS_132")
    print(f"Dataset shape: ({len(features)}, {len(feature_names) + 2})")
    print(f"Feature count: {len(feature_names)}")
    print(f"NaN/non-numeric replaced with 0: {invalid_count}")
    print(f"Inf replaced with 0: {infinite_count}")
    print(f"Scope counts: {scope_counts}")
    print(f"Semantic counts: {semantic_counts}")

    # Reuse the exact Section 5.1 address split when test_predictions.csv or
    # explicit train/test address files are available.
    fallback_model_dir = Path("__no_saved_split_artifacts__")
    train_addresses, test_addresses, split_source = resolve_split_addresses(
        addresses,
        labels,
        args.split_dir,
        args.split_dir if args.split_dir is not None else fallback_model_dir,
        seed=42,
    )
    selected_addresses = train_addresses if args.split == "train" else test_addresses
    mask = addresses.isin(selected_addresses)
    selected_features = features.loc[mask]
    selected_labels = labels.loc[mask]
    print(f"Split source: {split_source}")
    print(
        f"Selected {args.split} size: {int(mask.sum())}; class distribution: "
        f"{dict(Counter(selected_labels.astype(int)))}"
    )

    statistics = class_statistics(selected_features, selected_labels)
    # Means are intentionally computed and validated for the Section 5.3 class-wise
    # analysis, while the requested target table records the medians used for direction.
    print(
        "Computed benign/phishing medians and means for "
        f"{len(statistics)} features on the {args.split} split"
    )

    important_features = load_and_validate_shap(
        args.shap_csv,
        requested_models,
        args.split,
        groups,
        args.top_k,
    )
    targets = build_target_rows(
        important_features,
        statistics,
        args.lambda_partial,
        args.lambda_one_way,
    )
    targets.to_csv(args.output_dir / "feasible_attack_targets.csv", index=False)

    top_targets = targets[targets["attackability_score"] > 0].sort_values(
        ["attackability_score", "normalized_importance"], ascending=False
    )
    top_targets.to_csv(
        args.output_dir / "top_feasible_attack_targets.csv", index=False
    )

    operator_summary = build_operator_summary(targets)
    operator_summary.to_csv(
        args.output_dir / "operator_target_summary.csv", index=False
    )
    write_latex_table(
        args.output_dir / "latex_feasible_attack_targets_table.tex", top_targets
    )
    write_paper_summary(
        args.output_dir / "attack_target_summary_for_paper.md",
        targets,
        top_targets,
        operator_summary,
        args.split,
    )

    print_summary(targets, top_targets, operator_summary)
    print(f"\nSaved Section 5.3 outputs to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
