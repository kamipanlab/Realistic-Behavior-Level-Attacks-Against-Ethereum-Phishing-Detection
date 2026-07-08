#!/usr/bin/env python3
# KamiPan Lab 2026
"""Section 5.2 SHAP importance analysis for the 132-feature clean models."""

import argparse
import json
import os
import shlex
import sys
import tempfile
import textwrap
import warnings
from collections import Counter
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "eth_phishing_matplotlib")
)

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for import_path in (SCRIPT_DIR, REPO_ROOT):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from extract_features import (  # noqa: E402
    BASE_FEATURE_COLUMNS_36,
    FEATURE_COLUMNS_132,
    RATIO_FEATURE_COLUMNS_24,
    SCOPE_NAMES,
)
from train_clean_baselines import load_dataset  # noqa: E402


MODEL_FILES = {
    "xgboost": "xgboost_best_model.pkl",
    "lightgbm": "lightgbm_best_model.pkl",
}
SCOPE_ORDER = ["normal", "internal", "all", "cross_type_ratio"]
SEMANTIC_ORDER = [
    "Temporal activity",
    "Transaction activity and direction",
    "Address interaction",
    "Financial amount",
    "Transaction-type ratio",
    "Amount-type ratio",
]
EXPECTED_SCOPE_COUNTS = {
    "normal": 36,
    "internal": 36,
    "all": 36,
    "cross_type_ratio": 24,
}
EXPECTED_SEMANTIC_COUNTS = {
    "Temporal activity": 33,
    "Transaction activity and direction": 18,
    "Address interaction": 12,
    "Financial amount": 45,
    "Transaction-type ratio": 14,
    "Amount-type ratio": 10,
}
OVERLAP_K_VALUES = [5, 10, 15, 20, 30]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_csv", type=Path, required=True)
    parser.add_argument("--model_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument(
        "--split_dir",
        type=Path,
        help=(
            "Optional split-artifact directory. Supports test_predictions.csv "
            "or train_addresses/test_addresses files."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--shap_split", choices=("train", "test", "both"), default="both"
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        help="Optional maximum SHAP rows sampled independently from each split.",
    )
    parser.add_argument("--top_k", type=int, default=30)
    args = parser.parse_args()
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max_samples must be at least 1")
    if args.top_k < 1:
        parser.error("--top_k must be at least 1")
    return args


def build_feature_groups():
    """Map every extractor feature to scope and semantic category."""
    base_category = {}
    category_slices = [
        ("Temporal activity", 0, 11),
        ("Transaction activity and direction", 11, 17),
        ("Address interaction", 17, 21),
        ("Financial amount", 21, 36),
    ]
    for category, start, stop in category_slices:
        for feature in BASE_FEATURE_COLUMNS_36[start:stop]:
            base_category[feature] = category

    ratio_category = {
        feature: "Transaction-type ratio"
        for feature in RATIO_FEATURE_COLUMNS_24[:14]
    }
    ratio_category.update(
        {
            feature: "Amount-type ratio"
            for feature in RATIO_FEATURE_COLUMNS_24[14:]
        }
    )

    mapping = {}
    ratio_set = set(RATIO_FEATURE_COLUMNS_24)
    for feature in FEATURE_COLUMNS_132:
        if feature in ratio_set:
            mapping[feature] = {
                "scope_group": "cross_type_ratio",
                "semantic_category": ratio_category[feature],
            }
            continue

        matches = [scope for scope in SCOPE_NAMES if feature.endswith(f"_{scope}")]
        if len(matches) != 1:
            raise ValueError(f"Could not assign one scope to feature: {feature}")
        scope = matches[0]
        base_name = feature[: -(len(scope) + 1)]
        if base_name not in base_category:
            raise ValueError(f"Unmapped base feature: {feature}")
        mapping[feature] = {
            "scope_group": scope,
            "semantic_category": base_category[base_name],
        }

    if set(mapping) != set(FEATURE_COLUMNS_132):
        unmapped = sorted(set(FEATURE_COLUMNS_132) - set(mapping))
        raise ValueError(f"Unmapped extractor features: {unmapped}")

    scope_counts = Counter(item["scope_group"] for item in mapping.values())
    semantic_counts = Counter(item["semantic_category"] for item in mapping.values())
    if dict(scope_counts) != EXPECTED_SCOPE_COUNTS:
        raise ValueError(
            f"Invalid scope counts: {dict(scope_counts)}; expected {EXPECTED_SCOPE_COUNTS}"
        )
    if dict(semantic_counts) != EXPECTED_SEMANTIC_COUNTS:
        raise ValueError(
            "Invalid semantic counts: "
            f"{dict(semantic_counts)}; expected {EXPECTED_SEMANTIC_COUNTS}"
        )
    return mapping, dict(scope_counts), dict(semantic_counts)


def validate_dataset_schema(feature_names):
    if len(feature_names) != 132:
        raise ValueError(f"Expected exactly 132 feature columns, found {len(feature_names)}")
    if list(feature_names) != list(FEATURE_COLUMNS_132):
        for index, (actual, expected) in enumerate(
            zip(feature_names, FEATURE_COLUMNS_132), start=1
        ):
            if actual != expected:
                raise ValueError(
                    f"Feature order mismatch at position {index}: "
                    f"CSV={actual}, extractor={expected}"
                )
        raise ValueError("CSV feature schema differs from FEATURE_COLUMNS_132")


def normalize_addresses(values):
    return pd.Series(values).astype(str).str.strip().str.lower()


def read_address_artifact(path):
    """Read address values from CSV, JSON, or plain text split artifacts."""
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            values = data
        elif isinstance(data, dict):
            for key in ("addresses", "train_addresses", "test_addresses"):
                if isinstance(data.get(key), list):
                    values = data[key]
                    break
            else:
                raise ValueError(f"No address list found in {path}")
        else:
            raise ValueError(f"Unsupported JSON split format: {path}")
    elif path.suffix.lower() == ".csv":
        dataframe = pd.read_csv(path)
        address_column = next(
            (column for column in dataframe.columns if str(column).lower() == "address"),
            dataframe.columns[0],
        )
        values = dataframe[address_column]
    else:
        values = [line for line in path.read_text(encoding="utf-8").splitlines() if line]
    return set(normalize_addresses(values))


def find_split_file(directory, stem):
    candidates = [
        directory / f"{stem}.csv",
        directory / f"{stem}.json",
        directory / f"{stem}.txt",
    ]
    return next((path for path in candidates if path.exists()), None)


def resolve_split_addresses(addresses, labels, split_dir, model_dir, seed):
    """Recover the Section 5.1 split, preferring saved test predictions."""
    all_addresses = set(addresses)
    source_dir = split_dir if split_dir is not None else model_dir
    train_file = find_split_file(source_dir, "train_addresses")
    test_file = find_split_file(source_dir, "test_addresses")
    predictions_file = source_dir / "test_predictions.csv"

    train_addresses = read_address_artifact(train_file) if train_file else None
    if test_file:
        test_addresses = read_address_artifact(test_file)
        source = f"{test_file}"
    elif predictions_file.exists():
        predictions = pd.read_csv(predictions_file)
        if "address" not in predictions.columns:
            raise ValueError(f"{predictions_file} has no address column")
        test_addresses = set(normalize_addresses(predictions["address"]))
        source = f"{predictions_file}"

        if "true_label" in predictions.columns:
            label_by_address = dict(zip(addresses, labels.astype(int)))
            expected = predictions["address"].astype(str).str.strip().str.lower().map(
                label_by_address
            )
            actual = pd.to_numeric(predictions["true_label"], errors="coerce")
            if expected.isna().any() or not np.array_equal(expected.to_numpy(), actual.to_numpy()):
                raise ValueError("Saved test_predictions labels do not match the input CSV")
    elif split_dir is not None:
        raise FileNotFoundError(
            f"No recognized split artifacts found in explicit --split_dir {split_dir}"
        )
    else:
        indices = np.arange(len(addresses))
        train_indices, test_indices = train_test_split(
            indices,
            test_size=0.25,
            random_state=seed,
            stratify=labels,
        )
        train_addresses = set(addresses.iloc[train_indices])
        test_addresses = set(addresses.iloc[test_indices])
        source = "reconstructed stratified 75/25 split"

    unknown_test = test_addresses - all_addresses
    if unknown_test:
        raise ValueError(f"Saved test split contains {len(unknown_test)} unknown addresses")
    if train_addresses is None:
        train_addresses = all_addresses - test_addresses
    unknown_train = train_addresses - all_addresses
    if unknown_train:
        raise ValueError(f"Saved train split contains {len(unknown_train)} unknown addresses")
    if train_addresses & test_addresses:
        raise ValueError("Train and test address sets overlap")
    if train_addresses | test_addresses != all_addresses:
        missing = all_addresses - (train_addresses | test_addresses)
        raise ValueError(f"Split artifacts do not assign {len(missing)} dataset addresses")
    return train_addresses, test_addresses, source


def resolve_model_file(model_dir, model_name):
    expected = model_dir / MODEL_FILES[model_name]
    if expected.exists():
        return expected
    matches = sorted(model_dir.glob(f"*{model_name}*model*.pkl"))
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(
        f"Could not uniquely resolve {model_name} model in {model_dir}; matches={matches}"
    )


def load_models(model_dir, feature_names):
    models = {}
    for model_name in MODEL_FILES:
        path = resolve_model_file(model_dir, model_name)
        model = joblib.load(path)
        if getattr(model, "n_features_in_", None) != 132:
            raise ValueError(
                f"{path} expects {getattr(model, 'n_features_in_', None)} features, not 132"
            )
        model_features = [str(value) for value in getattr(model, "feature_names_in_", [])]
        if model_features and model_features != list(feature_names):
            raise ValueError(f"{path} feature names/order differ from the input CSV")
        models[model_name] = model
        print(f"Loaded {model_name}: {path}")
    return models


def stratified_sample(features, labels, max_samples, seed):
    if max_samples is None or len(features) <= max_samples:
        return features.reset_index(drop=True), labels.reset_index(drop=True)
    if max_samples < labels.nunique():
        selected = np.random.default_rng(seed).choice(
            len(features), size=max_samples, replace=False
        )
    else:
        selected, _ = train_test_split(
            np.arange(len(features)),
            train_size=max_samples,
            random_state=seed,
            stratify=labels,
        )
    return (
        features.iloc[selected].reset_index(drop=True),
        labels.iloc[selected].reset_index(drop=True),
    )


def positive_class_shap_values(model, features):
    """Return a finite [samples, features] SHAP matrix for class label 1."""
    explainer = shap.TreeExplainer(model)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="LightGBM binary classifier with TreeExplainer.*",
            category=UserWarning,
        )
        values = explainer.shap_values(features, check_additivity=False)

    if isinstance(values, list):
        if len(values) == 2:
            values = values[1]
        elif len(values) == 1:
            values = values[0]
        else:
            raise ValueError(f"Unexpected SHAP class-list length: {len(values)}")
    values = np.asarray(values)
    if values.ndim == 3:
        if values.shape[-1] == 2:
            values = values[:, :, 1]
        elif values.shape[0] == 2:
            values = values[1]
        else:
            raise ValueError(f"Cannot identify phishing class in SHAP shape {values.shape}")
    if values.shape != features.shape:
        raise ValueError(
            f"SHAP shape {values.shape} does not match feature matrix {features.shape}"
        )
    if not np.isfinite(values).all():
        raise ValueError("SHAP values contain NaN or infinity")
    return values


def importance_rows(model_name, split_name, shap_values, feature_names, groups):
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    total = float(mean_abs.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError(f"Invalid total SHAP importance for {model_name}/{split_name}: {total}")
    normalized = mean_abs / total
    order = np.argsort(-mean_abs, kind="stable")
    rows = []
    for rank, feature_index in enumerate(order, start=1):
        feature = feature_names[feature_index]
        rows.append(
            {
                "model": model_name,
                "split": split_name,
                "rank": rank,
                "feature": feature,
                "scope_group": groups[feature]["scope_group"],
                "semantic_category": groups[feature]["semantic_category"],
                "mean_abs_shap": float(mean_abs[feature_index]),
                "normalized_importance": float(normalized[feature_index]),
            }
        )
    if not np.isclose(sum(row["normalized_importance"] for row in rows), 1.0):
        raise ValueError(f"Normalized importance does not sum to 1 for {model_name}/{split_name}")
    return rows


def aggregate_importance(feature_importance, group_column, output_group_column):
    aggregate = (
        feature_importance.groupby(["model", "split", group_column], sort=False)
        .agg(
            total_mean_abs_shap=("mean_abs_shap", "sum"),
            total_normalized_importance=("normalized_importance", "sum"),
            number_of_features=("feature", "nunique"),
        )
        .reset_index()
        .rename(columns={group_column: output_group_column})
    )
    for (model, split), group in aggregate.groupby(["model", "split"]):
        if not np.isclose(group["total_normalized_importance"].sum(), 1.0):
            raise ValueError(f"Aggregated importance does not sum to 1 for {model}/{split}")
    return aggregate


def build_rank_comparison(feature_importance, split_name):
    selected = feature_importance[feature_importance["split"] == split_name]
    metadata = selected.drop_duplicates("feature")[[
        "feature",
        "scope_group",
        "semantic_category",
    ]]
    xgboost = selected[selected["model"] == "xgboost"][[
        "feature",
        "rank",
        "mean_abs_shap",
    ]].rename(
        columns={
            "rank": "xgboost_rank",
            "mean_abs_shap": "xgboost_mean_abs_shap",
        }
    )
    lightgbm = selected[selected["model"] == "lightgbm"][[
        "feature",
        "rank",
        "mean_abs_shap",
    ]].rename(
        columns={
            "rank": "lightgbm_rank",
            "mean_abs_shap": "lightgbm_mean_abs_shap",
        }
    )
    comparison = metadata.merge(xgboost, on="feature").merge(lightgbm, on="feature")
    comparison["rank_difference"] = (
        comparison["xgboost_rank"] - comparison["lightgbm_rank"]
    ).abs()
    return comparison[[
        "feature",
        "scope_group",
        "semantic_category",
        "xgboost_rank",
        "lightgbm_rank",
        "xgboost_mean_abs_shap",
        "lightgbm_mean_abs_shap",
        "rank_difference",
    ]].sort_values(["xgboost_rank", "lightgbm_rank"])


def build_topk_overlap(feature_importance):
    result = {}
    for split_name in feature_importance["split"].drop_duplicates():
        selected = feature_importance[feature_importance["split"] == split_name]
        model_features = {
            model: selected[selected["model"] == model]
            .sort_values("rank")["feature"]
            .tolist()
            for model in MODEL_FILES
        }
        result[split_name] = {}
        for k in OVERLAP_K_VALUES:
            xgboost = set(model_features["xgboost"][:k])
            lightgbm = set(model_features["lightgbm"][:k])
            overlap = sorted(xgboost & lightgbm)
            union = xgboost | lightgbm
            result[split_name][str(k)] = {
                "overlap_count": len(overlap),
                "overlap_fraction_of_k": len(overlap) / k,
                "jaccard": len(overlap) / len(union) if union else 0.0,
                "features": overlap,
            }
    return result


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


def write_latex_table(path, columns, rows, column_spec):
    lines = [
        f"\\begin{{tabular}}{{{column_spec}}}",
        "\\toprule",
        " & ".join(columns) + r" \\",
        "\\midrule",
    ]
    lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_figure(fig, output_dir, stem):
    fig.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def readable_feature(feature):
    return feature.replace("_", " ")


def plot_top_features(feature_importance, model_name, split_name, output_dir):
    selected = (
        feature_importance[
            (feature_importance["model"] == model_name)
            & (feature_importance["split"] == split_name)
        ]
        .nsmallest(30, "rank")
        .sort_values("normalized_importance")
    )
    fig, axis = plt.subplots(figsize=(11, 10))
    axis.barh(
        [readable_feature(feature) for feature in selected["feature"]],
        selected["normalized_importance"],
        color="#2878B5" if model_name == "xgboost" else "#D95F02",
    )
    axis.set_xlabel("Normalized mean absolute SHAP importance")
    axis.set_title(f"{model_name.upper()} top 30 SHAP features ({split_name})")
    axis.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    save_figure(fig, output_dir, f"{model_name}_top30_shap_bar")


def plot_group_importance(
    aggregate, split_name, group_column, order, title, output_dir, stem
):
    selected = aggregate[aggregate["split"] == split_name]
    pivot = selected.pivot(
        index=group_column,
        columns="model",
        values="total_normalized_importance",
    ).reindex(order)
    positions = np.arange(len(pivot))
    width = 0.36
    fig, axis = plt.subplots(figsize=(10, 5.5))
    axis.bar(
        positions - width / 2,
        pivot["xgboost"],
        width,
        label="XGBoost",
        color="#2878B5",
    )
    axis.bar(
        positions + width / 2,
        pivot["lightgbm"],
        width,
        label="LightGBM",
        color="#D95F02",
    )
    axis.set_xticks(positions)
    axis.set_xticklabels(
        [readable_feature(label) for label in pivot.index], rotation=20, ha="right"
    )
    axis.set_ylabel("Total normalized SHAP importance")
    axis.set_title(f"{title} ({split_name})")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_figure(fig, output_dir, stem)


def plot_rank_scatter(comparison, output_dir):
    fig, axis = plt.subplots(figsize=(11, 8))
    axis.scatter(
        comparison["xgboost_rank"],
        comparison["lightgbm_rank"],
        alpha=0.65,
        s=28,
        color="#4C78A8",
    )
    axis.plot([1, 132], [1, 132], linestyle="--", color="black", alpha=0.5)
    annotated = comparison.assign(
        average_rank=(comparison["xgboost_rank"] + comparison["lightgbm_rank"]) / 2
    ).nsmallest(8, "average_rank")
    for number, (_, row) in enumerate(annotated.iterrows(), start=1):
        axis.annotate(
            str(number),
            (row["xgboost_rank"], row["lightgbm_rank"]),
            fontsize=8,
            fontweight="bold",
            xytext=(4, 4),
            textcoords="offset points",
        )
    axis.set_xlabel("XGBoost SHAP rank")
    axis.set_ylabel("LightGBM SHAP rank")
    axis.set_title("XGBoost vs LightGBM feature ranks")
    axis.grid(alpha=0.2)
    feature_key = "\n".join(
        f"{number}. "
        + textwrap.fill(readable_feature(row["feature"]), width=38).replace(
            "\n", "\n   "
        )
        for number, (_, row) in enumerate(annotated.iterrows(), start=1)
    )
    fig.text(
        0.72,
        0.5,
        "Highest jointly ranked features\n\n" + feature_key,
        va="center",
        fontsize=8,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.9},
    )
    fig.tight_layout(rect=(0, 0, 0.70, 1))
    save_figure(fig, output_dir, "xgb_lgbm_rank_scatter")


def create_latex_outputs(
    output_dir,
    feature_importance,
    scope_importance,
    semantic_importance,
    rank_comparison,
    split_name,
    top_k,
):
    selected = feature_importance[feature_importance["split"] == split_name]
    normalized = selected.pivot(
        index="feature", columns="model", values="normalized_importance"
    )
    combined = rank_comparison.copy()
    combined["average_rank"] = (
        combined["xgboost_rank"] + combined["lightgbm_rank"]
    ) / 2
    combined = combined.sort_values("average_rank").head(top_k)
    top_rows = []
    for rank, (_, row) in enumerate(combined.iterrows(), start=1):
        top_rows.append(
            [
                str(rank),
                latex_escape(row["feature"]),
                latex_escape(row["scope_group"]),
                latex_escape(row["semantic_category"]),
                f"{normalized.loc[row['feature'], 'xgboost']:.4f}",
                f"{normalized.loc[row['feature'], 'lightgbm']:.4f}",
            ]
        )
    write_latex_table(
        output_dir / "latex_top_features_table.tex",
        ["Rank", "Feature", "Scope", "Category", "XGBoost", "LightGBM"],
        top_rows,
        "rlllrr",
    )

    def aggregate_rows(dataframe, group_column, order):
        pivot = dataframe[dataframe["split"] == split_name].pivot(
            index=group_column,
            columns="model",
            values="total_normalized_importance",
        ).reindex(order)
        return [
            [
                latex_escape(group),
                f"{pivot.loc[group, 'xgboost']:.4f}",
                f"{pivot.loc[group, 'lightgbm']:.4f}",
            ]
            for group in pivot.index
        ]

    write_latex_table(
        output_dir / "latex_scope_importance_table.tex",
        ["Scope group", "XGBoost", "LightGBM"],
        aggregate_rows(scope_importance, "scope_group", SCOPE_ORDER),
        "lrr",
    )
    write_latex_table(
        output_dir / "latex_semantic_category_importance_table.tex",
        ["Semantic category", "XGBoost", "LightGBM"],
        aggregate_rows(
            semantic_importance, "semantic_category", SEMANTIC_ORDER
        ),
        "lrr",
    )


def create_paper_summary(
    output_dir,
    feature_importance,
    scope_importance,
    semantic_importance,
    rank_comparison,
    overlap,
    split_name,
):
    lines = [
        "# Section 5.2 SHAP feature-importance summary",
        "",
        f"Primary reporting split: **{split_name}**.",
        "",
    ]
    top_sets = {}
    for model in MODEL_FILES:
        top = feature_importance[
            (feature_importance["model"] == model)
            & (feature_importance["split"] == split_name)
        ].nsmallest(10, "rank")
        top_sets[model] = set(top["feature"])
        lines.extend([f"## Top features for {model}", ""])
        for _, row in top.iterrows():
            lines.append(
                f"- {int(row['rank'])}. `{row['feature']}` "
                f"({row['scope_group']}; {row['semantic_category']}): "
                f"{row['normalized_importance']:.4f}"
            )
        lines.append("")

    shared = sorted(top_sets["xgboost"] & top_sets["lightgbm"])
    lines.extend(
        [
            "## Shared important features",
            "",
            f"The models share {len(shared)} of their top-10 features: "
            + (", ".join(f"`{feature}`" for feature in shared) if shared else "none"),
            "",
        ]
    )

    for title, dataframe, group_column in (
        ("Scope groups", scope_importance, "scope_group"),
        ("Semantic categories", semantic_importance, "semantic_category"),
    ):
        lines.extend([f"## Most important {title.lower()}", ""])
        selected = dataframe[dataframe["split"] == split_name]
        for model in MODEL_FILES:
            ranked = selected[selected["model"] == model].sort_values(
                "total_normalized_importance", ascending=False
            )
            descriptions = ", ".join(
                f"{row[group_column]}={row['total_normalized_importance']:.4f}"
                for _, row in ranked.iterrows()
            )
            lines.append(f"- {model}: {descriptions}")
        lines.append("")

    rank_correlation = rank_comparison["xgboost_rank"].corr(
        rank_comparison["lightgbm_rank"], method="spearman"
    )
    top10_overlap = overlap[split_name]["10"]["overlap_fraction_of_k"]
    if rank_correlation >= 0.7 and top10_overlap >= 0.5:
        interpretation = "strongly similar"
    elif rank_correlation >= 0.4 or top10_overlap >= 0.3:
        interpretation = "partly similar"
    else:
        interpretation = "substantially different"
    lines.extend(
        [
            "## Cross-model agreement",
            "",
            f"Spearman rank correlation is {rank_correlation:.4f}; top-10 overlap is "
            f"{int(top10_overlap * 10)}/10. The models rely on **{interpretation}** "
            "behavioral evidence.",
            "",
        ]
    )
    (output_dir / "shap_summary_for_paper.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def print_command(args):
    lines = [
        "python3 experiments/analyze_feature_importance.py",
        f"--input_csv {shlex.quote(str(args.input_csv))}",
        f"--model_dir {shlex.quote(str(args.model_dir))}",
        f"--output_dir {shlex.quote(str(args.output_dir))}",
    ]
    if args.split_dir is not None:
        lines.append(f"--split_dir {shlex.quote(str(args.split_dir))}")
    lines.extend([f"--seed {args.seed}", f"--shap_split {args.shap_split}"])
    if args.max_samples is not None:
        lines.append(f"--max_samples {args.max_samples}")
    lines.append(f"--top_k {args.top_k}")
    print("\nExact command:")
    print(" \\\n  ".join(lines))


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    groups, scope_counts, semantic_counts = build_feature_groups()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=pd.errors.DtypeWarning)
        addresses, labels, features, feature_names, invalid_count, infinite_count = load_dataset(
            args.input_csv
        )
    validate_dataset_schema(feature_names)
    print(f"Dataset shape: ({len(features)}, {len(feature_names) + 2})")
    print(f"Feature count: {len(feature_names)}")
    print(f"NaN/non-numeric replaced with 0: {invalid_count}")
    print(f"Inf replaced with 0: {infinite_count}")
    print(f"Scope grouping counts: {scope_counts}; total={sum(scope_counts.values())}")
    print(
        f"Semantic grouping counts: {semantic_counts}; "
        f"total={sum(semantic_counts.values())}"
    )

    train_addresses, test_addresses, split_source = resolve_split_addresses(
        addresses, labels, args.split_dir, args.model_dir, args.seed
    )
    print(f"Split source: {split_source}")
    train_mask = addresses.isin(train_addresses)
    test_mask = addresses.isin(test_addresses)
    split_data = {
        "train": (features.loc[train_mask], labels.loc[train_mask]),
        "test": (features.loc[test_mask], labels.loc[test_mask]),
    }
    print(
        f"Train size: {int(train_mask.sum())}; class distribution: "
        f"{dict(Counter(labels.loc[train_mask].astype(int)))}"
    )
    print(
        f"Test size: {int(test_mask.sum())}; class distribution: "
        f"{dict(Counter(labels.loc[test_mask].astype(int)))}"
    )

    models = load_models(args.model_dir, feature_names)
    expected_metrics_path = args.model_dir / "clean_detection_metrics.csv"
    expected_metrics = (
        pd.read_csv(expected_metrics_path).set_index("model")
        if expected_metrics_path.exists()
        else None
    )
    for model_name, model in models.items():
        predictions = model.predict(split_data["test"][0])
        accuracy = accuracy_score(split_data["test"][1], predictions)
        message = f"Loaded {model_name} test accuracy: {accuracy:.12f}"
        if expected_metrics is not None and model_name in expected_metrics.index:
            expected = float(expected_metrics.loc[model_name, "accuracy"])
            if not np.isclose(accuracy, expected):
                raise ValueError(
                    f"{model_name} accuracy {accuracy} differs from Section 5.1 {expected}"
                )
            message += f" (matches Section 5.1: {expected:.12f})"
        print(message)

    requested_splits = (
        ["train", "test"] if args.shap_split == "both" else [args.shap_split]
    )
    selected_data = {}
    for split_index, split_name in enumerate(requested_splits):
        selected_data[split_name] = stratified_sample(
            *split_data[split_name],
            max_samples=args.max_samples,
            seed=args.seed + split_index,
        )
        selected_labels = selected_data[split_name][1]
        print(
            f"SHAP split {split_name}: {len(selected_labels)} samples; "
            f"class distribution: {dict(Counter(selected_labels.astype(int)))}"
        )

    all_rows = []
    for model_name, model in models.items():
        for split_name in requested_splits:
            selected_features = selected_data[split_name][0]
            print(
                f"Computing TreeExplainer SHAP: model={model_name}, "
                f"split={split_name}, samples={len(selected_features)}"
            )
            values = positive_class_shap_values(model, selected_features)
            print(
                f"Validated finite SHAP matrix for {model_name}/{split_name}: "
                f"{values.shape}"
            )
            all_rows.extend(
                importance_rows(
                    model_name, split_name, values, feature_names, groups
                )
            )

    feature_importance = pd.DataFrame(all_rows)
    feature_importance.to_csv(
        args.output_dir / "shap_feature_importance.csv", index=False
    )
    scope_importance = aggregate_importance(
        feature_importance, "scope_group", "scope_group"
    )
    scope_importance.to_csv(
        args.output_dir / "shap_scope_importance.csv", index=False
    )
    semantic_importance = aggregate_importance(
        feature_importance, "semantic_category", "semantic_category"
    )
    semantic_importance.to_csv(
        args.output_dir / "shap_semantic_category_importance.csv", index=False
    )
    top_features = (
        feature_importance.sort_values(["model", "split", "rank"])
        .groupby(["model", "split"], sort=False)
        .head(args.top_k)
    )
    top_features.to_csv(args.output_dir / "top_features_by_model.csv", index=False)

    primary_split = "test" if "test" in requested_splits else requested_splits[0]
    rank_comparison = build_rank_comparison(feature_importance, primary_split)
    rank_comparison.to_csv(
        args.output_dir / "feature_rank_comparison.csv", index=False
    )
    overlap = build_topk_overlap(feature_importance)
    (args.output_dir / "topk_overlap.json").write_text(
        json.dumps(overlap, indent=2), encoding="utf-8"
    )

    create_latex_outputs(
        args.output_dir,
        feature_importance,
        scope_importance,
        semantic_importance,
        rank_comparison,
        primary_split,
        args.top_k,
    )
    create_paper_summary(
        args.output_dir,
        feature_importance,
        scope_importance,
        semantic_importance,
        rank_comparison,
        overlap,
        primary_split,
    )

    plot_top_features(feature_importance, "xgboost", primary_split, args.output_dir)
    plot_top_features(feature_importance, "lightgbm", primary_split, args.output_dir)
    plot_group_importance(
        scope_importance,
        primary_split,
        "scope_group",
        SCOPE_ORDER,
        "SHAP importance by scope",
        args.output_dir,
        "scope_importance_bar",
    )
    plot_group_importance(
        semantic_importance,
        primary_split,
        "semantic_category",
        SEMANTIC_ORDER,
        "SHAP importance by semantic category",
        args.output_dir,
        "semantic_category_importance_bar",
    )
    plot_rank_scatter(rank_comparison, args.output_dir)

    for model_name in MODEL_FILES:
        top10 = feature_importance[
            (feature_importance["model"] == model_name)
            & (feature_importance["split"] == primary_split)
        ].nsmallest(10, "rank")
        print(f"\nTop 10 {model_name} features ({primary_split}):")
        for _, row in top10.iterrows():
            print(
                f"  {int(row['rank']):02d}. {row['feature']}: "
                f"mean_abs_shap={row['mean_abs_shap']:.8g}, "
                f"normalized={row['normalized_importance']:.6f}"
            )

    print(f"\nSaved Section 5.2 outputs to: {args.output_dir.resolve()}")
    print_command(args)


if __name__ == "__main__":
    main()
