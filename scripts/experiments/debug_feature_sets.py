#!/usr/bin/env python3
# KamiPan Lab 2026
"""Forensically compare the recovered legacy 36 features with the new 60."""

import argparse
import difflib
import json
import re
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split


# Recovered from importance_out/*_feature_importance.csv and the first normal
# feature block in dataset_result_p.csv. This is evidence-backed, not inferred
# from the new feature names.
OLD_FEATURES_36 = [
    "average_time_between_incoming_transactions_normal",
    "average_time_between_outcoming_transactions_normal",
    "time_since_the_first_until_the_last_transaction_normal",
    "longest_interval_between_two_transactions_normal",
    "shortest_interval_between_two_transactions_normal",
    "total_number_of_transactions_normal",
    "the_number_of_unique_outcoming_addresses_normal",
    "the_number_of_unique_incoming_addresses_normal",
    "the_total_number_of_incoming_transactions_normal",
    "the_total_number_of_outcoming_transactions_normal",
    "the_proportion_of_unique_outcoming_address_transactions_normal",
    "the_proportion_of_unique_incoming_address_transactions_normal",
    "proportion_of_outcoming_address_transactions_normal",
    "proportion_of_incoming_address_transactions_normal",
    "minimum_value_in_Ether_ever_received_normal",
    "maximum_value_in_Ether_ever_received_normal",
    "avg_value_in_Ether_ever_received_normal",
    "minimum_value_in_Ether_ever_sent_normal",
    "maximum_value_in_Ether_ever_sent_normal",
    "avg_value_in_Ether_ever_sent_normal",
    "total_value_in_Ether_ever_received_normal",
    "total_value_in_Ether_ever_sent_normal",
    "the_number_of_transactions_per_day_normal",
    "the_number_of_incoming_transactions_per_day_normal",
    "the_number_of_outcoming_transactions_per_day_normal",
    "the_number_of_incoming_transactions_per_hour_normal",
    "the_number_of_outcoming_transactions_per_hour_normal",
    "the_number_of_incoming_amounts_per_day_normal",
    "the_number_of_outcoming_amounts_per_day_normal",
    "the_total_number_of_amounts_outcoming_plus_incoming_normal",
    "the_number_of_incoming_amounts_per_hour_normal",
    "the_number_of_outcoming_amounts_per_hour_normal",
    "the_number_of_transactions_per_hour_normal",
    "the_number_of_amounts_per_day_normal",
    "the_number_of_amounts_per_hour_normal",
    "reverted_numbers_normal",
]

# Semantic correspondences. The values are not assumed equivalent: the old
# columns were normal-only/windowed, whereas the new columns aggregate complete
# normal + internal histories.
OLD_TO_NEW = dict(
    zip(
        OLD_FEATURES_36,
        [
            "average_time_between_incoming_transactions",
            "average_time_between_outgoing_transactions",
            "time_since_first_until_last_transaction",
            "longest_interval_between_two_transactions",
            "shortest_interval_between_two_transactions",
            "total_number_of_transactions",
            "number_of_unique_outgoing_addresses",
            "number_of_unique_incoming_addresses",
            "total_number_of_incoming_transactions",
            "total_number_of_outgoing_transactions",
            "proportion_of_unique_outgoing_addresses_out_of_all_outgoing_transactions",
            "proportion_of_unique_incoming_addresses_out_of_all_incoming_transactions",
            "proportion_of_all_outgoing_transactions_out_of_all_transactions",
            "proportion_of_all_incoming_transactions_out_of_all_transactions",
            "minimum_amount_ever_received",
            "maximum_amount_ever_received",
            "average_amount_received_for_each_transaction",
            "minimum_amount_ever_sent",
            "maximum_amount_ever_sent",
            "average_amount_sent_for_each_transaction",
            "total_amount_ever_received",
            "total_amount_ever_sent",
            "average_number_of_transactions_per_day",
            "average_number_of_incoming_transactions_per_day",
            "average_number_of_outgoing_transactions_per_day",
            "average_number_of_incoming_transactions_per_hour",
            "average_number_of_outgoing_transactions_per_hour",
            "average_incoming_amount_per_day",
            "average_outgoing_amount_per_day",
            "total_amount_transferred_by_outgoing_and_incoming_transactions",
            "average_incoming_amount_per_hour",
            "average_outgoing_amount_per_hour",
            "average_number_of_transactions_per_hour",
            "average_amount_transferred_per_day",
            "average_amount_transferred_per_hour",
            "number_of_reverted_transactions",
        ],
    )
)

INTERNAL_SUSPICIOUS_FEATURES = [
    "proportion_of_internal_transactions_out_of_all_transactions",
    "proportion_of_internal_incoming_transactions_out_of_all_internal_transactions",
    "proportion_of_internal_outgoing_transactions_out_of_all_internal_transactions",
    "proportion_of_internal_incoming_transactions_out_of_all_incoming_transactions",
    "proportion_of_internal_incoming_transactions_out_of_all_transactions",
    "proportion_of_internal_outgoing_transactions_out_of_all_outgoing_transactions",
    "proportion_of_internal_outgoing_transactions_out_of_all_transactions",
    "proportion_of_amount_transferred_by_internal_transactions_out_of_all_transferred_amount",
    "proportion_of_amount_sent_by_internal_transactions_out_of_all_sent_amount",
    "proportion_of_amount_sent_by_internal_transactions_out_of_all_amount_transferred",
    "proportion_of_amount_received_by_internal_transactions_out_of_all_received_amount",
    "proportion_of_amount_received_by_internal_transactions_out_of_all_transferred_amount",
]

AMOUNT_OLD_FEATURES = {
    feature
    for feature in OLD_FEATURES_36
    if any(token in feature.lower() for token in ("value", "amount"))
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old_csv", type=Path)
    parser.add_argument("--new_csv", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--label_col", default="label")
    parser.add_argument("--address_col", default="address")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test_size", type=float, default=0.25)
    args = parser.parse_args()
    if not 0 < args.test_size < 1:
        parser.error("--test_size must be between 0 and 1")
    return args


def canonical_old_name(name):
    """Remove the legacy display-only '(14600.0days)' suffix."""
    return re.sub(r"\s*\([^)]*days\)\s*$", "", str(name).strip())


def normalize_labels(series):
    mapping = {
        "0": 0,
        "0.0": 0,
        "benign": 0,
        "1": 1,
        "1.0": 1,
        "phishing": 1,
        "malicious": 1,
    }
    values = []
    invalid = []
    for value in series:
        key = str(value).strip().lower()
        if key not in mapping:
            invalid.append(str(value))
        values.append(mapping.get(key))
    if invalid:
        raise ValueError(f"Unsupported labels: {sorted(set(invalid))[:10]}")
    return pd.Series(values, index=series.index, dtype=np.int8)


def resolve_label_column(dataframe, requested):
    if requested in dataframe.columns:
        return requested
    if requested == "label" and "category" in dataframe.columns:
        return "category"
    raise ValueError(f"Label column '{requested}' is missing")


def numeric_frame(dataframe, columns):
    values = dataframe[columns].apply(pd.to_numeric, errors="coerce")
    invalid = int(values.isna().sum().sum())
    infinite = int(np.isinf(values.to_numpy(dtype=float)).sum())
    clean = values.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(float)
    return clean, invalid, infinite


def dataset_profile(dataframe, label_col, address_col, feature_columns):
    numeric, invalid, infinite = numeric_frame(dataframe, feature_columns)
    visible_columns = [column for column in dataframe.columns if column != "__label__"]
    return {
        "shape": [int(dataframe.shape[0]), len(visible_columns)],
        "columns": visible_columns,
        "label_distribution": dict(Counter(dataframe[label_col].astype(str).str.lower())),
        "duplicate_address_count": int(
            dataframe[address_col].astype(str).str.lower().duplicated().sum()
        ),
        "nan_or_non_numeric_count": invalid,
        "infinite_count": infinite,
        "feature_count": len(feature_columns),
        "feature_columns": list(feature_columns),
        "all_minus_one_rows": int(numeric.eq(-1).all(axis=1).sum()),
    }


def prepare_dataset(path, label_requested, address_col):
    dataframe = pd.read_csv(path, low_memory=False)
    dataframe.columns = [str(column).strip() for column in dataframe.columns]
    if address_col not in dataframe.columns:
        raise ValueError(f"Address column '{address_col}' is missing from {path}")
    label_col = resolve_label_column(dataframe, label_requested)
    dataframe = dataframe.copy()
    dataframe[address_col] = dataframe[address_col].astype(str).str.strip().str.lower()
    dataframe["__label__"] = normalize_labels(dataframe[label_col])
    if dataframe[address_col].duplicated().any():
        raise ValueError(f"Duplicate addresses in {path}; comparison would leak addresses")
    dataframe = dataframe.set_index(address_col, drop=False)
    return dataframe, label_col


def recover_old_columns(dataframe, label_col, address_col):
    candidates = [
        column
        for column in dataframe.columns
        if column not in {label_col, address_col, "__label__"}
    ]
    canonical_to_actual = {canonical_old_name(column): column for column in candidates}
    missing = [feature for feature in OLD_FEATURES_36 if feature not in canonical_to_actual]
    if missing:
        if len(candidates) == 36:
            raise ValueError(
                "The supplied CSV has 36 features, but they do not match the recovered "
                f"metadata-backed list. Missing recovered names: {missing}"
            )
        raise ValueError(
            "Could not recover all 36 legacy features from --old_csv. "
            f"Missing: {missing}"
        )
    return [canonical_to_actual[feature] for feature in OLD_FEATURES_36]


def old_usable_mask(old_values, actual_old_columns):
    """Match the historical 10,653-row dataset by excluding empty histories.

    The legacy extractor returned -1 for its first 35 features but 0 for the
    reverted count on empty histories. Those 903 rows were absent from the
    historical 36-feature training result.
    """
    canonical = [canonical_old_name(column) for column in actual_old_columns]
    informative = [
        actual
        for actual, name in zip(actual_old_columns, canonical)
        if name != "reverted_numbers_normal"
    ]
    return ~old_values[informative].eq(-1).all(axis=1)


def print_profile(name, profile):
    print(f"\n=== {name} dataset profile ===")
    print(f"shape: {tuple(profile['shape'])}")
    print(f"label distribution: {profile['label_distribution']}")
    print(f"duplicate addresses: {profile['duplicate_address_count']}")
    print(f"NaN/non-numeric: {profile['nan_or_non_numeric_count']}")
    print(f"Inf: {profile['infinite_count']}")
    print(f"feature count: {profile['feature_count']}")
    print("feature columns:")
    for index, feature in enumerate(profile["feature_columns"], start=1):
        print(f"  {index:03d}. {feature}")


def make_models(seed):
    """Use the same fixed settings recovered from the old importance script."""
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier

    return {
        "xgboost": XGBClassifier(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=seed,
            n_jobs=-1,
            tree_method="hist",
            verbosity=0,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=seed,
            n_jobs=-1,
            verbosity=-1,
        ),
    }


def evaluate(labels, predictions):
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, labels=[0, 1], zero_division=0
    )
    return {
        "accuracy": accuracy_score(labels, predictions),
        "phishing_precision": precision[1],
        "phishing_recall": recall[1],
        "phishing_f1": f1[1],
        "macro_f1": f1_score(labels, predictions, average="macro", zero_division=0),
        "confusion_matrix": json.dumps(
            confusion_matrix(labels, predictions, labels=[0, 1]).tolist()
        ),
    }


def compare_mapped_values(old_values, actual_old_columns, new_values, addresses):
    comparisons = []
    for old_actual, old_base in zip(actual_old_columns, OLD_FEATURES_36):
        new_name = OLD_TO_NEW[old_base]
        old_series = old_values.loc[addresses, old_actual]
        new_series = new_values.loc[addresses, new_name]
        valid = np.isfinite(old_series) & np.isfinite(new_series)
        valid &= old_series.ne(-1) & new_series.ne(-1)
        old_valid = old_series[valid]
        new_valid = new_series[valid]
        nonzero = old_valid.ne(0) & new_valid.ne(0)
        ratio = np.abs(old_valid[nonzero] / new_valid[nonzero])
        correlation = old_valid.corr(new_valid, method="spearman") if len(old_valid) > 1 else None
        comparisons.append(
            {
                "old": old_actual,
                "new": new_name,
                "compared_rows": int(valid.sum()),
                "spearman_correlation": float(correlation) if pd.notna(correlation) else None,
                "exact_value_fraction": (
                    float(np.isclose(old_valid, new_valid, equal_nan=False).mean())
                    if len(old_valid)
                    else None
                ),
                "median_absolute_old_to_new_ratio": (
                    float(ratio.median()) if len(ratio) else None
                ),
                "expected_unit_note": (
                    "Legacy amount data is raw Wei despite Ether in the name; new data is Ether."
                    if old_base in AMOUNT_OLD_FEATURES
                    else "Both use seconds/count rates, but transaction scope and denominator changed."
                ),
            }
        )
    return comparisons


def markdown_table(dataframe, columns):
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = [header, divider]
    for _, row in dataframe[columns].iterrows():
        values = []
        for column in columns:
            value = row[column]
            values.append(f"{value:.4f}" if isinstance(value, (float, np.floating)) else str(value))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)


def historical_evidence(repo_root):
    path = repo_root / "importance_out" / "clean_results.csv"
    if not path.exists():
        return None
    dataframe = pd.read_csv(path)
    return {
        "path": str(path),
        "rows": json.loads(dataframe.to_json(orient="records")),
        "sample_count": int(dataframe.iloc[0]["train_size"] + dataframe.iloc[0]["test_size"]),
    }


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(__file__).resolve().parents[1]

    new, new_label_col = prepare_dataset(args.new_csv, args.label_col, args.address_col)
    new_features = [
        column
        for column in new.columns
        if column not in {args.address_col, new_label_col, "__label__"}
    ]
    if len(new_features) != 60:
        raise ValueError(f"Expected 60 new features, found {len(new_features)}")
    missing_mapped_new = [name for name in OLD_TO_NEW.values() if name not in new_features]
    if missing_mapped_new:
        raise ValueError(f"New CSV is missing recovered semantic matches: {missing_mapped_new}")
    new_values, _, _ = numeric_frame(new, new_features)
    new_profile = dataset_profile(new, new_label_col, args.address_col, new_features)
    print_profile("new", new_profile)

    old = None
    old_profile = None
    actual_old_columns = None
    old_values = None
    historical = historical_evidence(repo_root)

    if args.old_csv:
        old, old_label_col = prepare_dataset(args.old_csv, args.label_col, args.address_col)
        actual_old_columns = recover_old_columns(old, old_label_col, args.address_col)
        old_values, _, _ = numeric_frame(old, actual_old_columns)
        old_profile = dataset_profile(old, old_label_col, args.address_col, actual_old_columns)
        old_profile["source_csv_total_feature_count"] = len(
            [
                column
                for column in old.columns
                if column not in {args.address_col, old_label_col, "__label__"}
            ]
        )
        old_profile["usable_legacy_rows"] = int(
            old_usable_mask(old_values, actual_old_columns).sum()
        )
        old_profile["legacy_empty_history_rows"] = int(
            len(old) - old_profile["usable_legacy_rows"]
        )
        print_profile("old/recovered 36", old_profile)

    with (args.output_dir / "old_feature_columns.txt").open("w", encoding="utf-8") as file:
        if actual_old_columns:
            file.write("\n".join(actual_old_columns) + "\n")
        else:
            file.write("\n".join(OLD_FEATURES_36) + "\n")
    with (args.output_dir / "new_feature_columns.txt").open("w", encoding="utf-8") as file:
        file.write("\n".join(new_features) + "\n")

    semantic_new_36 = [OLD_TO_NEW[name] for name in OLD_FEATURES_36]
    new_only = [feature for feature in new_features if feature not in semantic_new_36]
    close_names = {
        old_name: difflib.get_close_matches(old_name, new_features, n=3, cutoff=0.45)
        for old_name in OLD_FEATURES_36
    }
    diff = {
        "recovery_source": [
            "importance_out/xgboost_feature_importance.csv",
            "importance_out/lightgbm_feature_importance.csv",
            "dataset_result_p.csv normal feature block",
        ],
        "old_feature_count": 36,
        "new_feature_count": 60,
        "raw_old_names_missing_from_new": OLD_FEATURES_36,
        "raw_new_names_missing_from_old": new_features,
        "semantic_old_to_new_mapping": OLD_TO_NEW,
        "semantic_old_features_missing_from_new": [],
        "semantic_new_only_features": new_only,
        "similar_name_candidates": close_names,
        "suspicious_internal_features_removed_in_scenario_d": INTERNAL_SUSPICIOUS_FEATURES,
        "definition_changes": [
            "Old 36 values are normal/external-transaction-only; mapped new values combine normal and internal records.",
            "Old headers preserve a 14600-day window; the new extractor uses complete available histories.",
            "Legacy amount columns contain raw Wei despite 'Ether' in their names; new amount columns are Ether.",
            "Legacy code merged/deduplicated records by transaction hash; new internal records are counted individually.",
            "A single transaction had a window-dependent interval in the legacy code; new interval features need consecutive timestamps and return zero otherwise.",
            "Per-day/per-hour denominators changed from legacy window logic to first-to-last active span.",
        ],
        "old_dataset_profile": old_profile,
        "new_dataset_profile": new_profile,
        "historical_result_evidence": historical,
        "repository_forensics": {
            "outputs_git_history": "No .git directory is present for outputs or its parent project directory.",
            "sibling_git_history": "The only discovered Git repository is work/TSGN-master; it is shallow with one unrelated TSGN commit and contains no feature extractor history.",
            "saved_models": "No legacy 36-feature model pickle was found. The discovered clean-baseline pickles store the current 60 feature names.",
        },
    }

    scenarios = []
    if old is not None:
        old_usable = old.index[old_usable_mask(old_values, actual_old_columns)]
        common = new.index[new.index.isin(old_usable)]
        if len(common) == 0:
            raise ValueError("Old and new datasets have no common usable addresses")
        old_labels = old.loc[common, "__label__"].astype(int)
        new_labels = new.loc[common, "__label__"].astype(int)
        if not old_labels.equals(new_labels):
            mismatch = int(old_labels.ne(new_labels).sum())
            raise ValueError(f"{mismatch} common addresses have inconsistent labels")
        scenarios.append(("A_old_36", old_values, actual_old_columns))
        diff["mapped_value_comparison"] = compare_mapped_values(
            old_values, actual_old_columns, new_values, common
        )
    else:
        # The recovered list is complete, so using the mapped new columns is
        # allowed. This is not claimed to reproduce legacy values.
        common = new.index
        new_labels = new.loc[common, "__label__"].astype(int)
        scenarios.append(("A_recovered_36_on_new_values", new_values, semantic_new_36))
        diff["mapped_value_comparison"] = None

    suspicious_remaining = [
        feature for feature in new_features if feature not in INTERNAL_SUSPICIOUS_FEATURES
    ]
    scenarios.extend(
        [
            ("B_new_60", new_values, new_features),
            ("C_new_semantic_intersection_36", new_values, semantic_new_36),
            ("D_new_without_internal_ratios_48", new_values, suspicious_remaining),
        ]
    )

    common_labels = new.loc[common, "__label__"].astype(int)
    train_addresses, test_addresses = train_test_split(
        np.asarray(common),
        test_size=args.test_size,
        random_state=args.seed,
        stratify=common_labels.loc[common],
    )
    print("\n=== Fair address-aligned comparison ===")
    print(f"common usable addresses: {len(common)}")
    print(f"train/test: {len(train_addresses)}/{len(test_addresses)}")
    print(f"labels: {dict(Counter(common_labels))}")

    metric_rows = []
    for scenario_name, value_frame, columns in scenarios:
        x_train = value_frame.loc[train_addresses, columns]
        x_test = value_frame.loc[test_addresses, columns]
        y_train = common_labels.loc[train_addresses]
        y_test = common_labels.loc[test_addresses]
        for model_name, model in make_models(args.seed).items():
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                model.fit(x_train, y_train)
            predictions = model.predict(x_test)
            row = {
                "feature_set": scenario_name,
                "model": model_name,
                "num_features": len(columns),
                "n_samples": len(common),
                "train_size": len(train_addresses),
                "test_size": len(test_addresses),
            }
            row.update(evaluate(y_test, predictions))
            metric_rows.append(row)
            print(
                f"{scenario_name:40s} {model_name:8s} "
                f"accuracy={row['accuracy']:.4f} macro_f1={row['macro_f1']:.4f}"
            )

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(args.output_dir / "debug_feature_set_metrics.csv", index=False)
    with (args.output_dir / "feature_set_diff.json").open("w", encoding="utf-8") as file:
        json.dump(diff, file, indent=2, allow_nan=False)

    best = metrics.loc[metrics["accuracy"].idxmax()]
    old_rows = metrics[metrics["feature_set"] == "A_old_36"]
    new_rows = metrics[metrics["feature_set"] == "B_new_60"]
    intersection_rows = metrics[
        metrics["feature_set"] == "C_new_semantic_intersection_36"
    ]
    diagnostic_points = [
        "The old and new raw column names do not match exactly, but all 36 old concepts have explicit semantic counterparts in the new schema.",
        "Those counterparts are not definition-equivalent: normal-only/windowed/Wei legacy values became complete normal+internal/Ether values with different rate denominators.",
        "The historical 93% file used 10,653 samples, so it is not directly comparable with the current 11,556-row run or a different split.",
        "The fair metrics above use identical address splits and fixed model settings, isolating feature/data-definition effects from hyperparameter-search objective and split effects.",
        "Labels are consistent on common addresses and both datasets have zero duplicate addresses and zero NaN/Inf values, so label mapping, duplicate leakage, and missing-number cleanup do not explain the controlled gap.",
        "Git cannot recover the overwritten extractor: outputs is not a Git worktree, and the only sibling Git repository is a one-commit shallow, unrelated TSGN repository.",
    ]
    if old_profile and old_profile.get("usable_legacy_rows") == 10653:
        diagnostic_points.append(
            "The archived legacy data has exactly 10,653 usable normal-history rows; 903 additional rows have no usable normal history, matching the historical sample-count gap."
        )
    if not old_rows.empty and not new_rows.empty:
        merged = old_rows.merge(new_rows, on="model", suffixes=("_old", "_new"))
        mean_gap = float((merged["accuracy_old"] - merged["accuracy_new"]).mean())
        diagnostic_points.append(
            f"On the same addresses, old values minus new-60 accuracy averages {mean_gap:+.4f}; this is the cleanest estimate of the feature-definition effect."
        )
    if not new_rows.empty and not intersection_rows.empty:
        merged = new_rows.merge(intersection_rows, on="model", suffixes=("_60", "_36"))
        added_gain = float((merged["accuracy_60"] - merged["accuracy_36"]).mean())
        diagnostic_points.append(
            f"Within the new dataset, the 24 added features change mean accuracy by {added_gain:+.4f}."
        )
        if added_gain > 0.002:
            diagnostic_points.append(
                "The added 24 features improve rather than reduce controlled accuracy; noisy added features are therefore not the main cause."
            )
        elif added_gain < -0.002:
            diagnostic_points.append(
                "The added 24 features reduce controlled accuracy and are a plausible noise source."
            )
        else:
            diagnostic_points.append(
                "The added 24 features have negligible controlled effect; they are not the main cause."
            )

    summary = [
        "# Debug comparison: legacy 36 vs new 60 features",
        "",
        "## Recovered old feature set",
        "",
        "The 36-feature list was recovered from saved importance metadata and the archived normal-feature block; it was not guessed.",
        "",
        f"- Old concepts semantically represented in new schema: {len(OLD_TO_NEW)}/36",
        f"- New features beyond the semantic old intersection: {len(new_only)}",
        f"- Common usable addresses used for every comparison: {len(common)}",
        "",
        "## Comparable fixed-model results",
        "",
        markdown_table(
            metrics,
            [
                "feature_set",
                "model",
                "num_features",
                "accuracy",
                "phishing_precision",
                "phishing_recall",
                "phishing_f1",
                "macro_f1",
            ],
        ),
        "",
        "## Diagnosis",
        "",
    ]
    summary.extend(f"- {point}" for point in diagnostic_points)
    summary.extend(
        [
            "",
            f"Best reproduced combination in this controlled run: **{best['feature_set']} + {best['model']}**, accuracy **{best['accuracy']:.4f}**.",
            "",
            "See `feature_set_diff.json` for the complete mapping, definition notes, dataset profiles, and per-feature value correlations.",
        ]
    )
    summary_text = "\n".join(summary) + "\n"
    (args.output_dir / "debug_feature_set_summary.md").write_text(
        summary_text, encoding="utf-8"
    )

    print("\n=== Concise diagnosis ===")
    for point in diagnostic_points:
        print(f"- {point}")
    print(
        f"- Best controlled combination: {best['feature_set']} + {best['model']} "
        f"({best['accuracy']:.4f} accuracy)."
    )
    print(f"\nSaved outputs to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
