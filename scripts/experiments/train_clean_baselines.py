#!/usr/bin/env python3
# KamiPan Lab 2026
"""Train leakage-safe baselines on the 132-feature Ethereum account schema."""

import argparse
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)


FEATURE_COUNT = 132
BASE_FEATURE_COUNT_PER_SCOPE = 36
RATIO_FEATURE_COUNT = 24
SCOPE_NAMES = ("normal", "internal", "all")
POSITIVE_LABEL = 1
METRIC_COLUMNS = [
    "model",
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "phishing_precision",
    "phishing_recall",
    "phishing_f1",
    "benign_precision",
    "benign_recall",
    "benign_f1",
    "roc_auc",
    "best_cv_macro_f1",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Tune XGBoost and LightGBM on the 132-feature account schema using "
            "only a stratified training split, "
            "then evaluate once on a held-out clean test split."
        )
    )
    parser.add_argument("--input_csv", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--test_size", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--search_type",
        choices=("random", "grid"),
        default="random",
    )
    parser.add_argument(
        "--n_iter",
        type=int,
        default=50,
        help="Number of candidates per model for randomized search.",
    )
    parser.add_argument(
        "--cv_folds",
        type=int,
        default=5,
        help="Number of stratified folds used within the training split.",
    )
    parser.add_argument(
        "--n_jobs",
        type=int,
        default=-1,
        help="Parallel cross-validation jobs; estimators use one thread per job.",
    )
    parser.add_argument(
        "--verbose",
        type=int,
        default=1,
        help="SearchCV verbosity level.",
    )
    args = parser.parse_args()

    if not 0 < args.test_size < 1:
        parser.error("--test_size must be between 0 and 1")
    if args.n_iter < 1:
        parser.error("--n_iter must be at least 1")
    if args.cv_folds < 2:
        parser.error("--cv_folds must be at least 2")
    return args


def normalize_binary_labels(series):
    """Accept the documented 0/1 labels and the repository's text labels."""
    mapping = {
        "0": 0,
        "0.0": 0,
        "benign": 0,
        "negative": 0,
        "1": 1,
        "1.0": 1,
        "phishing": 1,
        "malicious": 1,
        "positive": 1,
    }
    normalized = []
    invalid = []
    for value in series:
        key = str(value).strip().lower()
        if key not in mapping:
            invalid.append(value)
            normalized.append(None)
        else:
            normalized.append(mapping[key])
    if invalid:
        examples = sorted({str(value) for value in invalid})[:10]
        raise ValueError(f"Unsupported label values: {examples}")
    return pd.Series(normalized, index=series.index, dtype=np.int8)


def validate_feature_schema(feature_names):
    """Validate 36 normal + 36 internal + 36 all + 24 ratio columns."""
    expected_scoped_count = BASE_FEATURE_COUNT_PER_SCOPE * len(SCOPE_NAMES)
    if len(feature_names) != FEATURE_COUNT:
        raise ValueError(
            f"Expected exactly {FEATURE_COUNT} feature columns, found {len(feature_names)}"
        )

    scoped_groups = {}
    for index, scope in enumerate(SCOPE_NAMES):
        start = index * BASE_FEATURE_COUNT_PER_SCOPE
        stop = start + BASE_FEATURE_COUNT_PER_SCOPE
        columns = feature_names[start:stop]
        suffix = f"_{scope}"
        invalid = [column for column in columns if not column.endswith(suffix)]
        if invalid:
            raise ValueError(
                f"Expected columns {start + 1}-{stop} to use the {suffix} suffix; "
                f"invalid examples: {invalid[:5]}"
            )
        scoped_groups[scope] = [column[: -len(suffix)] for column in columns]

    if not (
        scoped_groups["normal"]
        == scoped_groups["internal"]
        == scoped_groups["all"]
    ):
        raise ValueError("The normal, internal, and all scopes must contain the same 36 base features")

    ratio_columns = feature_names[expected_scoped_count:]
    if len(ratio_columns) != RATIO_FEATURE_COUNT:
        raise ValueError(
            f"Expected {RATIO_FEATURE_COUNT} cross-type ratio columns, found {len(ratio_columns)}"
        )
    invalid_ratios = [
        column for column in ratio_columns if not column.startswith("proportion_of_")
    ]
    if invalid_ratios:
        raise ValueError(
            f"Cross-type columns must be ratio features; invalid examples: {invalid_ratios[:5]}"
        )


def load_dataset(path):
    """Load and validate address, label, and the exact 132-feature structure."""
    dataframe = pd.read_csv(path)
    dataframe.columns = [str(column).strip() for column in dataframe.columns]
    if dataframe.columns.duplicated().any():
        duplicates = dataframe.columns[dataframe.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate CSV columns: {duplicates}")
    if "address" not in dataframe.columns or "label" not in dataframe.columns:
        raise ValueError("Input CSV must contain address and label columns")

    feature_names = [
        column for column in dataframe.columns if column not in {"address", "label"}
    ]
    validate_feature_schema(feature_names)
    if not dataframe["address"].notna().all():
        raise ValueError("Address column contains missing values")

    addresses = dataframe["address"].astype(str).str.strip().str.lower()
    if addresses.duplicated().any():
        count = int(addresses.duplicated().sum())
        raise ValueError(
            f"Found {count} duplicate addresses; remove duplicates to prevent split leakage"
        )

    labels = normalize_binary_labels(dataframe["label"])
    if labels.nunique() != 2:
        raise ValueError("Both benign label 0 and phishing label 1 are required")

    # This replacement is row-local/stateless, so it does not learn anything
    # from the held-out test set and cannot leak test-distribution information.
    features = dataframe[feature_names].apply(pd.to_numeric, errors="coerce")
    invalid_count = int(features.isna().sum().sum())
    infinite_count = int(np.isinf(features.to_numpy(dtype=float)).sum())
    features = features.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(float)

    return addresses, labels, features, feature_names, invalid_count, infinite_count


def xgboost_random_space():
    return {
        "n_estimators": [200, 400, 600, 800, 1000],
        "max_depth": [3, 4, 5, 6, 8, 10],
        "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
        "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
        "min_child_weight": [1, 3, 5, 7, 10],
        "gamma": [0.0, 0.05, 0.1, 0.2, 0.5, 1.0],
        "reg_alpha": [0.0, 0.001, 0.01, 0.1, 0.5, 1.0],
        "reg_lambda": [0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
    }


def lightgbm_random_space():
    return {
        "n_estimators": [200, 400, 600, 800, 1000],
        "num_leaves": [15, 31, 63, 127, 255],
        "max_depth": [-1, 4, 6, 8, 10, 12],
        "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
        "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
        "min_child_samples": [5, 10, 20, 30, 50, 100],
        "reg_alpha": [0.0, 0.001, 0.01, 0.1, 0.5, 1.0],
        "reg_lambda": [0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
    }


def singleton_grids(profiles):
    """Convert curated full configurations into GridSearchCV parameter grids."""
    return [{name: [value] for name, value in profile.items()} for profile in profiles]


def xgboost_grid_space():
    # Curated candidates avoid an impractically large Cartesian product while
    # still varying every requested hyperparameter.
    profiles = [
        (400, 3, 0.10, 0.8, 0.8, 1, 0.00, 0.00, 1.0),
        (600, 4, 0.05, 0.9, 0.9, 3, 0.05, 0.01, 1.0),
        (800, 5, 0.03, 0.8, 1.0, 5, 0.10, 0.10, 2.0),
        (400, 6, 0.10, 1.0, 0.8, 3, 0.20, 0.00, 5.0),
        (600, 8, 0.05, 0.7, 0.7, 7, 0.50, 0.50, 5.0),
        (1000, 3, 0.01, 0.9, 1.0, 1, 0.00, 0.10, 0.5),
        (800, 4, 0.03, 1.0, 0.9, 10, 0.10, 1.00, 10.0),
        (200, 5, 0.20, 0.6, 0.6, 5, 1.00, 0.01, 2.0),
        (600, 6, 0.05, 0.8, 0.8, 1, 0.05, 0.50, 0.1),
        (1000, 4, 0.03, 0.7, 0.9, 3, 0.20, 0.10, 5.0),
    ]
    names = (
        "n_estimators",
        "max_depth",
        "learning_rate",
        "subsample",
        "colsample_bytree",
        "min_child_weight",
        "gamma",
        "reg_alpha",
        "reg_lambda",
    )
    return singleton_grids([dict(zip(names, profile)) for profile in profiles])


def lightgbm_grid_space():
    profiles = [
        (400, 31, -1, 0.10, 0.8, 0.8, 20, 0.00, 1.0),
        (600, 63, 8, 0.05, 0.9, 0.9, 20, 0.01, 1.0),
        (800, 127, 10, 0.03, 0.8, 1.0, 30, 0.10, 2.0),
        (400, 63, 6, 0.10, 1.0, 0.8, 10, 0.00, 5.0),
        (600, 255, 12, 0.05, 0.7, 0.7, 50, 0.50, 5.0),
        (1000, 31, -1, 0.01, 0.9, 1.0, 5, 0.10, 0.5),
        (800, 15, 4, 0.03, 1.0, 0.9, 100, 1.00, 10.0),
        (200, 127, 8, 0.20, 0.6, 0.6, 30, 0.01, 2.0),
        (600, 63, 10, 0.05, 0.8, 0.8, 5, 0.50, 0.1),
        (1000, 31, 6, 0.03, 0.7, 0.9, 20, 0.10, 5.0),
    ]
    names = (
        "n_estimators",
        "num_leaves",
        "max_depth",
        "learning_rate",
        "subsample",
        "colsample_bytree",
        "min_child_samples",
        "reg_alpha",
        "reg_lambda",
    )
    return singleton_grids([dict(zip(names, profile)) for profile in profiles])


def make_estimators(seed):
    try:
        from lightgbm import LGBMClassifier
        from xgboost import XGBClassifier
    except ImportError as error:
        raise RuntimeError(
            "This experiment requires xgboost and lightgbm to be installed"
        ) from error

    return {
        "xgboost": XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=seed,
            n_jobs=1,
            verbosity=0,
        ),
        "lightgbm": LGBMClassifier(
            objective="binary",
            random_state=seed,
            n_jobs=1,
            subsample_freq=1,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        ),
    }


def make_search(model_name, estimator, args, cv):
    if model_name == "xgboost":
        random_space = xgboost_random_space()
        grid_space = xgboost_grid_space()
    else:
        random_space = lightgbm_random_space()
        grid_space = lightgbm_grid_space()

    common = {
        "estimator": estimator,
        "scoring": "f1_macro",
        "cv": cv,
        "refit": True,
        "n_jobs": args.n_jobs,
        "verbose": args.verbose,
        "return_train_score": False,
        "error_score": "raise",
    }
    if args.search_type == "random":
        return RandomizedSearchCV(
            param_distributions=random_space,
            n_iter=args.n_iter,
            random_state=args.seed,
            **common,
        )
    return GridSearchCV(param_grid=grid_space, **common)


def class_distribution(labels):
    counts = pd.Series(labels).value_counts().reindex([0, 1], fill_value=0)
    return {"benign_0": int(counts[0]), "phishing_1": int(counts[1])}


def positive_probabilities(estimator, features):
    if not hasattr(estimator, "predict_proba"):
        return np.full(len(features), np.nan)
    probabilities = estimator.predict_proba(features)
    positive_index = list(estimator.classes_).index(POSITIVE_LABEL)
    return probabilities[:, positive_index]


def evaluate_model(model_name, estimator, features, labels, best_cv_score):
    predictions = estimator.predict(features).astype(int)
    probabilities = positive_probabilities(estimator, features)

    macro_precision, macro_recall, _, _ = precision_recall_fscore_support(
        labels,
        predictions,
        average="macro",
        zero_division=0,
    )
    class_precision, class_recall, class_f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        labels=[0, 1],
        zero_division=0,
    )
    macro_f1 = f1_score(labels, predictions, average="macro", zero_division=0)
    roc_auc = (
        roc_auc_score(labels, probabilities)
        if np.isfinite(probabilities).all() and len(np.unique(labels)) == 2
        else np.nan
    )

    metrics = {
        "model": model_name,
        "accuracy": accuracy_score(labels, predictions),
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "phishing_precision": class_precision[1],
        "phishing_recall": class_recall[1],
        "phishing_f1": class_f1[1],
        "benign_precision": class_precision[0],
        "benign_recall": class_recall[0],
        "benign_f1": class_f1[0],
        "roc_auc": roc_auc,
        "best_cv_macro_f1": best_cv_score,
    }
    matrix = confusion_matrix(labels, predictions, labels=[0, 1]).tolist()
    report_dict = classification_report(
        labels,
        predictions,
        labels=[0, 1],
        target_names=["benign", "phishing"],
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        labels,
        predictions,
        labels=[0, 1],
        target_names=["benign", "phishing"],
        zero_division=0,
    )
    return metrics, predictions, probabilities, matrix, report_dict, report_text


def json_value(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    addresses, labels, features, feature_names, invalid_count, infinite_count = load_dataset(
        args.input_csv
    )
    indices = np.arange(len(labels))
    train_indices, test_indices = train_test_split(
        indices,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=labels,
    )
    x_train = features.iloc[train_indices].reset_index(drop=True)
    y_train = labels.iloc[train_indices].reset_index(drop=True)
    x_test = features.iloc[test_indices].reset_index(drop=True)
    y_test = labels.iloc[test_indices].reset_index(drop=True)
    test_addresses = addresses.iloc[test_indices].reset_index(drop=True)

    if int(y_train.value_counts().min()) < args.cv_folds:
        raise ValueError("Each training class must have at least --cv_folds samples")

    print("\n=== Clean baseline dataset ===")
    print(f"Input: {args.input_csv}")
    print(f"Samples: {len(labels)}")
    print(f"Train samples: {len(train_indices)} | {class_distribution(y_train)}")
    print(f"Test samples:  {len(test_indices)} | {class_distribution(y_test)}")
    print(f"NaN/non-numeric values replaced with 0: {invalid_count}")
    print(f"Infinite values replaced with 0: {infinite_count}")
    print(f"Selected feature count: {len(feature_names)}")
    print("Feature structure: 36 normal + 36 internal + 36 all + 24 cross-type ratios")
    for index, name in enumerate(feature_names, start=1):
        print(f"  {index:02d}. {name}")

    (args.output_dir / "feature_columns.txt").write_text(
        "\n".join(feature_names) + "\n", encoding="utf-8"
    )

    cv = StratifiedKFold(
        n_splits=args.cv_folds,
        shuffle=True,
        random_state=args.seed,
    )
    estimators = make_estimators(args.seed)
    searches = {}

    # Crucially, both searches see only x_train/y_train. The held-out test set
    # is untouched until all hyperparameter selection has finished.
    for model_name, estimator in estimators.items():
        print(f"\n=== Tuning {model_name} on training data only ===")
        search = make_search(model_name, estimator, args, cv)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module="xgboost")
            warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")
            search.fit(x_train, y_train)
        searches[model_name] = search
        print(f"Best CV macro-F1: {search.best_score_:.6f}")
        print(f"Best parameters: {search.best_params_}")

    metric_rows = []
    matrices = {"labels": [0, 1], "label_names": ["benign", "phishing"]}
    reports = {}
    prediction_table = pd.DataFrame(
        {"address": test_addresses, "true_label": y_test.astype(int)}
    )
    best_params = {}

    # The test split is used here, once, for final reporting after tuning.
    for model_name, search in searches.items():
        estimator = search.best_estimator_
        metrics, predictions, probabilities, matrix, report, report_text = evaluate_model(
            model_name,
            estimator,
            x_test,
            y_test,
            search.best_score_,
        )
        metric_rows.append(metrics)
        matrices[model_name] = matrix
        reports[model_name] = report
        prediction_table[f"{model_name}_pred"] = predictions
        prediction_table[f"{model_name}_prob"] = probabilities
        best_params[model_name] = {
            "best_cv_macro_f1": search.best_score_,
            "parameters": search.best_params_,
        }
        joblib.dump(
            estimator,
            args.output_dir / f"{model_name}_best_model.pkl",
        )
        print(f"\n=== Held-out test report: {model_name} ===")
        print(report_text)

    metrics_table = pd.DataFrame(metric_rows, columns=METRIC_COLUMNS)
    metrics_table.to_csv(args.output_dir / "clean_detection_metrics.csv", index=False)
    prediction_table.to_csv(args.output_dir / "test_predictions.csv", index=False)
    with (args.output_dir / "best_params.json").open("w", encoding="utf-8") as file:
        json.dump(best_params, file, indent=2, default=json_value)
    with (args.output_dir / "confusion_matrices.json").open("w", encoding="utf-8") as file:
        json.dump(matrices, file, indent=2)
    with (args.output_dir / "classification_reports.json").open("w", encoding="utf-8") as file:
        json.dump(reports, file, indent=2, default=json_value)

    print("\n=== Section 5.1 clean detection summary ===")
    print(metrics_table.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"\nSaved results to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
