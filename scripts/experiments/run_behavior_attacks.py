#!/usr/bin/env python3
# KamiPan Lab 2026
"""Section 5.3 action-constrained behavior-level evasion attacks.

The script appends feasible synthetic normal transactions to in-memory raw
histories, recomputes all 132 features with the existing extractor, and then
evaluates the saved clean models. Historical transactions are never edited.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import tempfile
import warnings
from collections import Counter, defaultdict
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


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for import_path in (SCRIPT_DIR, REPO_ROOT):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from analyze_feature_importance import resolve_split_addresses  # noqa: E402
from extract_features import (  # noqa: E402
    FEATURE_COLUMNS_132,
    _prepare_transactions,
    _transaction_rows,
    extract_account_features,
    read_transactions_from_file,
)
from train_clean_baselines import load_dataset  # noqa: E402


ALLOWED_MODELS = ("xgboost", "lightgbm")
ALLOWED_OPERATORS = (
    "incoming",
    "outgoing",
    "diversification",
    "value",
    "combined",
)
ALLOWED_COMBINED_ALLOCATIONS = (
    "equal",
    "shap_guided",
    "effectiveness_guided",
)
OPERATOR_CODES = {
    "incoming": "O1",
    "outgoing": "O2",
    "diversification": "O3",
    "value": "O4",
    "combined": "O1+O2+O3+O4",
}
VALUE_MODE_NAMES = ("small", "median", "quantile", "large", "split")
MODEL_FILES = {
    "xgboost": "xgboost_best_model.pkl",
    "lightgbm": "lightgbm_best_model.pkl",
}
GENERATED_TX_COLUMNS = [
    "address",
    "model",
    "operator",
    "strategy",
    "budget",
    "combined_allocation",
    "allocated_incoming_budget",
    "allocated_outgoing_budget",
    "allocated_diversification_budget",
    "allocated_value_budget",
    "synthetic_tx_id",
    "from_address",
    "to_address",
    "timestamp",
    "time_mode",
    "original_observation_timestamp",
    "latest_original_tx_timestamp",
    "attack_start_timestamp",
    "sampled_delta_seconds",
    "generated_timestamp",
    "value",
    "tx_type",
    "status",
    "applied_component",
    "value_mode",
]
ATTACK_RESULT_COLUMNS = [
    "model",
    "operator",
    "strategy",
    "budget",
    "requested_budget",
    "time_mode",
    "combined_allocation",
    "allocated_incoming_budget",
    "allocated_outgoing_budget",
    "allocated_diversification_budget",
    "allocated_value_budget",
    "address",
    "true_label",
    "clean_pred",
    "adv_pred",
    "clean_phishing_prob",
    "adv_phishing_prob",
    "success",
    "added_tx_count",
    "actual_added_tx_count",
    "auxiliary_address_count",
    "total_incoming_value",
    "total_incoming_value_eth",
    "total_outgoing_value",
    "total_outgoing_value_eth",
    "total_transferred_value",
    "total_transferred_value_eth",
    "attack_start_timestamp",
    "first_generated_timestamp",
    "last_generated_timestamp",
    "attack_time_span_seconds",
    "avg_sampled_delta_seconds",
    "median_sampled_delta_seconds",
    "l0_feature_delta",
    "l1_feature_delta",
    "l2_feature_delta",
    # Extended feasibility/cost fields required by the experimental protocol.
    "incoming_generated_tx_count",
    "outgoing_generated_tx_count",
    "median_generated_tx_value",
    "max_generated_tx_value",
    "min_generated_tx_value",
    "number_of_changed_features",
    "one_way_constraint_violations",
    "extraction_success",
    "evaluation_success",
    "outgoing_value_warning",
    "allocation_mode",
    "value_mode_small_count",
    "value_mode_median_count",
    "value_mode_quantile_count",
    "value_mode_large_count",
    "value_mode_split_count",
]
ATTACK_SUMMARY_COLUMNS = [
    "model",
    "operator",
    "strategy",
    "budget",
    "allocation_mode",
    "combined_allocation",
    "allocated_incoming_budget",
    "allocated_outgoing_budget",
    "allocated_diversification_budget",
    "allocated_value_budget",
    "test_phishing_targets",
    "eligible_targets",
    "successful_attacks",
    "avg_actual_added_tx_count",
    "median_actual_added_tx_count",
    "conditional_ASR",
    "global_ASR",
    # Backward-compatible alias for conditional_ASR.
    "ASR",
    "adv_phishing_recall",
    # Backward-compatible alias. On this phishing-only eligible subset it is
    # identical to adversarial phishing recall, not overall test accuracy.
    "adv_accuracy",
    "avg_clean_phishing_prob",
    "avg_adv_phishing_prob",
    "avg_prob_drop",
    "clean_accuracy_on_eligible_targets",
    "value_mode_small_count",
    "value_mode_median_count",
    "value_mode_quantile_count",
    "value_mode_large_count",
    "value_mode_split_count",
]
COST_SUMMARY_COLUMNS = [
    "model",
    "operator",
    "strategy",
    "budget",
    "combined_allocation",
    "allocated_incoming_budget",
    "allocated_outgoing_budget",
    "allocated_diversification_budget",
    "allocated_value_budget",
    "avg_added_tx",
    "median_added_tx",
    "avg_aux_addresses",
    "median_aux_addresses",
    "avg_total_transferred_value",
    "median_total_transferred_value",
    "avg_total_transferred_eth",
    "median_total_transferred_eth",
    "avg_attack_time_span_seconds",
    "median_attack_time_span_seconds",
    "avg_changed_features",
    "median_changed_features",
]


def parse_csv_choices(value, allowed, option_name):
    choices = [item.strip().lower() for item in str(value).split(",") if item.strip()]
    if not choices:
        raise argparse.ArgumentTypeError(f"{option_name} cannot be empty")
    invalid = sorted(set(choices) - set(allowed))
    if invalid:
        raise argparse.ArgumentTypeError(
            f"Invalid {option_name}: {invalid}; allowed={list(allowed)}"
        )
    return list(dict.fromkeys(choices))


def parse_budgets(value):
    try:
        budgets = [int(item.strip()) for item in str(value).split(",") if item.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError("--budgets must contain integers") from error
    if not budgets or any(budget < 1 for budget in budgets):
        raise argparse.ArgumentTypeError("--budgets must contain positive integers")
    return sorted(set(budgets))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_csv", type=Path, required=True)
    parser.add_argument("--raw_tx_path", type=Path, required=True)
    parser.add_argument("--model_dir", type=Path, required=True)
    parser.add_argument("--split_dir", type=Path, required=True)
    parser.add_argument("--shap_csv", type=Path)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--models", default="xgboost,lightgbm")
    parser.add_argument(
        "--operators", default="incoming,outgoing,diversification,value,combined"
    )
    parser.add_argument(
        "--strategy",
        choices=("fixed", "benign_sampling", "shap_guided"),
        default="benign_sampling",
    )
    parser.add_argument(
        "--time_mode",
        choices=("append_after_observation", "fixed_interval"),
        default="append_after_observation",
        help=(
            "append_after_observation samples positive inter-arrival times from "
            "benign training histories; fixed_interval uses 3600 seconds. Both "
            "modes append strictly after the original observation/history."
        ),
    )
    parser.add_argument(
        "--combined_allocation",
        default="effectiveness_guided",
        help=(
            "Comma-separated combined-attack allocation modes: equal, "
            "shap_guided, effectiveness_guided. Default: effectiveness_guided."
        ),
    )
    parser.add_argument("--budgets", default="1,5,10,20,50,100")
    parser.add_argument("--max_aux_addresses", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_targets", type=int)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument(
        "--force_full_budget",
        action="store_true",
        help=(
            "Force benign_sampling to generate exactly the requested maximum "
            "budget while still sampling intervals, values, and auxiliary-address "
            "behavior from benign training distributions."
        ),
    )
    parser.add_argument(
        "--balance_warning_mode",
        choices=("available_proxy", "received", "disabled"),
        default="available_proxy",
        help=(
            "Warn when generated outgoing Wei exceeds observed received Wei or "
            "the received-minus-sent balance proxy."
        ),
    )
    args = parser.parse_args()
    try:
        args.models = parse_csv_choices(args.models, ALLOWED_MODELS, "--models")
        args.operators = parse_csv_choices(
            args.operators, ALLOWED_OPERATORS, "--operators"
        )
        args.combined_allocations = parse_csv_choices(
            args.combined_allocation,
            ALLOWED_COMBINED_ALLOCATIONS,
            "--combined_allocation",
        )
        args.budgets = parse_budgets(args.budgets)
    except argparse.ArgumentTypeError as error:
        parser.error(str(error))
    if args.max_aux_addresses < 1:
        parser.error("--max_aux_addresses must be at least 1")
    if args.max_targets is not None and args.max_targets < 1:
        parser.error("--max_targets must be at least 1")
    if (
        args.strategy == "shap_guided"
        or (
            "combined" in args.operators
            and "shap_guided" in args.combined_allocations
        )
    ) and args.shap_csv is None:
        parser.error(
            "SHAP-guided strategy/allocation requires --shap_csv"
        )
    return args


def resolve_raw_directories(raw_tx_path):
    path = raw_tx_path.resolve()
    if (path / "normal_transactions").is_dir() and (
        path / "internal_transactions"
    ).is_dir():
        return path / "normal_transactions", path / "internal_transactions"
    if path.name == "normal_transactions" and path.is_dir():
        internal = path.parent / "internal_transactions"
        if internal.is_dir():
            return path, internal
    raise FileNotFoundError(
        "--raw_tx_path must contain normal_transactions/ and "
        "internal_transactions/, or point to normal_transactions/ with an "
        "internal_transactions/ sibling"
    )


def stable_rng(seed, *parts):
    payload = "|".join([str(seed), *(str(part) for part in parts)])
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def synthetic_address(seed, target, configuration, index):
    payload = f"aux|{seed}|{target}|{configuration}|{index}"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[-40:]
    address = f"0x{digest}"
    if address.lower() == target.lower():
        digest = hashlib.sha256((payload + "|retry").encode("utf-8")).hexdigest()[-40:]
        address = f"0x{digest}"
    return address


def load_models(model_dir, model_names, feature_names):
    models = {}
    for model_name in model_names:
        path = model_dir / MODEL_FILES[model_name]
        if not path.exists():
            matches = sorted(model_dir.glob(f"*{model_name}*model*.pkl"))
            if len(matches) != 1:
                raise FileNotFoundError(
                    f"Could not resolve {model_name} model in {model_dir}"
                )
            path = matches[0]
        model = joblib.load(path)
        if getattr(model, "n_features_in_", None) != 132:
            raise ValueError(f"{path} does not expect exactly 132 features")
        saved_names = [str(value) for value in getattr(model, "feature_names_in_", [])]
        if saved_names and saved_names != list(feature_names):
            raise ValueError(f"{path} feature order differs from the input dataset")
        models[model_name] = model
        print(f"Loaded {model_name}: {path}")
    return models


def probability_for_phishing(model, features):
    if not hasattr(model, "predict_proba"):
        raise ValueError(f"{type(model).__name__} does not expose predict_proba")
    probabilities = np.asarray(model.predict_proba(features))
    classes = list(getattr(model, "classes_", [0, 1]))
    if 1 not in classes:
        raise ValueError("Model does not contain phishing class label 1")
    return probabilities[:, classes.index(1)]


def load_history(address, normal_dir, internal_dir):
    normal = read_transactions_from_file(address, normal_dir)
    internal = read_transactions_from_file(address, internal_dir)
    return normal, internal


def prepared_history(address, normal_data, internal_data):
    normal = _prepare_transactions(address, normal_data)
    internal = _prepare_transactions(address, internal_data)
    return normal, internal, normal + internal


def infer_observation_timestamp(addresses, features, normal_dir, internal_dir):
    """Recover the extractor's frozen observation time from count-rate features."""
    estimates = []
    sample_count = min(len(addresses), 512)
    for position in range(sample_count):
        address = addresses.iloc[position]
        normal, internal = load_history(address, normal_dir, internal_dir)
        _, _, transactions = prepared_history(address, normal, internal)
        timestamps = [
            transaction["timestamp"]
            for transaction in transactions
            if transaction["timestamp"] is not None
        ]
        count = float(features.iloc[position]["total_number_of_transactions_all"])
        rate = float(
            features.iloc[position]["average_number_of_transactions_per_day_all"]
        )
        if timestamps and count > 0 and rate > 0:
            estimates.append(min(timestamps) + (count / rate) * 86400.0)
    if not estimates:
        raise ValueError("Could not infer the frozen extractor observation timestamp")
    observation_timestamp = int(round(float(np.median(estimates))))
    spread = float(max(estimates) - min(estimates))
    if spread > 2.0:
        raise ValueError(
            f"Inconsistent inferred observation timestamps; spread={spread:.6f}s"
        )
    print(
        f"Inferred extractor observation timestamp: {observation_timestamp} "
        f"from {len(estimates)} accounts (spread={spread:.6g}s)"
    )
    return observation_timestamp


def summarize_pool(values):
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if not len(array):
        return {
            "count": 0,
            "mean": 0.0,
            "median": 0.0,
            "q05": 0.0,
            "q25": 0.0,
            "q75": 0.0,
            "q95": 0.0,
            "min": 0.0,
            "max": 0.0,
        }
    quantiles = np.quantile(array, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {
        "count": int(len(array)),
        "mean": float(np.mean(array)),
        "median": float(quantiles[2]),
        "q05": float(quantiles[0]),
        "q25": float(quantiles[1]),
        "q75": float(quantiles[3]),
        "q95": float(quantiles[4]),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
    }


class BenignBehaviorSampler:
    def __init__(self, pools):
        self.pools = {}
        self.statistics = {}
        for name, values in pools.items():
            array = np.asarray(values, dtype=float)
            array = array[np.isfinite(array)]
            self.pools[name] = array
            self.statistics[name] = summarize_pool(array)

    def robust_sample(self, metric, rng, default, positive=False):
        array = self.pools.get(metric, np.array([], dtype=float))
        if positive:
            array = array[array > 0]
        if not len(array):
            return float(default)
        low, high = np.quantile(array, [0.05, 0.95])
        clipped = array[(array >= low) & (array <= high)]
        if not len(clipped):
            clipped = array
        return float(rng.choice(clipped))

    def statistic(self, metric, key, default):
        return float(self.statistics.get(metric, {}).get(key, default))


def estimate_benign_behavior(
    train_benign_addresses,
    normal_dir,
    observation_timestamp,
):
    """Estimate generator distributions from benign training accounts only."""
    pools = defaultdict(list)
    files_found = 0
    for address in train_benign_addresses:
        file_path = normal_dir / f"{address.lower()}.json"
        if file_path.exists():
            files_found += 1
        normal_data = read_transactions_from_file(address, normal_dir)
        transactions = _prepare_transactions(address, normal_data)
        incoming = [transaction for transaction in transactions if transaction["incoming"]]
        outgoing = [transaction for transaction in transactions if transaction["outgoing"]]
        incoming_timestamps = sorted(
            transaction["timestamp"]
            for transaction in incoming
            if transaction["timestamp"] is not None
        )
        outgoing_timestamps = sorted(
            transaction["timestamp"]
            for transaction in outgoing
            if transaction["timestamp"] is not None
        )
        all_timestamps = sorted(
            transaction["timestamp"]
            for transaction in transactions
            if transaction["timestamp"] is not None
        )
        incoming_values = [float(transaction["amount"]) for transaction in incoming]
        outgoing_values = [float(transaction["amount"]) for transaction in outgoing]

        pools["incoming_transaction_count"].append(len(incoming))
        pools["outgoing_transaction_count"].append(len(outgoing))
        pools["unique_incoming_addresses"].append(
            len({transaction["sender"] for transaction in incoming if transaction["sender"]})
        )
        pools["unique_outgoing_addresses"].append(
            len(
                {
                    transaction["receiver"]
                    for transaction in outgoing
                    if transaction["receiver"]
                }
            )
        )
        pools["incoming_interarrival_seconds"].extend(
            later - earlier
            for earlier, later in zip(incoming_timestamps, incoming_timestamps[1:])
            if later >= earlier
        )
        pools["outgoing_interarrival_seconds"].extend(
            later - earlier
            for earlier, later in zip(outgoing_timestamps, outgoing_timestamps[1:])
            if later >= earlier
        )
        pools["normal_transaction_interarrival_seconds"].extend(
            later - earlier
            for earlier, later in zip(all_timestamps, all_timestamps[1:])
            if later >= earlier
        )
        pools["received_transaction_value_wei"].extend(incoming_values)
        pools["sent_transaction_value_wei"].extend(outgoing_values)
        pools["total_transferred_value_wei"].append(
            sum(incoming_values) + sum(outgoing_values)
        )
        pools["account_activity_span_seconds"].append(
            all_timestamps[-1] - all_timestamps[0] if len(all_timestamps) >= 2 else 0.0
        )

    sampler = BenignBehaviorSampler(pools)
    metadata = {
        "source_split": "train",
        "source_label": "benign (0)",
        "transaction_scope": "normal transactions only",
        "amount_unit": "wei",
        "timestamp_unit": "unix_seconds",
        "observation_timestamp": int(observation_timestamp),
        "benign_training_accounts": int(len(train_benign_addresses)),
        "normal_history_files_found": int(files_found),
        "metrics": sampler.statistics,
    }
    return sampler, metadata


def shap_operator_weights(shap_csv, model_names):
    if shap_csv is None:
        return {model: {operator: 1.0 for operator in ("O1", "O2", "O3", "O4")} for model in model_names}
    dataframe = pd.read_csv(shap_csv)
    required = {
        "model",
        "split",
        "feature",
        "semantic_category",
        "normalized_importance",
    }
    missing = sorted(required - set(dataframe.columns))
    if missing:
        raise ValueError(f"SHAP CSV is missing columns: {missing}")
    result = {}
    for model in model_names:
        selected = dataframe[
            (dataframe["model"] == model) & (dataframe["split"] == "train")
        ]
        if len(selected) != 132:
            raise ValueError(f"Expected 132 train SHAP rows for {model}, found {len(selected)}")
        weights = {operator: 0.0 for operator in ("O1", "O2", "O3", "O4")}
        for _, row in selected.iterrows():
            feature = str(row["feature"])
            category = str(row["semantic_category"])
            importance = float(row["normalized_importance"])
            mapped = []
            if category == "Address interaction":
                mapped = ["O3"]
            elif category in {"Financial amount", "Amount-type ratio"}:
                # Amount statistics and amount ratios are assigned to O4 for
                # combined-budget prioritization; O1/O2 remain responsible for
                # directional activity/count/frequency evidence.
                mapped = ["O4"]
            else:
                if "incoming" in feature:
                    mapped.append("O1")
                if "outgoing" in feature:
                    mapped.append("O2")
                if not mapped:
                    mapped = ["O1", "O2"]
            mapped = list(dict.fromkeys(mapped))
            for operator in mapped:
                weights[operator] += importance / len(mapped)
        total = sum(weights.values())
        result[model] = {
            operator: value / total if total else 0.25
            for operator, value in weights.items()
        }
    return result


def largest_remainder_allocation(total, weights, ensure_each=False):
    names = list(weights)
    allocation = {name: 0 for name in names}
    total = int(total)
    if total <= 0 or not names:
        return allocation
    values = np.asarray([max(0.0, float(weights[name])) for name in names])
    if values.sum() <= 0:
        values = np.ones(len(names), dtype=float)
    raw = values / values.sum() * total
    floors = np.floor(raw).astype(int)
    for name, value in zip(names, floors):
        allocation[name] = int(value)
    leftover = total - int(floors.sum())
    order = np.argsort(-(raw - floors), kind="stable")
    for index in order[:leftover]:
        allocation[names[int(index)]] += 1
    if ensure_each and total >= len(names):
        for receiver in names:
            if allocation[receiver] > 0:
                continue
            donors = [name for name in names if allocation[name] > 1]
            if not donors:
                raise AssertionError("Cannot guarantee a nonzero active allocation")
            donor = max(donors, key=lambda name: allocation[name])
            allocation[donor] -= 1
            allocation[receiver] += 1
    return allocation


def determine_added_count(
    operator, budget, strategy, sampler, rng, force_full_budget=False
):
    if strategy in {"fixed", "shap_guided"} or (
        strategy == "benign_sampling" and force_full_budget
    ):
        return int(budget)
    if operator == "incoming":
        metric = "incoming_transaction_count"
    elif operator == "outgoing":
        metric = "outgoing_transaction_count"
    else:
        incoming = sampler.robust_sample(
            "incoming_transaction_count", rng, default=1, positive=True
        )
        outgoing = sampler.robust_sample(
            "outgoing_transaction_count", rng, default=1, positive=True
        )
        return min(int(budget), max(1, int(round(incoming + outgoing))))
    sampled = sampler.robust_sample(metric, rng, default=1, positive=True)
    return min(int(budget), max(1, int(round(sampled))))


def sample_interval(direction, time_mode, sampler, rng):
    if time_mode == "fixed_interval":
        return 3600
    directional_metric = (
        "incoming_interarrival_seconds"
        if direction == "incoming"
        else "outgoing_interarrival_seconds"
    )
    # Use the direction-specific train-benign pool first, then all consecutive
    # train-benign normal-transaction intervals, then a safe constant fallback.
    for metric in (
        directional_metric,
        "normal_transaction_interarrival_seconds",
    ):
        pool = sampler.pools.get(metric, np.array([], dtype=float))
        if np.any(np.isfinite(pool) & (pool > 0)):
            sampled = sampler.robust_sample(
                metric, rng, default=3600, positive=True
            )
            return max(1, int(round(sampled)))
    return 3600


def value_from_mode(direction, strategy, mode, tx_count, sampler, rng):
    metric = (
        "received_transaction_value_wei"
        if direction == "incoming"
        else "sent_transaction_value_wei"
    )
    if strategy == "fixed":
        fixed_values = {
            "small": 10**12,
            "median": 10**15,
            "quantile": 10**16,
            "large": 10**18,
            "split": max(1, 10**15 // max(1, tx_count)),
            "default": 10**15,
        }
        return int(fixed_values[mode])
    if mode == "small":
        value = sampler.statistic(metric, "q05", 10**12)
    elif mode == "median":
        value = sampler.statistic(metric, "median", 10**15)
    elif mode == "large":
        value = sampler.statistic(metric, "q95", 10**18)
    elif mode == "split":
        value = sampler.statistic(metric, "median", 10**15) / max(1, tx_count)
    else:
        value = sampler.robust_sample(metric, rng, default=10**15, positive=True)
    return max(1, int(round(value)))


def direction_for_component(component, index, shap_weights):
    if component == "O1":
        return "incoming"
    if component == "O2":
        return "outgoing"
    if shap_weights.get("O1", 0.0) == shap_weights.get("O2", 0.0):
        return "incoming" if index % 2 == 0 else "outgoing"
    return "incoming" if shap_weights.get("O1", 0.0) > shap_weights.get("O2", 0.0) else "outgoing"


def generated_components(
    operator, tx_count, combined_allocation, shap_weights
):
    zero_allocation = {operator_code: 0 for operator_code in ("O1", "O2", "O3", "O4")}
    if operator == "incoming":
        allocation = {**zero_allocation, "O1": tx_count}
        return ["O1"] * tx_count, "single_operator", allocation
    if operator == "outgoing":
        allocation = {**zero_allocation, "O2": tx_count}
        return ["O2"] * tx_count, "single_operator", allocation
    if operator == "diversification":
        allocation = {**zero_allocation, "O3": tx_count}
        return ["O3"] * tx_count, "single_operator", allocation
    if operator == "value":
        allocation = {**zero_allocation, "O4": tx_count}
        return ["O4"] * tx_count, "single_operator", allocation

    if combined_allocation == "equal":
        weights = {operator_code: 1.0 for operator_code in ("O1", "O2", "O3", "O4")}
    elif combined_allocation == "shap_guided":
        weights = dict(shap_weights)
    elif combined_allocation == "effectiveness_guided":
        weights = {"O1": 0.10, "O2": 0.30, "O3": 0.20, "O4": 0.40}
    else:
        raise ValueError(f"Unsupported combined allocation: {combined_allocation}")

    active_weights = {
        operator_code: max(0.0, float(weight))
        for operator_code, weight in weights.items()
        if float(weight) > 0
    }
    active_allocation = largest_remainder_allocation(
        tx_count,
        active_weights,
        ensure_each=tx_count >= len(active_weights),
    )
    allocation = {
        operator_code: int(active_allocation.get(operator_code, 0))
        for operator_code in ("O1", "O2", "O3", "O4")
    }
    if sum(allocation.values()) != tx_count:
        raise AssertionError("Combined allocation must equal actual transaction count")
    components = []
    for component in ("O1", "O2", "O3", "O4"):
        components.extend([component] * allocation[component])
    return components, f"combined_{combined_allocation}", allocation


def generate_transactions(
    address,
    model_name,
    operator,
    strategy,
    budget,
    max_aux_addresses,
    seed,
    history_latest_timestamp,
    observation_timestamp,
    sampler,
    shap_weights,
    combined_allocation="not_applicable",
    time_mode="append_after_observation",
    force_full_budget=False,
):
    rng_model = (
        model_name
        if strategy == "shap_guided" or combined_allocation == "shap_guided"
        else "model_independent"
    )
    rng = stable_rng(
        seed,
        address,
        rng_model,
        operator,
        strategy,
        budget,
        time_mode,
        combined_allocation,
    )
    tx_count = determine_added_count(
        operator,
        budget,
        strategy,
        sampler,
        rng,
        force_full_budget=force_full_budget,
    )
    components, allocation_mode, allocation = generated_components(
        operator, tx_count, combined_allocation, shap_weights
    )
    configuration = (
        f"{model_name}|{operator}|{strategy}|{budget}|{time_mode}|"
        f"{combined_allocation}"
    )
    auxiliary_pool = []
    diversification_active = operator in {"diversification", "combined"}
    if diversification_active and strategy == "benign_sampling":
        sampled_incoming_aux = sampler.robust_sample(
            "unique_incoming_addresses", rng, default=1, positive=True
        )
        sampled_outgoing_aux = sampler.robust_sample(
            "unique_outgoing_addresses", rng, default=1, positive=True
        )
        auxiliary_limit = max(
            1, int(round(max(sampled_incoming_aux, sampled_outgoing_aux)))
        )
    else:
        auxiliary_limit = tx_count if diversification_active else 1
    auxiliary_limit = min(max_aux_addresses, tx_count, auxiliary_limit)

    def auxiliary(unique_requested):
        if unique_requested and len(auxiliary_pool) < max_aux_addresses:
            auxiliary_pool.append(
                synthetic_address(seed, address, configuration, len(auxiliary_pool))
            )
        if not auxiliary_pool:
            auxiliary_pool.append(synthetic_address(seed, address, configuration, 0))
        if unique_requested:
            return auxiliary_pool[-1]
        return auxiliary_pool[0]

    # Attacks occur after the frozen dataset observation point and after all history.
    attack_start_timestamp = int(
        math.ceil(max(float(history_latest_timestamp), float(observation_timestamp)))
    )
    current_timestamp = attack_start_timestamp
    generated = []
    direction_weights = (
        shap_weights
        if strategy == "shap_guided" or combined_allocation == "shap_guided"
        else {"O1": 1.0, "O2": 1.0, "O3": 1.0, "O4": 1.0}
    )
    for index, component in enumerate(components):
        direction = direction_for_component(component, index, direction_weights)
        interval = sample_interval(direction, time_mode, sampler, rng)
        if interval <= 0:
            raise AssertionError("Sampled inter-arrival time must be positive")
        current_timestamp += interval

        # O3 is a modifier for combined attacks, so it can diversify O1/O2/O4
        # transactions without consuming additional transaction budget.
        unique_requested = (
            diversification_active and len(auxiliary_pool) < auxiliary_limit
        )
        aux_address = auxiliary(unique_requested)

        value_adjustment_active = operator in {"value", "combined"}
        if operator == "diversification":
            # Standalone O3 uses low-value traffic so diversity, rather than value,
            # is the dominant manipulation and cost remains small.
            mode = "small"
        else:
            mode = (
                VALUE_MODE_NAMES[index % len(VALUE_MODE_NAMES)]
                if value_adjustment_active
                else "default"
            )
        value = value_from_mode(direction, strategy, mode, tx_count, sampler, rng)
        synthetic_id = "0x" + hashlib.sha256(
            f"tx|{seed}|{configuration}|{address}|{index}".encode("utf-8")
        ).hexdigest()
        sender = aux_address if direction == "incoming" else address
        receiver = address if direction == "incoming" else aux_address
        raw = {
            "target_address": address,
            "from": sender,
            "to": receiver,
            "timeStamp": str(current_timestamp),
            "timestamp": current_timestamp,
            "combined_allocation": combined_allocation,
            "allocated_incoming_budget": allocation["O1"],
            "allocated_outgoing_budget": allocation["O2"],
            "allocated_diversification_budget": allocation["O3"],
            "allocated_value_budget": allocation["O4"],
            "time_mode": time_mode,
            "original_observation_timestamp": int(observation_timestamp),
            "latest_original_tx_timestamp": float(history_latest_timestamp),
            "attack_start_timestamp": attack_start_timestamp,
            "sampled_delta_seconds": interval,
            "generated_timestamp": current_timestamp,
            "value": str(value),
            "type": "normal",
            "tx_type": "normal",
            "txreceipt_status": "1",
            "status": "1",
            "isError": "0",
            "hash": synthetic_id,
            "synthetic_tx_id": synthetic_id,
            "applied_component": component,
            "value_mode": mode,
        }
        generated.append(raw)
    generated_timestamps = [
        int(transaction["generated_timestamp"]) for transaction in generated
    ]
    if any(
        timestamp < observation_timestamp or timestamp < history_latest_timestamp
        for timestamp in generated_timestamps
    ):
        raise AssertionError("Generated timestamp precedes observation/history")
    if any(
        timestamp <= attack_start_timestamp for timestamp in generated_timestamps
    ):
        raise AssertionError("Generated timestamp must be after attack start")
    if any(
        later <= earlier
        for earlier, later in zip(
            generated_timestamps, generated_timestamps[1:]
        )
    ):
        raise AssertionError("Generated timestamps must be strictly increasing")
    return generated, allocation_mode, allocation


def history_metadata(address, normal_data, internal_data):
    _, _, transactions = prepared_history(address, normal_data, internal_data)
    timestamps = [
        transaction["timestamp"]
        for transaction in transactions
        if transaction["timestamp"] is not None
    ]
    incoming = [transaction for transaction in transactions if transaction["incoming"]]
    outgoing = [transaction for transaction in transactions if transaction["outgoing"]]
    total_received = sum(float(transaction["amount"]) for transaction in incoming)
    total_sent = sum(float(transaction["amount"]) for transaction in outgoing)
    return {
        "latest_timestamp": max(timestamps) if timestamps else 0.0,
        "total_received": total_received,
        "total_sent": total_sent,
        "available_balance_proxy": max(0.0, total_received - total_sent),
    }


def append_normal_transactions(normal_data, generated):
    historical_rows = list(_transaction_rows(normal_data))
    return {"result": historical_rows + [dict(transaction) for transaction in generated]}


def one_way_constraint_violations(clean_vector, adversarial_vector):
    violations = 0
    feature_index = {feature: index for index, feature in enumerate(FEATURE_COLUMNS_132)}
    for index, feature in enumerate(FEATURE_COLUMNS_132):
        clean = float(clean_vector[index])
        adversarial = float(adversarial_vector[index])
        if clean < 0:
            continue
        tolerance = 1e-9 * max(abs(clean), abs(adversarial), 1.0)
        if (
            "total_number_of_" in feature
            or "total_amount_" in feature
            or "maximum_amount_" in feature
        ) and adversarial < clean - tolerance:
            violations += 1
        if "minimum_amount_" in feature and adversarial > clean + tolerance:
            # A scope with no historical transactions in the relevant direction
            # uses 0 as its extractor placeholder. The first real added value can
            # therefore move 0 upward without rewriting a historical minimum.
            direction = "incoming" if "received" in feature else "outgoing"
            scope = next(
                (
                    candidate
                    for candidate in ("normal", "internal", "all")
                    if feature.endswith(f"_{candidate}")
                ),
                None,
            )
            count_feature = (
                f"total_number_of_{direction}_transactions_{scope}"
                if scope is not None
                else None
            )
            had_relevant_history = (
                count_feature is not None
                and clean_vector[feature_index[count_feature]] > 0
            )
            if had_relevant_history:
                violations += 1
    return violations


def generated_costs(generated, track_value_modes=False):
    values = np.asarray([int(transaction["value"]) for transaction in generated], dtype=float)
    incoming = [
        transaction
        for transaction in generated
        if transaction["to"].lower() == transaction["target_address"].lower()
    ]
    outgoing = [
        transaction
        for transaction in generated
        if transaction["from"].lower() == transaction["target_address"].lower()
    ]
    incoming_value = float(sum(int(transaction["value"]) for transaction in incoming))
    outgoing_value = float(sum(int(transaction["value"]) for transaction in outgoing))
    timestamps = [int(transaction["timestamp"]) for transaction in generated]
    sampled_deltas = np.asarray(
        [int(transaction["sampled_delta_seconds"]) for transaction in generated],
        dtype=float,
    )
    auxiliaries = {
        transaction["from"].lower()
        if transaction["to"].lower() == transaction["target_address"].lower()
        else transaction["to"].lower()
        for transaction in generated
    }
    value_mode_counts = Counter(
        transaction.get("value_mode") for transaction in generated
    ) if track_value_modes else Counter()
    return {
        "added_tx_count": len(generated),
        "actual_added_tx_count": len(generated),
        "auxiliary_address_count": len(auxiliaries),
        "incoming_generated_tx_count": len(incoming),
        "outgoing_generated_tx_count": len(outgoing),
        "total_incoming_value": incoming_value,
        "total_incoming_value_eth": incoming_value / 1e18,
        "total_outgoing_value": outgoing_value,
        "total_outgoing_value_eth": outgoing_value / 1e18,
        "total_transferred_value": incoming_value + outgoing_value,
        "total_transferred_value_eth": (incoming_value + outgoing_value) / 1e18,
        "attack_start_timestamp": int(generated[0]["attack_start_timestamp"]),
        "first_generated_timestamp": min(timestamps),
        "last_generated_timestamp": max(timestamps),
        "median_generated_tx_value": float(np.median(values)) if len(values) else 0.0,
        "max_generated_tx_value": float(np.max(values)) if len(values) else 0.0,
        "min_generated_tx_value": float(np.min(values)) if len(values) else 0.0,
        "attack_time_span_seconds": float(max(timestamps) - min(timestamps))
        if len(timestamps) >= 2
        else 0.0,
        "avg_sampled_delta_seconds": float(np.mean(sampled_deltas)),
        "median_sampled_delta_seconds": float(np.median(sampled_deltas)),
        **{
            f"value_mode_{mode}_count": int(value_mode_counts.get(mode, 0))
            for mode in VALUE_MODE_NAMES
        },
    }


def outgoing_warning(costs, metadata, mode):
    if mode == "disabled" or costs["total_outgoing_value"] <= 0:
        return False
    threshold = (
        metadata["total_received"]
        if mode == "received"
        else metadata["available_balance_proxy"]
    )
    return costs["total_outgoing_value"] > threshold


def validate_clean_recomputation(
    candidate_addresses,
    feature_lookup,
    history_cache,
    normal_dir,
    internal_dir,
    observation_timestamp,
):
    checked = 0
    for address in candidate_addresses[:10]:
        if address not in history_cache:
            history_cache[address] = load_history(address, normal_dir, internal_dir)
        normal, internal = history_cache[address]
        recomputed = extract_account_features(
            address,
            normal,
            internal,
            observation_timestamp=observation_timestamp,
        )
        vector = np.asarray([float(recomputed[name]) for name in FEATURE_COLUMNS_132])
        expected = feature_lookup.loc[address].to_numpy(dtype=float)
        if not np.allclose(vector, expected, rtol=1e-9, atol=1e-8):
            difference = np.abs(vector - expected)
            index = int(np.argmax(difference))
            raise ValueError(
                "Existing extractor/raw history does not reproduce the dataset for "
                f"{address}; largest mismatch={FEATURE_COLUMNS_132[index]} "
                f"({vector[index]} vs {expected[index]})"
            )
        checked += 1
    print(f"Validated clean raw-history recomputation for {checked} eligible accounts")


def build_attack_summaries(results, test_phishing_targets):
    summary_rows = []
    cost_rows = []
    group_columns = [
        "model",
        "operator",
        "strategy",
        "budget",
        "combined_allocation",
    ]
    for key, group in results.groupby(group_columns, sort=False):
        model, operator, strategy, budget, combined_allocation = key
        evaluated = group[group["evaluation_success"].astype(bool)]
        eligible = int(group["address"].nunique())
        allocation_modes = group["allocation_mode"].dropna().unique().tolist()
        if len(allocation_modes) != 1:
            raise ValueError(
                f"Expected one allocation mode for {key}, found {allocation_modes}"
            )
        allocation_mode = allocation_modes[0]
        if evaluated.empty:
            successful = 0
            conditional_asr = global_asr = recall = np.nan
            avg_clean = avg_adv = avg_drop = clean_accuracy = np.nan
        else:
            successful = int(evaluated["success"].astype(bool).sum())
            conditional_asr = successful / eligible if eligible else 0.0
            global_asr = (
                successful / test_phishing_targets
                if test_phishing_targets
                else 0.0
            )
            recall = float((evaluated["adv_pred"] == 1).mean())
            avg_clean = float(evaluated["clean_phishing_prob"].mean())
            avg_adv = float(evaluated["adv_phishing_prob"].mean())
            avg_drop = float(
                (evaluated["clean_phishing_prob"] - evaluated["adv_phishing_prob"]).mean()
            )
            clean_accuracy = float((evaluated["clean_pred"] == 1).mean())
        summary_rows.append(
            {
                "model": model,
                "operator": operator,
                "strategy": strategy,
                "budget": int(budget),
                "allocation_mode": allocation_mode,
                "combined_allocation": combined_allocation,
                "allocated_incoming_budget": float(
                    group["allocated_incoming_budget"].mean()
                ),
                "allocated_outgoing_budget": float(
                    group["allocated_outgoing_budget"].mean()
                ),
                "allocated_diversification_budget": float(
                    group["allocated_diversification_budget"].mean()
                ),
                "allocated_value_budget": float(
                    group["allocated_value_budget"].mean()
                ),
                "test_phishing_targets": int(test_phishing_targets),
                "eligible_targets": eligible,
                "successful_attacks": successful,
                "avg_actual_added_tx_count": float(
                    group["actual_added_tx_count"].mean()
                ),
                "median_actual_added_tx_count": float(
                    group["actual_added_tx_count"].median()
                ),
                "conditional_ASR": conditional_asr,
                "global_ASR": global_asr,
                "ASR": conditional_asr,
                "adv_phishing_recall": recall,
                "adv_accuracy": recall,
                "avg_clean_phishing_prob": avg_clean,
                "avg_adv_phishing_prob": avg_adv,
                "avg_prob_drop": avg_drop,
                "clean_accuracy_on_eligible_targets": clean_accuracy,
                **{
                    f"value_mode_{mode}_count": int(
                        group[f"value_mode_{mode}_count"].sum()
                    )
                    for mode in VALUE_MODE_NAMES
                },
            }
        )
        cost_rows.append(
            {
                "model": model,
                "operator": operator,
                "strategy": strategy,
                "budget": int(budget),
                "combined_allocation": combined_allocation,
                "allocated_incoming_budget": float(
                    group["allocated_incoming_budget"].mean()
                ),
                "allocated_outgoing_budget": float(
                    group["allocated_outgoing_budget"].mean()
                ),
                "allocated_diversification_budget": float(
                    group["allocated_diversification_budget"].mean()
                ),
                "allocated_value_budget": float(
                    group["allocated_value_budget"].mean()
                ),
                "avg_added_tx": float(group["added_tx_count"].mean()),
                "median_added_tx": float(group["added_tx_count"].median()),
                "avg_aux_addresses": float(group["auxiliary_address_count"].mean()),
                "median_aux_addresses": float(group["auxiliary_address_count"].median()),
                "avg_total_transferred_value": float(group["total_transferred_value"].mean()),
                "median_total_transferred_value": float(group["total_transferred_value"].median()),
                "avg_total_transferred_eth": float(
                    group["total_transferred_value_eth"].mean()
                ),
                "median_total_transferred_eth": float(
                    group["total_transferred_value_eth"].median()
                ),
                "avg_attack_time_span_seconds": float(group["attack_time_span_seconds"].mean()),
                "median_attack_time_span_seconds": float(group["attack_time_span_seconds"].median()),
                "avg_changed_features": float(group["number_of_changed_features"].mean()),
                "median_changed_features": float(group["number_of_changed_features"].median()),
            }
        )
    return (
        pd.DataFrame(summary_rows, columns=ATTACK_SUMMARY_COLUMNS),
        pd.DataFrame(cost_rows, columns=COST_SUMMARY_COLUMNS),
    )


def save_figure(fig, output_dir, stem):
    fig.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_line_groups(dataframe, group_columns, value_column, ylabel, title, output_dir, stem):
    fig, axis = plt.subplots(figsize=(9, 5.5))
    plotted = False
    for key, group in dataframe.groupby(group_columns, sort=False):
        group = group.sort_values("budget")
        values = pd.to_numeric(group[value_column], errors="coerce")
        if values.notna().any():
            label = " / ".join(key if isinstance(key, tuple) else (str(key),))
            axis.plot(group["budget"], values, marker="o", label=label)
            plotted = True
    axis.set_xlabel("Transaction budget")
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.grid(alpha=0.25)
    if plotted:
        axis.legend(fontsize=7, ncol=2)
    else:
        axis.text(0.5, 0.5, "No model evaluation in dry-run mode", ha="center")
    fig.tight_layout()
    save_figure(fig, output_dir, stem)


def create_figures(summary, cost_summary, output_dir):
    plot_line_groups(
        summary,
        ["model", "operator", "combined_allocation"],
        "conditional_ASR",
        "Conditional attack success rate",
        "Conditional ASR vs budget by operator",
        output_dir,
        "asr_vs_budget_by_operator",
    )
    strategy_summary = (
        summary.groupby(
            ["model", "strategy", "combined_allocation", "budget"],
            as_index=False,
        )["conditional_ASR"]
        .mean()
    )
    plot_line_groups(
        strategy_summary,
        ["model", "strategy", "combined_allocation"],
        "conditional_ASR",
        "Mean conditional attack success rate",
        "Conditional ASR vs budget by strategy",
        output_dir,
        "asr_vs_budget_by_strategy",
    )
    plot_line_groups(
        summary,
        ["model", "operator", "combined_allocation"],
        "avg_prob_drop",
        "Average phishing-probability drop",
        "Probability drop vs budget",
        output_dir,
        "probability_drop_vs_budget",
    )

    merged = summary.merge(
        cost_summary,
        on=["model", "operator", "strategy", "budget", "combined_allocation"],
        how="inner",
    )
    fig, axis = plt.subplots(figsize=(8.5, 6))
    plotted = False
    for (model, operator, combined_allocation), group in merged.groupby(
        ["model", "operator", "combined_allocation"], sort=False
    ):
        valid = group[
            np.isfinite(pd.to_numeric(group["conditional_ASR"], errors="coerce"))
        ]
        if valid.empty:
            continue
        axis.scatter(
            valid["avg_added_tx"],
            valid["conditional_ASR"],
            label=f"{model} / {operator} / {combined_allocation}",
            alpha=0.8,
        )
        plotted = True
    axis.set_xlabel("Average added transactions")
    axis.set_ylabel("Conditional attack success rate")
    axis.set_title("Cost vs conditional ASR")
    axis.grid(alpha=0.25)
    if plotted:
        axis.legend(fontsize=7, ncol=2)
    else:
        axis.text(0.5, 0.5, "No model evaluation in dry-run mode", ha="center")
    fig.tight_layout()
    save_figure(fig, output_dir, "cost_vs_asr")


def latex_escape(value):
    replacements = {
        "\\": r"\textbackslash{}",
        "_": r"\_",
        "&": r"\&",
        "%": r"\%",
        "#": r"\#",
        "$": r"\$",
    }
    return "".join(replacements.get(character, character) for character in str(value))


def write_latex_tables(summary, cost_summary, output_dir):
    merged = summary.merge(
        cost_summary,
        on=["model", "operator", "strategy", "budget", "combined_allocation"],
        how="left",
    )
    lines = [
        r"\begin{tabular}{llllrrrrrrrr}",
        r"\toprule",
        r"Model & Operator & Strategy & Budget & Test Phish. & Eligible & Cond. ASR & Global ASR & Adv. Recall & Avg. Added Tx & Avg. Aux Addr & Avg. Value (ETH) \\",
        r"\midrule",
    ]
    for _, row in merged.iterrows():
        operator_label = f"{OPERATOR_CODES[row['operator']]} {row['operator']}"
        if row["operator"] == "combined":
            operator_label += f" ({row['combined_allocation']})"
        lines.append(
            " & ".join(
                [
                    latex_escape(row["model"]),
                    latex_escape(operator_label),
                    latex_escape(row["strategy"]),
                    str(int(row["budget"])),
                    str(int(row["test_phishing_targets"])),
                    str(int(row["eligible_targets"])),
                    f"{row['conditional_ASR']:.3f}"
                    if np.isfinite(row["conditional_ASR"])
                    else "--",
                    f"{row['global_ASR']:.3f}"
                    if np.isfinite(row["global_ASR"])
                    else "--",
                    f"{row['adv_phishing_recall']:.3f}"
                    if np.isfinite(row["adv_phishing_recall"])
                    else "--",
                    f"{row['avg_actual_added_tx_count']:.2f}",
                    f"{row['avg_aux_addresses']:.2f}",
                    f"{row['avg_total_transferred_eth']:.6g}",
                ]
            )
            + r" \\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (output_dir / "latex_attack_summary_table.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    cost_lines = [
        r"\begin{tabular}{llllrrrrrrr}",
        r"\toprule",
        r"Model & Operator & Strategy & Budget & Avg. Tx & Med. Tx & Avg. Aux & Avg. Value (ETH) & Med. Value (ETH) & Avg. Span (s) & Avg. Changed \\",
        r"\midrule",
    ]
    for _, row in cost_summary.iterrows():
        operator_label = f"{OPERATOR_CODES[row['operator']]} {row['operator']}"
        if row["operator"] == "combined":
            operator_label += f" ({row['combined_allocation']})"
        cost_lines.append(
            " & ".join(
                [
                    latex_escape(row["model"]),
                    latex_escape(operator_label),
                    latex_escape(row["strategy"]),
                    str(int(row["budget"])),
                    f"{row['avg_added_tx']:.2f}",
                    f"{row['median_added_tx']:.2f}",
                    f"{row['avg_aux_addresses']:.2f}",
                    f"{row['avg_total_transferred_eth']:.6g}",
                    f"{row['median_total_transferred_eth']:.6g}",
                    f"{row['avg_attack_time_span_seconds']:.2f}",
                    f"{row['avg_changed_features']:.2f}",
                ]
            )
            + r" \\"
        )
    cost_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (output_dir / "latex_cost_summary_table.tex").write_text(
        "\n".join(cost_lines) + "\n", encoding="utf-8"
    )


def write_paper_summary(
    summary,
    cost_summary,
    output_dir,
    max_targets=None,
    force_full_budget=False,
    time_mode="append_after_observation",
):
    evaluated = summary[
        np.isfinite(pd.to_numeric(summary["conditional_ASR"], errors="coerce"))
    ]
    if time_mode == "append_after_observation":
        timestamp_description = (
            "The attacker cannot rewrite historical blockchain records. Therefore, all "
            "generated transactions are appended after the original observation timestamp. "
            "The inter-arrival times of generated transactions are sampled from benign "
            "training accounts."
        )
    else:
        timestamp_description = (
            "The attacker cannot rewrite historical blockchain records. Therefore, all "
            "generated transactions are appended after the original observation timestamp. "
            "This fixed-interval run uses a constant 3600-second inter-arrival time."
        )
    lines = [
        "# Section 5.3 Behavior-Level Evasion Attack Summary",
        "",
        "All adversarial vectors were obtained by appending synthetic normal "
        "transactions and rerunning the existing 132-feature extractor.",
        timestamp_description,
        f"Timestamp mode for this run: `{time_mode}`.",
        "O4 value adjustment is implemented through those generated transactions, "
        "so it can also change transaction-count, ratio, and temporal features as "
        "side effects; no final feature value is set directly.",
        "",
        "- `budget` (and its explicit alias `requested_budget`) is the maximum "
        "allowed number of generated transactions.",
        "- Under `benign_sampling`, the sampled benign behavior may use fewer "
        "transactions than the maximum budget; `actual_added_tx_count` records the "
        "number actually generated.",
        "Combined attacks are evaluated under equal allocation and guided allocation. "
        "Equal allocation is used as a simple baseline, while guided allocation assigns "
        "more budget to operators that affect more important or more effective behavioral "
        "dimensions.",
        (
            "- `--force_full_budget` was enabled, so benign_sampling generated exactly "
            "the requested budget while retaining benign-sampled intervals, values, "
            "and auxiliary-address behavior."
            if force_full_budget
            else "- `--force_full_budget` was not enabled."
        ),
        "",
        "`conditional_ASR` uses correctly classified phishing targets as its "
        "denominator, whereas `global_ASR` uses all phishing accounts in the held-out "
        "test set. The backward-compatible `ASR` column equals `conditional_ASR`.",
        "Because the eligible subset contains only true phishing accounts, "
        "`adv_accuracy` is retained only for compatibility and is numerically equal "
        "to `adv_phishing_recall`, not overall test accuracy.",
        "",
    ]
    if max_targets is not None:
        lines.extend(
            [
                f"> **Debug-cap warning:** `--max_targets {max_targets}` was used. "
                "Conditional ASR is computed on the attacked subset, while global ASR "
                "uses the full held-out phishing denominator and is therefore only a "
                "debug-run lower bound.",
                "",
            ]
        )
    if evaluated.empty:
        lines.extend(
            [
                "This was a dry run, so ASR and probability metrics were not evaluated.",
                "",
            ]
        )
    else:
        operator_asr = (
            evaluated.groupby("operator")["conditional_ASR"]
            .mean()
            .sort_values(ascending=False)
        )
        strongest = operator_asr.index[0]
        operator_cost = (
            cost_summary.groupby("operator")["avg_total_transferred_eth"]
            .mean()
            .sort_values()
        )
        cheapest = operator_cost.index[0]
        tradeoff = evaluated.merge(
            cost_summary,
            on=[
                "model",
                "operator",
                "strategy",
                "budget",
                "combined_allocation",
            ],
            how="inner",
        )
        tradeoff["asr_per_added_tx"] = tradeoff["conditional_ASR"] / (
            1.0 + tradeoff["avg_added_tx"]
        )
        best = tradeoff.sort_values("asr_per_added_tx", ascending=False).iloc[0]
        lines.extend(
            [
                f"- **Strongest operator:** {OPERATOR_CODES[strongest]} {strongest} "
                f"(mean conditional ASR={operator_asr.iloc[0]:.3f}).",
                f"- **Cheapest operator by transferred value:** {OPERATOR_CODES[cheapest]} "
                f"{cheapest} (mean value={operator_cost.iloc[0]:.6g} ETH).",
                f"- **Best ASR/transaction-cost tradeoff:** {best['model']} / "
                f"{best['operator']} / {best['combined_allocation']} / "
                f"budget {int(best['budget'])} "
                f"(conditional ASR={best['conditional_ASR']:.3f}, "
                f"avg added tx={best['avg_added_tx']:.2f}).",
                "",
                "## ASR change with budget",
                "",
            ]
        )
        for (model, operator, combined_allocation), group in evaluated.groupby(
            ["model", "operator", "combined_allocation"], sort=False
        ):
            group = group.sort_values("budget")
            first = group.iloc[0]
            last = group.iloc[-1]
            lines.append(
                f"- {model} / {operator} / {combined_allocation}: "
                f"{first['conditional_ASR']:.3f} at budget "
                f"{int(first['budget'])} → {last['conditional_ASR']:.3f} at budget "
                f"{int(last['budget'])}."
            )

        # Retain the explicit equal-allocation baseline warning.
        combined_warnings = []
        combined_equal = evaluated[
            (evaluated["operator"] == "combined")
            & (evaluated["combined_allocation"] == "equal")
        ]
        single_operators = set(ALLOWED_OPERATORS) - {"combined"}
        for _, combined_row in combined_equal.iterrows():
            comparable = evaluated[
                (evaluated["model"] == combined_row["model"])
                & (evaluated["strategy"] == combined_row["strategy"])
                & (evaluated["budget"] == combined_row["budget"])
                & (evaluated["operator"].isin(single_operators))
            ]
            if comparable.empty:
                continue
            best_single = comparable.sort_values(
                "conditional_ASR", ascending=False
            ).iloc[0]
            if combined_row["conditional_ASR"] < best_single["conditional_ASR"]:
                combined_warnings.append(
                    (
                        combined_row["model"],
                        combined_row["strategy"],
                        int(combined_row["budget"]),
                        float(combined_row["conditional_ASR"]),
                        best_single["operator"],
                        float(best_single["conditional_ASR"]),
                    )
                )
        if combined_warnings:
            lines.extend(["", "## Combined/equal allocation warning", ""])
            lines.append(
                f"> **Warning:** combined equal allocation underperformed the best "
                f"single operator in {len(combined_warnings)} evaluated configuration(s)."
            )
            for model, strategy, budget, combined_asr, best_operator, best_asr in combined_warnings:
                lines.append(
                    f"- {model} / {strategy} / budget {budget}: combined="
                    f"{combined_asr:.3f}, best single `{best_operator}`={best_asr:.3f}."
                )
        lines.extend(["", "## Strategy comparison", ""])
        strategies = sorted(evaluated["strategy"].unique())
        if len(strategies) < 2:
            lines.append(
                f"Only `{strategies[0]}` is present in this run; SHAP-guided improvement "
                "over fixed and benign_sampling cannot be inferred without running and "
                "combining the other strategies."
            )
        else:
            strategy_asr = (
                evaluated.groupby("strategy")["conditional_ASR"]
                .mean()
                .sort_values(ascending=False)
            )
            for strategy, value in strategy_asr.items():
                lines.append(f"- {strategy}: mean conditional ASR={value:.3f}")
    lines.extend(
        [
            "",
            "No historical transaction was deleted or rewritten, and no final feature "
            "value was directly edited.",
            "",
        ]
    )
    (output_dir / "attack_summary_for_paper.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    normal_dir, internal_dir = resolve_raw_directories(args.raw_tx_path)
    print(f"Raw normal transactions: {normal_dir}")
    print(f"Raw internal transactions: {internal_dir}")

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=pd.errors.DtypeWarning)
        addresses, labels, features, feature_names, invalid_count, infinite_count = (
            load_dataset(args.input_csv)
        )
    if list(feature_names) != list(FEATURE_COLUMNS_132):
        raise ValueError("Dataset feature order differs from FEATURE_COLUMNS_132")
    print(f"Dataset shape: ({len(features)}, {len(feature_names) + 2})")
    print(f"Feature count: {len(feature_names)}")
    print("Label mapping: benign=0, phishing=1")
    print(f"NaN/non-numeric replaced with 0: {invalid_count}")
    print(f"Inf replaced with 0: {infinite_count}")

    train_addresses, test_addresses, split_source = resolve_split_addresses(
        addresses, labels, args.split_dir, args.split_dir, args.seed
    )
    train_mask = addresses.isin(train_addresses)
    test_mask = addresses.isin(test_addresses)
    print(f"Split source: {split_source}")
    print(
        f"Train size: {int(train_mask.sum())}; distribution: "
        f"{dict(Counter(labels.loc[train_mask].astype(int)))}"
    )
    print(
        f"Test size: {int(test_mask.sum())}; distribution: "
        f"{dict(Counter(labels.loc[test_mask].astype(int)))}"
    )

    observation_timestamp = infer_observation_timestamp(
        addresses, features, normal_dir, internal_dir
    )
    benign_train_addresses = addresses.loc[train_mask & (labels == 0)].tolist()
    sampler, benign_metadata = estimate_benign_behavior(
        benign_train_addresses, normal_dir, observation_timestamp
    )
    (args.output_dir / "benign_behavior_statistics.json").write_text(
        json.dumps(benign_metadata, indent=2), encoding="utf-8"
    )
    print(
        f"Estimated benign distributions from {len(benign_train_addresses)} "
        "training accounts only"
    )

    models = load_models(args.model_dir, args.models, feature_names)
    needs_shap_weights = (
        args.strategy == "shap_guided"
        or (
            "combined" in args.operators
            and "shap_guided" in args.combined_allocations
        )
    )
    # Non-SHAP strategies/allocations must not inherit SHAP priorities merely
    # because a SHAP file was supplied on the command line.
    shap_weights = shap_operator_weights(
        args.shap_csv if needs_shap_weights else None,
        args.models,
    )
    if needs_shap_weights:
        print(f"Training-split SHAP operator weights: {shap_weights}")

    feature_lookup = features.copy()
    feature_lookup.index = addresses
    label_lookup = dict(zip(addresses, labels.astype(int)))
    test_features = features.loc[test_mask]
    test_labels = labels.loc[test_mask]
    test_address_series = addresses.loc[test_mask]
    test_phishing_target_count = int((test_labels.astype(int) == 1).sum())
    print(f"Held-out test phishing targets: {test_phishing_target_count}")

    eligible_by_model = {}
    clean_predictions = {}
    clean_probabilities = {}
    for model_name, model in models.items():
        predictions = np.asarray(model.predict(test_features), dtype=int)
        probabilities = probability_for_phishing(model, test_features)
        model_predictions = dict(zip(test_address_series, predictions))
        model_probabilities = dict(zip(test_address_series, probabilities))
        eligible = [
            address
            for address, label, prediction in zip(
                test_address_series, test_labels.astype(int), predictions
            )
            if label == 1 and prediction == 1
        ]
        if args.max_targets is not None and len(eligible) > args.max_targets:
            rng = stable_rng(args.seed, "target_selection", model_name)
            selected_indices = np.sort(
                rng.choice(len(eligible), size=args.max_targets, replace=False)
            )
            eligible = [eligible[int(index)] for index in selected_indices]
        eligible_by_model[model_name] = eligible
        clean_predictions[model_name] = model_predictions
        clean_probabilities[model_name] = model_probabilities
        print(
            f"Eligible phishing targets for {model_name}: {len(eligible)} "
            "(true=1 and clean prediction=1)"
        )
        print("  Clean performance on eligible targets: accuracy=1.000000, recall=1.000000")

    all_candidates = list(
        dict.fromkeys(
            address
            for model_name in args.models
            for address in eligible_by_model[model_name]
        )
    )
    history_cache = {}
    validate_clean_recomputation(
        all_candidates,
        feature_lookup,
        history_cache,
        normal_dir,
        internal_dir,
        observation_timestamp,
    )

    generated_path = args.output_dir / "generated_transactions.csv"
    adversarial_path = args.output_dir / "adversarial_features.csv"
    result_rows = []
    cross_model_shape_checked = False
    balance_warning_count = 0
    extraction_failures = 0
    evaluation_failures = 0
    generated_schema_printed = False

    with generated_path.open("w", encoding="utf-8", newline="") as generated_file, adversarial_path.open(
        "w", encoding="utf-8", newline=""
    ) as adversarial_file:
        generated_writer = csv.DictWriter(
            generated_file, fieldnames=GENERATED_TX_COLUMNS
        )
        generated_writer.writeheader()
        adversarial_columns = [
            "address",
            "model",
            "operator",
            "strategy",
            "budget",
            "combined_allocation",
            "allocated_incoming_budget",
            "allocated_outgoing_budget",
            "allocated_diversification_budget",
            "allocated_value_budget",
            "original_label",
            *FEATURE_COLUMNS_132,
        ]
        adversarial_writer = csv.DictWriter(
            adversarial_file, fieldnames=adversarial_columns
        )
        adversarial_writer.writeheader()

        operator_configurations = [
            (operator, combined_allocation)
            for operator in args.operators
            for combined_allocation in (
                args.combined_allocations
                if operator == "combined"
                else ["not_applicable"]
            )
        ]

        for model_name in args.models:
            model = models[model_name]
            for address in eligible_by_model[model_name]:
                if address not in history_cache:
                    history_cache[address] = load_history(
                        address, normal_dir, internal_dir
                    )
                normal_data, internal_data = history_cache[address]
                metadata = history_metadata(address, normal_data, internal_data)
                clean_vector = feature_lookup.loc[address].to_numpy(dtype=float)
                clean_pred = int(clean_predictions[model_name][address])
                clean_prob = float(clean_probabilities[model_name][address])

                for operator, combined_allocation in operator_configurations:
                    for budget in args.budgets:
                        generated, allocation_mode, allocation = generate_transactions(
                            address=address,
                            model_name=model_name,
                            operator=operator,
                            strategy=args.strategy,
                            budget=budget,
                            max_aux_addresses=args.max_aux_addresses,
                            seed=args.seed,
                            history_latest_timestamp=metadata["latest_timestamp"],
                            observation_timestamp=observation_timestamp,
                            sampler=sampler,
                            shap_weights=shap_weights[model_name],
                            combined_allocation=combined_allocation,
                            time_mode=args.time_mode,
                            force_full_budget=args.force_full_budget,
                        )
                        if len(generated) > budget:
                            raise AssertionError("Generated transaction count exceeds budget")
                        costs = generated_costs(
                            generated,
                            track_value_modes=operator in {"value", "combined"},
                        )
                        warning = outgoing_warning(
                            costs, metadata, args.balance_warning_mode
                        )
                        balance_warning_count += int(warning)
                        if not generated_schema_printed:
                            print(
                                "Generated transaction schema: "
                                "target_address, from, to, timeStamp/timestamp, value (Wei), "
                                "type/tx_type=normal, status/txreceipt_status=1, hash, "
                                "time_mode, attack_start_timestamp, sampled_delta_seconds"
                            )
                            generated_schema_printed = True

                        for transaction in generated:
                            generated_writer.writerow(
                                {
                                    "address": address,
                                    "model": model_name,
                                    "operator": operator,
                                    "strategy": args.strategy,
                                    "budget": budget,
                                    "combined_allocation": combined_allocation,
                                    "allocated_incoming_budget": allocation["O1"],
                                    "allocated_outgoing_budget": allocation["O2"],
                                    "allocated_diversification_budget": allocation["O3"],
                                    "allocated_value_budget": allocation["O4"],
                                    "synthetic_tx_id": transaction["synthetic_tx_id"],
                                    "from_address": transaction["from"],
                                    "to_address": transaction["to"],
                                    "timestamp": transaction["timestamp"],
                                    "time_mode": transaction["time_mode"],
                                    "original_observation_timestamp": transaction[
                                        "original_observation_timestamp"
                                    ],
                                    "latest_original_tx_timestamp": transaction[
                                        "latest_original_tx_timestamp"
                                    ],
                                    "attack_start_timestamp": transaction[
                                        "attack_start_timestamp"
                                    ],
                                    "sampled_delta_seconds": transaction[
                                        "sampled_delta_seconds"
                                    ],
                                    "generated_timestamp": transaction[
                                        "generated_timestamp"
                                    ],
                                    "value": transaction["value"],
                                    "tx_type": "normal",
                                    "status": "1",
                                    "applied_component": transaction["applied_component"],
                                    "value_mode": transaction["value_mode"],
                                }
                            )

                        extraction_success = False
                        evaluation_success = False
                        adv_pred = np.nan
                        adv_prob = np.nan
                        success = False
                        l0 = l1 = l2 = np.nan
                        violations = 0
                        adv_vector = None
                        try:
                            adversarial_normal = append_normal_transactions(
                                normal_data, generated
                            )
                            last_generated = max(
                                transaction["timestamp"] for transaction in generated
                            )
                            adv_observation_timestamp = max(
                                observation_timestamp, last_generated
                            )
                            if adv_observation_timestamp < last_generated:
                                raise AssertionError(
                                    "Adversarial observation precedes generated history"
                                )
                            adversarial_features = extract_account_features(
                                address,
                                adversarial_normal,
                                internal_data,
                                observation_timestamp=adv_observation_timestamp,
                            )
                            if list(adversarial_features) != list(FEATURE_COLUMNS_132):
                                raise ValueError("Adversarial feature order mismatch")
                            adv_vector = np.asarray(
                                [
                                    float(adversarial_features[feature])
                                    for feature in FEATURE_COLUMNS_132
                                ],
                                dtype=float,
                            )
                            if adv_vector.shape != (132,) or not np.isfinite(adv_vector).all():
                                raise ValueError("Invalid adversarial feature vector")
                            delta = adv_vector - clean_vector
                            tolerance = 1e-12 * np.maximum(
                                np.maximum(np.abs(adv_vector), np.abs(clean_vector)), 1.0
                            )
                            changed = np.abs(delta) > tolerance
                            l0 = int(changed.sum())
                            l1 = float(np.linalg.norm(delta, ord=1))
                            l2 = float(np.linalg.norm(delta, ord=2))
                            violations = one_way_constraint_violations(
                                clean_vector, adv_vector
                            )
                            if violations:
                                raise ValueError(
                                    f"Detected {violations} one-way constraint violations"
                                )
                            extraction_success = True
                            adversarial_writer.writerow(
                                {
                                    "address": address,
                                    "model": model_name,
                                    "operator": operator,
                                    "strategy": args.strategy,
                                    "budget": budget,
                                    "combined_allocation": combined_allocation,
                                    "allocated_incoming_budget": allocation["O1"],
                                    "allocated_outgoing_budget": allocation["O2"],
                                    "allocated_diversification_budget": allocation["O3"],
                                    "allocated_value_budget": allocation["O4"],
                                    "original_label": label_lookup[address],
                                    **dict(zip(FEATURE_COLUMNS_132, adv_vector)),
                                }
                            )

                            if not args.dry_run:
                                adv_frame = pd.DataFrame(
                                    [adv_vector], columns=FEATURE_COLUMNS_132
                                )
                                adv_pred = int(model.predict(adv_frame)[0])
                                adv_prob = float(
                                    probability_for_phishing(model, adv_frame)[0]
                                )
                                success = clean_pred == 1 and adv_pred == 0
                                evaluation_success = True
                                if not cross_model_shape_checked:
                                    for check_name, check_model in models.items():
                                        check_prediction = check_model.predict(adv_frame)
                                        if len(check_prediction) != 1:
                                            raise ValueError(
                                                f"Could not score adversarial vector with {check_name}"
                                            )
                                    print(
                                        "Validated that an extracted adversarial 132-feature "
                                        "vector can be scored by every loaded model"
                                    )
                                    cross_model_shape_checked = True
                        except Exception as error:
                            if not extraction_success:
                                extraction_failures += 1
                            else:
                                evaluation_failures += 1
                            warnings.warn(
                                f"Attack failed for {model_name}/{operator}/"
                                f"allocation={combined_allocation}/budget={budget}/"
                                f"{address}: {error}"
                            )

                        result_rows.append(
                            {
                                "model": model_name,
                                "operator": operator,
                                "strategy": args.strategy,
                                "budget": budget,
                                "requested_budget": budget,
                                "time_mode": args.time_mode,
                                "combined_allocation": combined_allocation,
                                "allocated_incoming_budget": allocation["O1"],
                                "allocated_outgoing_budget": allocation["O2"],
                                "allocated_diversification_budget": allocation["O3"],
                                "allocated_value_budget": allocation["O4"],
                                "address": address,
                                "true_label": label_lookup[address],
                                "clean_pred": clean_pred,
                                "adv_pred": adv_pred,
                                "clean_phishing_prob": clean_prob,
                                "adv_phishing_prob": adv_prob,
                                "success": success,
                                **costs,
                                "l0_feature_delta": l0,
                                "l1_feature_delta": l1,
                                "l2_feature_delta": l2,
                                "number_of_changed_features": l0,
                                "one_way_constraint_violations": violations,
                                "extraction_success": extraction_success,
                                "evaluation_success": evaluation_success,
                                "outgoing_value_warning": warning,
                                "allocation_mode": allocation_mode,
                            }
                        )

                # Keep full experiments memory-bounded. Histories are reloaded for
                # the second model when necessary instead of retaining thousands of
                # potentially large raw JSON responses in memory.
                history_cache.pop(address, None)

    results = pd.DataFrame(result_rows, columns=ATTACK_RESULT_COLUMNS)
    results.to_csv(args.output_dir / "attack_results.csv", index=False)
    if results.empty:
        raise ValueError("No eligible targets/attack configurations were generated")
    if int(results["one_way_constraint_violations"].sum()) != 0:
        raise ValueError("One-way constraint violations must be zero")
    if not results["extraction_success"].all():
        raise ValueError(f"Feature extraction failed for {extraction_failures} attacks")
    if not args.dry_run and not results["evaluation_success"].all():
        raise ValueError(f"Model evaluation failed for {evaluation_failures} attacks")

    actual_tx_sanity = (
        results.groupby(
            ["model", "operator", "combined_allocation", "budget"],
            as_index=False,
        )["actual_added_tx_count"]
        .mean()
        .rename(columns={"actual_added_tx_count": "avg_actual_added_tx_count"})
    )
    print("\nSanity summary: average actual generated transactions")
    print(
        actual_tx_sanity.to_string(
            index=False, float_format=lambda value: f"{value:.3f}"
        )
    )
    delta_sanity = (
        results.assign(
            weighted_delta_seconds=(
                results["avg_sampled_delta_seconds"]
                * results["actual_added_tx_count"]
            )
        )
        .groupby(["operator", "combined_allocation"], as_index=False)
        .agg(
            total_weighted_delta_seconds=("weighted_delta_seconds", "sum"),
            total_generated_transactions=("actual_added_tx_count", "sum"),
        )
    )
    delta_sanity["avg_sampled_delta_seconds"] = (
        delta_sanity["total_weighted_delta_seconds"]
        / delta_sanity["total_generated_transactions"]
    )
    print("\nSanity summary: average sampled delta seconds by operator")
    print(
        delta_sanity[
            ["operator", "combined_allocation", "avg_sampled_delta_seconds"]
        ].to_string(
            index=False, float_format=lambda value: f"{value:.3f}"
        )
    )

    attack_summary, cost_summary = build_attack_summaries(
        results, test_phishing_target_count
    )
    attack_summary.to_csv(args.output_dir / "attack_summary.csv", index=False)
    cost_summary.to_csv(args.output_dir / "attack_cost_summary.csv", index=False)
    write_latex_tables(attack_summary, cost_summary, args.output_dir)
    write_paper_summary(
        attack_summary,
        cost_summary,
        args.output_dir,
        max_targets=args.max_targets,
        force_full_budget=args.force_full_budget,
        time_mode=args.time_mode,
    )
    create_figures(attack_summary, cost_summary, args.output_dir)

    print(f"No NaN/Inf in extracted adversarial feature vectors: validated")
    print("One-way constraint violations: 0")
    print(f"Outgoing balance-proxy warnings: {balance_warning_count}")
    print("\nAttack summary:")
    print(
        attack_summary.to_string(
            index=False, float_format=lambda value: f"{value:.6f}"
        )
    )
    print(f"\nSaved Section 5.3 behavior-attack outputs to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
