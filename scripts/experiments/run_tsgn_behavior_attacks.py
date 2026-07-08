#!/usr/bin/env python3
# KamiPan Lab 2026
"""Attack the reproducible Handcrafted Temporal-TSGN detector branch.

The upstream TSGN repository contains graph construction and representation
code, but no saved downstream classifier checkpoint or reusable per-sample
inference entry point. This adapter reproduces the released Handcrafted TN +
Temporal-TSGN branch exactly at the algorithm level, then trains it on the
saved Section 5.1 split. It reuses the Section 5.3
transaction generator and recomputes graph features after appending
transactions. No 132-dimensional feature vector or adversarial training data
is used.
"""

import argparse
import csv
import hashlib
import importlib
import json
import math
import os
import sys
import tempfile
import warnings
from decimal import Decimal, InvalidOperation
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
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for import_path in (SCRIPT_DIR, REPO_ROOT):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from analyze_feature_importance import resolve_split_addresses  # noqa: E402
from extract_features import (  # noqa: E402
    _prepare_transactions,
    _transaction_rows,
    read_transactions_from_file,
)
from run_behavior_attacks import (  # noqa: E402
    ALLOWED_OPERATORS,
    append_normal_transactions,
    estimate_benign_behavior,
    generate_transactions,
    generated_costs,
    history_metadata,
    infer_observation_timestamp,
    load_history,
    parse_budgets,
    parse_csv_choices,
    resolve_raw_directories,
    stable_rng,
)
from train_clean_baselines import load_dataset  # noqa: E402


BASELINE_MODEL_ID = "adapted_handcrafted_temporal_tsgn"
BASELINE_DETECTOR_LABEL = "Adapted Handcrafted Temporal-TSGN"
# The versioned prefix deliberately invalidates feature/model caches produced by
# the former approximate implementation.
BASELINE_FILE_PREFIX = "adapted_handcrafted_temporal_tsgn_exact_v1"
ORIGINAL_RF_CONFIGURATION = {
    "estimator": "RandomForestClassifier",
    "random_state": 1,
    "class_weight": None,
    "param_grid": {"n_estimators": [20, 50, 100, 200]},
    "cv": 10,
    "grid_search_n_jobs": -1,
    "return_train_score": True,
    "remaining_parameters": "scikit-learn RandomForestClassifier defaults",
}

GRAPH_FEATURE_COLUMNS = [
    *(f"tn_{index}" for index in range(1, 11)),
    *(f"temporal_tsgn_{index}" for index in range(1, 11)),
]
RESULT_COLUMNS = [
    "model",
    "operator",
    "strategy",
    "budget",
    "combined_allocation",
    "address",
    "true_label",
    "clean_pred",
    "adv_pred",
    "clean_phishing_prob",
    "adv_phishing_prob",
    "probability_drop",
    "success",
    "actual_added_tx_count",
    "auxiliary_address_count",
    "total_transferred_value_eth",
    "attack_start_timestamp",
    "first_generated_timestamp",
    "last_generated_timestamp",
    "attack_time_span_seconds",
    "clean_tn_nodes",
    "clean_tn_edges",
    "clean_tsgn_nodes",
    "clean_tsgn_edges",
    "adv_tn_nodes",
    "adv_tn_edges",
    "adv_tsgn_nodes",
    "adv_tsgn_edges",
    "large_graph_approximation_used",
    "evaluation_success",
]
SUMMARY_COLUMNS = [
    "model",
    "operator",
    "strategy",
    "budget",
    "combined_allocation",
    "full_test_phishing_targets",
    "test_phishing_targets",
    "evaluated_test_phishing_targets",
    "eligible_targets",
    "successful_attacks",
    "conditional_ASR",
    "global_ASR",
    "clean_phishing_recall",
    "adversarial_phishing_recall",
    "avg_clean_phishing_prob",
    "avg_adv_phishing_prob",
    "avg_probability_drop",
    "debug_subset",
]
GENERATED_COLUMNS = [
    "address",
    "model",
    "operator",
    "strategy",
    "budget",
    "combined_allocation",
    "synthetic_tx_id",
    "from_address",
    "to_address",
    "value_wei",
    "value_eth",
    "time_mode",
    "original_observation_timestamp",
    "latest_original_tx_timestamp",
    "attack_start_timestamp",
    "sampled_delta_seconds",
    "generated_timestamp",
    "applied_component",
    "value_mode",
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_csv", type=Path, required=True)
    parser.add_argument("--raw_tx_path", type=Path, required=True)
    parser.add_argument("--tsgn_dir", type=Path, required=True)
    parser.add_argument("--ml_attack_dir", type=Path, required=True)
    parser.add_argument("--split_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--comparison_output_dir", type=Path)
    parser.add_argument(
        "--operators", default="incoming,outgoing,diversification,value,combined"
    )
    parser.add_argument(
        "--strategy", choices=("benign_sampling",), default="benign_sampling"
    )
    parser.add_argument("--budgets", default="1,2,5,10,20,50,100")
    parser.add_argument(
        "--time_mode",
        choices=("append_after_observation",),
        default="append_after_observation",
    )
    parser.add_argument(
        "--combined_allocation",
        choices=("equal", "effectiveness_guided"),
        default="effectiveness_guided",
    )
    parser.add_argument("--max_aux_addresses", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_targets", type=int)
    parser.add_argument(
        "--max_train_samples",
        type=int,
        help="Debug-only cap for clean training graphs; omit for paper results.",
    )
    parser.add_argument("--force_retrain", action="store_true")
    parser.add_argument("--force_recompute_features", action="store_true")
    parser.add_argument("--save_graph_inputs", action="store_true")
    args = parser.parse_args()
    try:
        args.operators = parse_csv_choices(
            args.operators, ALLOWED_OPERATORS, "--operators"
        )
        args.budgets = parse_budgets(args.budgets)
    except argparse.ArgumentTypeError as error:
        parser.error(str(error))
    for name in (
        "max_aux_addresses",
    ):
        if getattr(args, name) < 1:
            parser.error(f"--{name} must be positive")
    if args.max_targets is not None and args.max_targets < 1:
        parser.error("--max_targets must be positive")
    if args.max_train_samples is not None and args.max_train_samples < 2:
        parser.error("--max_train_samples must be at least 2")
    args.input_csv = args.input_csv.resolve()
    args.raw_tx_path = args.raw_tx_path.resolve()
    args.tsgn_dir = args.tsgn_dir.resolve()
    args.ml_attack_dir = args.ml_attack_dir.resolve()
    args.split_dir = args.split_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    if args.comparison_output_dir is None:
        args.comparison_output_dir = (
            args.output_dir.parent
            / "ml_vs_temporal_tsgn_graph_feature_baseline"
        )
    args.comparison_output_dir = args.comparison_output_dir.resolve()
    return args


def resolve_tsgn_code_dir(path):
    candidates = [path, path / "TSGN-master"]
    for candidate in candidates:
        if (candidate / "Module.py").exists() and (
            candidate / "classification.py"
        ).exists():
            return candidate
    raise FileNotFoundError(
        f"Could not locate Module.py and classification.py below {path}"
    )


def load_tsgn_modules(tsgn_dir):
    code_dir = resolve_tsgn_code_dir(tsgn_dir)
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))
    try:
        nx = importlib.import_module("networkx")
    except ImportError as error:
        raise RuntimeError(
            "TSGN requires networkx==2.8.x, which is declared by its README but "
            "is not installed. Install it before running inference."
        ) from error
    module = importlib.import_module("Module")
    classification = importlib.import_module("classification")
    return code_dir, nx, module, classification


def normalize_tn_rows(address, normal_data):
    """Convert Etherscan normal transactions without changing source row order.

    ``Module.read_Tgraph`` iterates over CSV rows exactly as stored.  In
    particular, its ``DiGraph`` lets a later repeated (from, to) row overwrite
    an earlier one.  Sorting here would therefore change the released
    algorithm.  Generated attack rows are appended by the attack generator, so
    preserving row order also preserves append-only evaluation semantics.
    """
    rows = []
    transactions = _prepare_transactions(address, normal_data)
    for transaction in transactions:
        sender = transaction["sender"]
        receiver = transaction["receiver"]
        if not sender or not receiver:
            continue
        rows.append(
            {
                "from": str(sender).lower(),
                "to": str(receiver).lower(),
                "value": float(transaction["amount"]) / 1e18,
                "timestamp": int(transaction["timestamp"] or 0),
            }
        )
    return rows


TRANSACTION_SCOPES = ("normal", "normal_internal", "normal_internal_token")
TOKEN_ACTION_DIRECTORIES = {
    "erc20": "erc20_token_transactions",
    "erc721": "erc721_token_transactions",
    "erc1155": "erc1155_token_transactions",
}
NULL_ACCOUNT_ADDRESS = "0x0000000000000000000000000000000000000000"


def graph_account_addresses(addresses):
    """Exclude the null sink, which is not an Ethereum EOA or contract account."""
    return [
        address
        for address in addresses
        if str(address).strip().lower() != NULL_ACCOUNT_ADDRESS
    ]


def resolve_token_directories(raw_tx_path):
    """Resolve the three Etherscan token-transfer directories."""
    root = Path(raw_tx_path).resolve()
    if root.name in {"normal_transactions", "internal_transactions"}:
        root = root.parent
    directories = {
        token_type: root / directory
        for token_type, directory in TOKEN_ACTION_DIRECTORIES.items()
    }
    missing = [str(path) for path in directories.values() if not path.is_dir()]
    if missing:
        raise FileNotFoundError(
            "normal_internal_token requires all token directories; missing: "
            + ", ".join(missing)
        )
    return directories


def load_token_histories(address, token_directories):
    return {
        token_type: read_transactions_from_file(address, directory)
        for token_type, directory in token_directories.items()
    }


def token_history_coverage(addresses, token_directories):
    """Return file coverage without reading every response into memory."""
    addresses = [str(address).strip().lower() for address in addresses]
    report = {"required_address_count": len(addresses), "token_types": {}}
    complete = True
    for token_type, directory in token_directories.items():
        missing = [
            address
            for address in addresses
            if not (directory / f"{address}.json").is_file()
        ]
        errors = [
            address
            for address in addresses
            if (directory / f"{address}.error.txt").is_file()
            and not (directory / f"{address}.json").is_file()
        ]
        report["token_types"][token_type] = {
            "directory": str(directory),
            "available": len(addresses) - len(missing),
            "missing": len(missing),
            "errors_without_json": len(errors),
            "missing_examples": missing[:10],
        }
        complete = complete and not missing
    report["complete"] = complete
    return report


def _safe_decimal(value, default=Decimal(0)):
    try:
        result = Decimal(str(value))
        return result if result.is_finite() else default
    except (InvalidOperation, TypeError, ValueError):
        return default


def normalize_token_rows(address, token_histories):
    """Convert Etherscan token events to the paper's homogeneous edge schema.

    ERC20 amounts are converted from integer base units using ``tokenDecimal``.
    ERC721 transfers carry one token unit per event. ERC1155 uses
    ``tokenValue``. This follows the paper's definition of edge weight as the
    number of transferred cryptocurrencies. The released repository does not
    publish its raw-token conversion code, so this conversion is explicit
    reimplementation policy rather than a verifiable released-code detail.
    """
    target = str(address).strip().lower()
    rows = []
    source_priorities = {"erc20": 2, "erc721": 3, "erc1155": 4}
    for token_type in ("erc20", "erc721", "erc1155"):
        data = token_histories.get(token_type, {"result": []})
        for index, transaction in enumerate(_transaction_rows(data)):
            if not isinstance(transaction, dict):
                continue
            sender = str(transaction.get("from", "")).strip().lower()
            receiver = str(transaction.get("to", "")).strip().lower()
            if not sender or not receiver or target not in (sender, receiver):
                continue
            try:
                timestamp = int(float(transaction.get("timeStamp", 0) or 0))
            except (TypeError, ValueError, OverflowError):
                timestamp = 0
            if token_type == "erc20":
                decimals = int(_safe_decimal(transaction.get("tokenDecimal", 0)))
                decimals = min(max(decimals, 0), 255)
                value = _safe_decimal(transaction.get("value", 0)) / (
                    Decimal(10) ** decimals
                )
            elif token_type == "erc721":
                value = Decimal(1)
            else:
                value = _safe_decimal(transaction.get("tokenValue", 0))
            rows.append(
                {
                    "from": sender,
                    "to": receiver,
                    "value": float(value),
                    "timestamp": timestamp,
                    "asset_type": token_type,
                    "contract_address": str(
                        transaction.get("contractAddress", "")
                    ).strip().lower(),
                    "source_priority": source_priorities[token_type],
                    "source_index": index,
                }
            )
    return rows


def normalize_scoped_tn_rows(
    address,
    normal_data,
    internal_data=None,
    transaction_scope="normal_internal",
    token_histories=None,
):
    """Build TN rows for one explicitly selected Ethereum transaction scope.

    The released graph files do not expose Etherscan's ``normal``/``internal``
    API split.  The paper instead describes a homogeneous transaction network
    containing ETH transfers and contract-triggered account interactions.  For
    the raw data available in this project, ``normal_internal`` is therefore
    the closest auditable scope: external and internal ETH-transfer records are
    merged into one chronological stream.  Ties retain source order and place
    the normal record before the internal record.

    ``normal`` deliberately preserves the historical released-adapter behavior
    byte-for-byte, including source row order.
    """
    if transaction_scope not in TRANSACTION_SCOPES:
        raise ValueError(
            f"transaction_scope must be one of {TRANSACTION_SCOPES}, got "
            f"{transaction_scope!r}"
        )
    normal_rows = normalize_tn_rows(address, normal_data)
    if transaction_scope == "normal":
        return normal_rows

    internal_rows = normalize_tn_rows(address, internal_data or {"result": []})
    tagged_rows = [
        (int(row["timestamp"]), 0, index, row)
        for index, row in enumerate(normal_rows)
    ]
    tagged_rows.extend(
        (int(row["timestamp"]), 1, index, row)
        for index, row in enumerate(internal_rows)
    )
    if transaction_scope == "normal_internal_token":
        tagged_rows.extend(
            (
                int(row["timestamp"]),
                int(row["source_priority"]),
                int(row["source_index"]),
                {
                    key: value
                    for key, value in row.items()
                    if key not in ("source_priority", "source_index")
                },
            )
            for row in normalize_token_rows(address, token_histories or {})
        )
    tagged_rows.sort(key=lambda item: item[:3])
    return [row for _, _, _, row in tagged_rows]


def build_tn_graph(rows, nx):
    graph = nx.DiGraph()
    start_timestamp = min((int(row["timestamp"]) for row in rows), default=0)
    for row in rows:
        graph.add_edge(
            row["from"],
            row["to"],
            weight=float(row["value"]),
            # Module.read_Tgraph subtracts the minimum timestamp before adding
            # edges.  The shift is ordering-invariant but retained for literal
            # released-code equivalence.
            timestamp=int(row["timestamp"]) - start_timestamp,
        )
    return graph


def build_temporal_tsgn(graph, module, nx):
    """Reproduce ``SGN.py`` lines 61-88, including isolated-node loops."""
    line = module.TTSGN(graph, conversion=False)
    # SGN.py adds a self-loop to every isolated transaction-node before node
    # relabelling.  Its loop weight is the log10 amount of the corresponding TN
    # edge, with a special zero case.
    for node in list(line.nodes()):
        if line.degree(node) == 0:
            weight = graph[node[0]][node[1]]["weight"]
            line.add_edge(
                node,
                node,
                weight=0 if weight == 0 else math.log10(weight),
            )
    return nx.convert_node_labels_to_integers(
        line, first_label=0, ordering="default"
    )


def extract_graph_features(
    address,
    normal_data,
    nx,
    module,
    classification,
):
    rows = normalize_tn_rows(address, normal_data)
    tn_graph = build_tn_graph(rows, nx)
    tsgn_graph = build_temporal_tsgn(tn_graph, module, nx)
    features = []
    for graph in (tn_graph, tsgn_graph):
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", category=FutureWarning, module=r"networkx\..*"
            )
            # No approximation is permitted: this is the released function.
            values = classification.character(graph)
        features.extend(float(value) for value in values)
    vector = np.asarray(features, dtype=float)
    if vector.shape != (20,) or not np.isfinite(vector).all():
        raise ValueError(
            f"Invalid Temporal-TSGN graph-feature baseline vector for {address}"
        )
    stats = {
        "tn_nodes": int(tn_graph.number_of_nodes()),
        "tn_edges": int(tn_graph.number_of_edges()),
        "tsgn_nodes": int(tsgn_graph.number_of_nodes()),
        "tsgn_edges": int(tsgn_graph.number_of_edges()),
        "large_graph_approximation_used": False,
    }
    return vector, stats, rows, tsgn_graph


def address_hash(addresses):
    payload = "\n".join(sorted(str(address).lower() for address in addresses))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def stratified_cap(addresses, label_lookup, maximum, seed):
    addresses = list(addresses)
    if maximum is None or len(addresses) <= maximum:
        return addresses
    selected = []
    labels = np.asarray([label_lookup[address] for address in addresses], dtype=int)
    rng = stable_rng(seed, "tsgn_train_cap")
    for label in sorted(set(labels)):
        positions = np.where(labels == label)[0]
        count = max(1, int(round(maximum * len(positions) / len(addresses))))
        count = min(count, len(positions))
        selected.extend(int(value) for value in rng.choice(positions, count, replace=False))
    if len(selected) > maximum:
        selected = selected[:maximum]
    return [addresses[index] for index in sorted(selected)]


def load_feature_cache(path):
    if not path.exists():
        return {}
    frame = pd.read_csv(path)
    required = {"address", *GRAPH_FEATURE_COLUMNS}
    if not required.issubset(frame.columns):
        return {}
    return {
        row["address"]: np.asarray(
            [float(row[column]) for column in GRAPH_FEATURE_COLUMNS], dtype=float
        )
        for _, row in frame.iterrows()
    }


def save_feature_cache(path, cache):
    rows = [
        {"address": address, **dict(zip(GRAPH_FEATURE_COLUMNS, vector))}
        for address, vector in sorted(cache.items())
    ]
    pd.DataFrame(rows, columns=["address", *GRAPH_FEATURE_COLUMNS]).to_csv(
        path, index=False
    )


def features_for_addresses(
    addresses,
    cache,
    normal_dir,
    internal_dir,
    nx,
    module,
    classification,
    args,
):
    vectors = []
    approximated = 0
    for position, address in enumerate(addresses, start=1):
        if address not in cache:
            normal_data, _ = load_history(address, normal_dir, internal_dir)
            vector, stats, _, _ = extract_graph_features(
                address,
                normal_data,
                nx,
                module,
                classification,
            )
            cache[address] = vector
            approximated += int(stats["large_graph_approximation_used"])
        vectors.append(cache[address])
        if position % 250 == 0:
            print(
                "  extracted/loaded clean Temporal-TSGN graph features: "
                f"{position}/{len(addresses)}"
            )
    return pd.DataFrame(vectors, index=addresses, columns=GRAPH_FEATURE_COLUMNS), approximated


def build_or_load_clean_model(
    train_addresses,
    label_lookup,
    feature_cache,
    normal_dir,
    internal_dir,
    nx,
    module,
    classification,
    args,
):
    selected_train = stratified_cap(
        sorted(train_addresses), label_lookup, args.max_train_samples, args.seed
    )
    train_hash = address_hash(selected_train)
    model_path = args.output_dir / f"{BASELINE_FILE_PREFIX}_clean_model.pkl"
    metadata_path = (
        args.output_dir / f"{BASELINE_FILE_PREFIX}_clean_model_metadata.json"
    )
    if model_path.exists() and metadata_path.exists() and not args.force_retrain:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (
            metadata.get("training_address_hash") == train_hash
            and metadata.get("random_forest_configuration")
            == ORIGINAL_RF_CONFIGURATION
        ):
            return joblib.load(model_path), metadata, selected_train

    train_features, approximate_count = features_for_addresses(
        selected_train,
        feature_cache,
        normal_dir,
        internal_dir,
        nx,
        module,
        classification,
        args,
    )
    train_labels = np.asarray([label_lookup[address] for address in selected_train])
    if len(set(train_labels)) != 2:
        raise ValueError(
            "Clean Temporal-TSGN graph-feature training set must contain both labels"
        )
    class_counts = pd.Series(train_labels).value_counts()
    if int(class_counts.min()) < ORIGINAL_RF_CONFIGURATION["cv"]:
        raise ValueError(
            "The released TSGN classifier uses cv=10, so every training class "
            "must contain at least 10 samples"
        )
    # Paper Sec. IV-C: concatenate TN and TSGN representations, then reduce the
    # concatenated vector to the dimensionality of the original TN vector.
    # Handcrafted TN has exactly 10 dimensions.
    component_count = 10
    if len(selected_train) <= component_count:
        raise ValueError("PCA requires more than 10 clean training samples")
    pipeline = Pipeline(
        [
            # The paper specifies concatenation -> PCA. classification.py then
            # applies StandardScaler immediately before RandomForest.
            ("pca", PCA(n_components=component_count)),
            ("scaler", StandardScaler()),
            (
                "classifier",
                GridSearchCV(
                    RandomForestClassifier(random_state=1),
                    param_grid={"n_estimators": [20, 50, 100, 200]},
                    cv=10,
                    n_jobs=-1,
                    return_train_score=True,
                ),
            ),
        ]
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")
        # Preserve GridSearchCV(n_jobs=-1) while using a thread backend in
        # restricted environments where process semaphores are unavailable.
        with joblib.parallel_backend("threading"):
            pipeline.fit(train_features, train_labels)
    metadata = {
        "model_name": BASELINE_DETECTOR_LABEL,
        "backend": "adapted_handcrafted_tn_plus_temporal_tsgn_pca_random_forest",
        "is_original_tsgn_model": False,
        "original_paper_branch": "Handcrafted with Temporal-TSGN",
        "fallback_baseline": False,
        "upstream_checkpoint_available": False,
        "training_source": "clean Section 5.1 training split only",
        "adversarial_training": False,
        "training_samples": len(selected_train),
        "training_address_hash": train_hash,
        "debug_sampled_training": args.max_train_samples is not None,
        "pca_components": component_count,
        "exact_handcrafted_features": True,
        "large_graph_training_approximations": 0,
        "pca_order": "concatenate -> PCA -> StandardScaler -> RandomForest",
        "feature_columns": GRAPH_FEATURE_COLUMNS,
        "random_seed": args.seed,
        "random_forest_configuration": ORIGINAL_RF_CONFIGURATION,
        "random_forest_best_params": pipeline.named_steps[
            "classifier"
        ].best_params_,
        "random_forest_best_cv_score": float(
            pipeline.named_steps["classifier"].best_score_
        ),
    }
    joblib.dump(pipeline, model_path)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return pipeline, metadata, selected_train


def tsgn_predict(model, frame):
    # NumPy 2.0 with the locally installed scikit-learn build can emit spurious
    # matmul overflow warnings even when the transformed PCA matrix is finite.
    # Validate the matrix explicitly before calling the classifier so a real
    # numerical failure still stops the experiment.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")
        transformed = model[:-1].transform(frame)
    transformed = np.asarray(transformed, dtype=float)
    if not np.isfinite(transformed).all():
        raise ValueError(
            "Temporal-TSGN graph-feature preprocessing produced NaN or infinite values"
        )
    classifier = model.named_steps["classifier"]
    predictions = np.asarray(classifier.predict(transformed), dtype=int)
    classes = list(model.named_steps["classifier"].classes_)
    if 1 not in classes:
        raise ValueError("Fallback graph-feature classifier has no phishing class")
    probabilities = classifier.predict_proba(transformed)[:, classes.index(1)]
    if not np.isfinite(probabilities).all():
        raise ValueError("Fallback graph-feature classifier produced invalid probabilities")
    return predictions, probabilities


def save_graph_files(base_dir, identifier, rows, graph, module):
    tn_dir = base_dir / "tn"
    tsgn_dir = base_dir / "temporal_tsgn"
    tn_dir.mkdir(parents=True, exist_ok=True)
    tsgn_dir.mkdir(parents=True, exist_ok=True)
    tn_path = tn_dir / f"{identifier}.csv"
    tsgn_path = tsgn_dir / f"{identifier}.csv"
    pd.DataFrame(rows, columns=["from", "to", "value", "timestamp"]).to_csv(
        tn_path, index=False
    )
    module.write_graph_to_csv(str(tsgn_path), graph)
    return tn_path, tsgn_path


def summarize_results(results, test_count, full_test_count, eligible_count, debug_subset):
    rows = []
    group_columns = ["model", "operator", "strategy", "budget", "combined_allocation"]
    for identity, frame in results.groupby(group_columns, dropna=False):
        successful = int(frame["success"].sum())
        rows.append(
            {
                **dict(zip(group_columns, identity)),
                "full_test_phishing_targets": full_test_count,
                "test_phishing_targets": full_test_count,
                "evaluated_test_phishing_targets": test_count,
                "eligible_targets": eligible_count,
                "successful_attacks": successful,
                "conditional_ASR": successful / eligible_count if eligible_count else 0.0,
                "global_ASR": successful / full_test_count if full_test_count else 0.0,
                "clean_phishing_recall": eligible_count / test_count if test_count else 0.0,
                "adversarial_phishing_recall": 1.0 - successful / eligible_count if eligible_count else 0.0,
                "avg_clean_phishing_prob": float(frame["clean_phishing_prob"].mean()),
                "avg_adv_phishing_prob": float(frame["adv_phishing_prob"].mean()),
                "avg_probability_drop": float(frame["probability_drop"].mean()),
                "debug_subset": bool(debug_subset),
            }
        )
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def latex_escape(value):
    replacements = {"_": r"\_", "&": r"\&", "%": r"\%", "#": r"\#"}
    return "".join(replacements.get(character, character) for character in str(value))


def write_tsgn_latex(summary, output_dir):
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{Append-only behavior attacks against Adapted Handcrafted Temporal-TSGN.}",
        r"\label{tab:temporal_tsgn_graph_feature_attacks}",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Operator & Budget & Test phish & Eligible & Success & Cond. ASR & Global ASR & Adv. recall & Prob. drop \\",
        r"\midrule",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"{latex_escape(row['operator'])} & {int(row['budget'])} & "
            f"{int(row['test_phishing_targets'])} & {int(row['eligible_targets'])} & "
            f"{int(row['successful_attacks'])} & {row['conditional_ASR']:.3f} & "
            f"{row['global_ASR']:.3f} & {row['adversarial_phishing_recall']:.3f} & "
            f"{row['avg_probability_drop']:.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    (
        output_dir
        / "latex_temporal_tsgn_graph_feature_attack_summary_table.tex"
    ).write_text(
        "\n".join(lines), encoding="utf-8"
    )


def write_tsgn_markdown(summary, metadata, output_dir, split_source):
    lines = [
        "# Adapted Handcrafted Temporal-TSGN Attack Summary",
        "",
        "All adversarial examples were produced by appending feasible normal transactions after both the frozen observation timestamp and the latest historical timestamp. Historical transactions were not edited, deleted, or reordered.",
        "",
        f"- Split source: `{split_source}`.",
        f"- Baseline name: **{BASELINE_DETECTOR_LABEL}**.",
        f"- Clean backend: `{metadata['backend']}`.",
        "- This reproduces the paper's Handcrafted TN + Temporal-TSGN branch; it is not the paper's best-performing DiffPool branch.",
        f"- Clean training samples: {metadata['training_samples']}.",
        f"- Debug sampled training: {metadata['debug_sampled_training']}.",
        "- Benign sampling source: benign accounts in the training split only.",
        "- Baseline inference input: recomputed TN plus Temporal-TSGN graph features; the 132 ML features are never used.",
        "- Upstream limitation: the bundled repository provides neither the PCA/feature-fusion script nor a saved downstream checkpoint. PCA follows Section IV-C (concatenate, then reduce to the TN dimension), followed by classification.py's StandardScaler and Random Forest.",
        "",
        "## Results",
        "",
    ]
    if summary.empty:
        lines.append("No eligible clean-correct phishing targets were available.")
    else:
        for _, row in summary.iterrows():
            lines.append(
                f"- {row['operator']}, budget {int(row['budget'])}: conditional ASR "
                f"{row['conditional_ASR']:.3f}, global ASR {row['global_ASR']:.3f}, "
                f"adversarial phishing recall {row['adversarial_phishing_recall']:.3f}."
            )
    lines.extend(
        [
            "",
            "Debug-subset outputs must not be copied into the paper. Run without `--max_targets` and `--max_train_samples` for final reporting.",
            "",
        ]
    )
    (
        output_dir / "temporal_tsgn_graph_feature_attack_summary.md"
    ).write_text(
        "\n".join(lines), encoding="utf-8"
    )


def comparison_rows(ml_attack_dir, tsgn_summary):
    ml_path = ml_attack_dir / "attack_summary.csv"
    if not ml_path.exists():
        raise FileNotFoundError(ml_path)
    ml = pd.read_csv(ml_path)
    ml = ml[ml["strategy"] == "benign_sampling"].copy()
    ml["detector"] = ml["model"].map(
        {"xgboost": "XGBoost", "lightgbm": "LightGBM"}
    )
    ml["adversarial_phishing_recall"] = ml.get(
        "adv_phishing_recall", 1.0 - ml["conditional_ASR"]
    )
    ml["avg_probability_drop"] = ml.get("avg_prob_drop", np.nan)
    keep = [
        "detector",
        "operator",
        "strategy",
        "budget",
        "test_phishing_targets",
        "eligible_targets",
        "successful_attacks",
        "conditional_ASR",
        "global_ASR",
        "adversarial_phishing_recall",
        "avg_probability_drop",
    ]
    ml = ml[keep]
    baseline = tsgn_summary.copy()
    baseline["detector"] = BASELINE_DETECTOR_LABEL
    baseline = baseline[keep]
    return pd.concat([ml, baseline], ignore_index=True).sort_values(
        ["operator", "detector", "budget"]
    )


def write_comparison_outputs(comparison, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(
        output_dir
        / "ml_vs_temporal_tsgn_graph_feature_attack_summary.csv",
        index=False,
    )
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{Conditional behavior-attack ASR for ML detectors and Adapted Handcrafted Temporal-TSGN.}",
        r"\label{tab:ml_vs_temporal_tsgn_graph_feature_attacks}",
        r"\begin{tabular}{lllrrrr}",
        r"\toprule",
        r"Detector & Operator & Budget & Eligible & Cond. ASR & Global ASR & Adv. recall \\",
        r"\midrule",
    ]
    for _, row in comparison.iterrows():
        lines.append(
            f"{latex_escape(row['detector'])} & {latex_escape(row['operator'])} & "
            f"{int(row['budget'])} & {int(row['eligible_targets'])} & "
            f"{row['conditional_ASR']:.3f} & {row['global_ASR']:.3f} & "
            f"{row['adversarial_phishing_recall']:.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    (
        output_dir / "latex_ml_vs_temporal_tsgn_graph_feature_table.tex"
    ).write_text(
        "\n".join(lines), encoding="utf-8"
    )

    operators = [
        operator
        for operator in ("incoming", "outgoing", "diversification", "value", "combined")
        if operator in set(comparison["operator"])
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.0), sharey=True)
    axes = np.asarray(axes).reshape(-1)
    colors = {
        "XGBoost": "#4C78A8",
        "LightGBM": "#F58518",
        BASELINE_DETECTOR_LABEL: "#54A24B",
    }
    for axis, operator in zip(axes, operators):
        selected = comparison[comparison["operator"] == operator]
        for detector, frame in selected.groupby("detector"):
            frame = frame.groupby("budget", as_index=False)["conditional_ASR"].mean()
            axis.plot(
                frame["budget"],
                frame["conditional_ASR"],
                marker="o",
                linewidth=1.8,
                color=colors.get(detector, "#777777"),
                label=detector,
            )
        axis.set_title(operator.title())
        axis.set_xlabel("Transaction budget")
        axis.grid(True, alpha=0.25)
    for axis in axes[:3]:
        axis.set_ylabel("Conditional ASR")
    for axis in axes[len(operators):]:
        axis.axis("off")
    legend_by_label = {}
    for axis in axes[: len(operators)]:
        handles, labels = axis.get_legend_handles_labels()
        legend_by_label.update(dict(zip(labels, handles)))
    ordered_labels = [
        detector
        for detector in ("XGBoost", "LightGBM", BASELINE_DETECTOR_LABEL)
        if detector in legend_by_label
    ]
    fig.legend(
        [legend_by_label[label] for label in ordered_labels],
        ordered_labels,
        loc="lower center",
        ncol=3,
        frameon=False,
    )
    fig.suptitle(
        "Behavior-level attack ASR: ML versus Adapted Handcrafted Temporal-TSGN"
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(
        output_dir
        / "figure_ml_vs_temporal_tsgn_graph_feature_asr_vs_budget.png",
        dpi=300,
    )
    fig.savefig(
        output_dir
        / "figure_ml_vs_temporal_tsgn_graph_feature_asr_vs_budget.pdf"
    )
    plt.close(fig)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    code_dir, nx, module, classification = load_tsgn_modules(args.tsgn_dir)
    print(f"Upstream TSGN graph-mapping code: {code_dir}")
    print(
        "ADAPTED PAPER BRANCH: exact Handcrafted TN + Temporal-TSGN graph "
        "features with the released Random Forest configuration"
    )

    addresses, labels, ml_features, _, _, _ = load_dataset(args.input_csv)
    label_lookup = dict(zip(addresses, labels.astype(int)))
    train_addresses, test_addresses, split_source = resolve_split_addresses(
        addresses, labels, args.split_dir, args.split_dir, args.seed
    )
    normal_dir, internal_dir = resolve_raw_directories(args.raw_tx_path)
    observation_timestamp = infer_observation_timestamp(
        addresses, ml_features, normal_dir, internal_dir
    )
    benign_train = sorted(
        address for address in train_addresses if label_lookup[address] == 0
    )
    sampler, benign_metadata = estimate_benign_behavior(
        benign_train, normal_dir, observation_timestamp
    )
    (args.output_dir / "benign_behavior_statistics.json").write_text(
        json.dumps(benign_metadata, indent=2), encoding="utf-8"
    )

    cache_path = args.output_dir / f"{BASELINE_FILE_PREFIX}_clean_graph_features.csv"
    feature_cache = (
        {} if args.force_recompute_features else load_feature_cache(cache_path)
    )
    model, model_metadata, selected_train = build_or_load_clean_model(
        train_addresses,
        label_lookup,
        feature_cache,
        normal_dir,
        internal_dir,
        nx,
        module,
        classification,
        args,
    )
    print(
        f"Clean {BASELINE_DETECTOR_LABEL} trained/loaded with "
        f"{len(selected_train)} training addresses"
    )

    full_test_phishing = sorted(
        address for address in test_addresses if label_lookup[address] == 1
    )
    candidate_phishing = full_test_phishing
    debug_subset = args.max_targets is not None or args.max_train_samples is not None
    if args.max_targets is not None and len(candidate_phishing) > args.max_targets:
        rng = stable_rng(args.seed, "temporal_tsgn_graph_feature_target_smoke")
        positions = np.sort(
            rng.choice(len(candidate_phishing), args.max_targets, replace=False)
        )
        candidate_phishing = [candidate_phishing[int(position)] for position in positions]
    clean_features, clean_approximation_count = features_for_addresses(
        candidate_phishing,
        feature_cache,
        normal_dir,
        internal_dir,
        nx,
        module,
        classification,
        args,
    )
    save_feature_cache(cache_path, feature_cache)
    clean_predictions, clean_probabilities = tsgn_predict(model, clean_features)
    clean_prob_lookup = dict(zip(candidate_phishing, clean_probabilities))
    clean_pred_lookup = dict(zip(candidate_phishing, clean_predictions))
    eligible = [
        address for address in candidate_phishing if clean_pred_lookup[address] == 1
    ]
    print(
        f"Test phishing candidates: {len(candidate_phishing)} "
        f"(full split={len(full_test_phishing)}); clean-correct eligible={len(eligible)}"
    )

    generated_path = (
        args.output_dir
        / "temporal_tsgn_graph_feature_generated_transactions.csv"
    )
    generated_file = generated_path.open("w", encoding="utf-8", newline="")
    generated_writer = csv.DictWriter(generated_file, fieldnames=GENERATED_COLUMNS)
    generated_writer.writeheader()
    result_rows = []
    graph_manifest = []
    graph_input_root = args.output_dir / "graph_inputs"

    try:
        for target_index, address in enumerate(eligible, start=1):
            normal_data, internal_data = load_history(address, normal_dir, internal_dir)
            metadata = history_metadata(address, normal_data, internal_data)
            clean_vector, clean_stats, clean_rows, clean_tsgn_graph = extract_graph_features(
                address,
                normal_data,
                nx,
                module,
                classification,
            )
            if args.save_graph_inputs:
                tn_path, tsgn_path = save_graph_files(
                    graph_input_root / "clean",
                    hashlib.sha256(address.encode()).hexdigest()[:16],
                    clean_rows,
                    clean_tsgn_graph,
                    module,
                )
                graph_manifest.append(
                    {
                        "address": address,
                        "operator": "clean",
                        "budget": 0,
                        "tn_path": str(tn_path),
                        "temporal_tsgn_path": str(tsgn_path),
                    }
                )
            for operator in args.operators:
                combined_allocation = (
                    args.combined_allocation
                    if operator == "combined"
                    else "not_applicable"
                )
                for budget in args.budgets:
                    generated, _, _ = generate_transactions(
                        address=address,
                        model_name=BASELINE_MODEL_ID,
                        operator=operator,
                        strategy=args.strategy,
                        budget=budget,
                        max_aux_addresses=args.max_aux_addresses,
                        seed=args.seed,
                        history_latest_timestamp=metadata["latest_timestamp"],
                        observation_timestamp=observation_timestamp,
                        sampler=sampler,
                        shap_weights={"O1": 1, "O2": 1, "O3": 1, "O4": 1},
                        combined_allocation=combined_allocation,
                        time_mode=args.time_mode,
                    )
                    timestamps = [int(tx["generated_timestamp"]) for tx in generated]
                    if not timestamps or any(
                        timestamp <= observation_timestamp
                        or timestamp <= metadata["latest_timestamp"]
                        for timestamp in timestamps
                    ):
                        raise AssertionError("Generated transaction was not append-only")
                    if any(
                        later <= earlier
                        for earlier, later in zip(timestamps, timestamps[1:])
                    ):
                        raise AssertionError("Generated timestamps are not strictly increasing")
                    for transaction in generated:
                        value_wei = float(transaction["value"])
                        generated_writer.writerow(
                            {
                                "address": address,
                                "model": BASELINE_MODEL_ID,
                                "operator": operator,
                                "strategy": args.strategy,
                                "budget": budget,
                                "combined_allocation": combined_allocation,
                                "synthetic_tx_id": transaction["synthetic_tx_id"],
                                "from_address": transaction["from"],
                                "to_address": transaction["to"],
                                "value_wei": int(value_wei),
                                "value_eth": value_wei / 1e18,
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
                                "applied_component": transaction["applied_component"],
                                "value_mode": transaction["value_mode"],
                            }
                        )
                    adversarial_normal = append_normal_transactions(normal_data, generated)
                    adv_vector, adv_stats, adv_rows, adv_tsgn_graph = extract_graph_features(
                        address,
                        adversarial_normal,
                        nx,
                        module,
                        classification,
                    )
                    adv_frame = pd.DataFrame([adv_vector], columns=GRAPH_FEATURE_COLUMNS)
                    adv_predictions, adv_probabilities = tsgn_predict(model, adv_frame)
                    adv_probability = float(adv_probabilities[0])
                    adv_prediction = int(adv_predictions[0])
                    costs = generated_costs(generated)
                    if args.save_graph_inputs:
                        identifier = hashlib.sha256(
                            f"{address}|{operator}|{budget}|{combined_allocation}".encode()
                        ).hexdigest()[:20]
                        tn_path, tsgn_path = save_graph_files(
                            graph_input_root / "adversarial",
                            identifier,
                            adv_rows,
                            adv_tsgn_graph,
                            module,
                        )
                        graph_manifest.append(
                            {
                                "address": address,
                                "operator": operator,
                                "budget": budget,
                                "tn_path": str(tn_path),
                                "temporal_tsgn_path": str(tsgn_path),
                            }
                        )
                    result_rows.append(
                        {
                            "model": BASELINE_MODEL_ID,
                            "operator": operator,
                            "strategy": args.strategy,
                            "budget": budget,
                            "combined_allocation": combined_allocation,
                            "address": address,
                            "true_label": 1,
                            "clean_pred": int(clean_pred_lookup[address]),
                            "adv_pred": adv_prediction,
                            "clean_phishing_prob": float(clean_prob_lookup[address]),
                            "adv_phishing_prob": adv_probability,
                            "probability_drop": float(
                                clean_prob_lookup[address] - adv_probability
                            ),
                            "success": bool(adv_prediction == 0),
                            "actual_added_tx_count": len(generated),
                            "auxiliary_address_count": costs[
                                "auxiliary_address_count"
                            ],
                            "total_transferred_value_eth": costs[
                                "total_transferred_value"
                            ]
                            / 1e18,
                            "attack_start_timestamp": generated[0][
                                "attack_start_timestamp"
                            ],
                            "first_generated_timestamp": min(timestamps),
                            "last_generated_timestamp": max(timestamps),
                            "attack_time_span_seconds": max(timestamps) - min(timestamps),
                            "clean_tn_nodes": clean_stats["tn_nodes"],
                            "clean_tn_edges": clean_stats["tn_edges"],
                            "clean_tsgn_nodes": clean_stats["tsgn_nodes"],
                            "clean_tsgn_edges": clean_stats["tsgn_edges"],
                            "adv_tn_nodes": adv_stats["tn_nodes"],
                            "adv_tn_edges": adv_stats["tn_edges"],
                            "adv_tsgn_nodes": adv_stats["tsgn_nodes"],
                            "adv_tsgn_edges": adv_stats["tsgn_edges"],
                            "large_graph_approximation_used": bool(
                                clean_stats["large_graph_approximation_used"]
                                or adv_stats["large_graph_approximation_used"]
                            ),
                            "evaluation_success": True,
                        }
                    )
            print(
                "  attacked eligible Temporal-TSGN graph-feature targets: "
                f"{target_index}/{len(eligible)}"
            )
    finally:
        generated_file.close()

    results = pd.DataFrame(result_rows, columns=RESULT_COLUMNS)
    results.to_csv(
        args.output_dir / "temporal_tsgn_graph_feature_attack_results.csv",
        index=False,
    )
    summary = summarize_results(
        results,
        len(candidate_phishing),
        len(full_test_phishing),
        len(eligible),
        debug_subset,
    )
    summary.to_csv(
        args.output_dir / "temporal_tsgn_graph_feature_attack_summary.csv",
        index=False,
    )
    if graph_manifest:
        pd.DataFrame(graph_manifest).to_csv(
            args.output_dir / "temporal_tsgn_graph_input_manifest.csv", index=False
        )
    model_metadata["clean_test_phishing_candidates"] = len(candidate_phishing)
    model_metadata["full_test_phishing_targets"] = len(full_test_phishing)
    model_metadata["clean_correct_eligible_targets"] = len(eligible)
    model_metadata["clean_test_large_graph_approximations"] = clean_approximation_count
    write_tsgn_latex(summary, args.output_dir)
    write_tsgn_markdown(summary, model_metadata, args.output_dir, split_source)
    comparison = comparison_rows(args.ml_attack_dir, summary)
    write_comparison_outputs(comparison, args.comparison_output_dir)

    print(
        f"Temporal-TSGN graph-feature attack rows: {len(results)}; "
        f"summary rows: {len(summary)}"
    )
    print(f"Saved adapted graph-feature outputs to {args.output_dir}")
    print(f"Saved ML-vs-adapted comparison to {args.comparison_output_dir}")
    if debug_subset:
        print("WARNING: debug subset active; these values are not paper results")


if __name__ == "__main__":
    main()
