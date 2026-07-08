#!/usr/bin/env python3
# KamiPan Lab 2026
"""Train and attack an inductive star-form Temporal-TSGN + DiffPool adaptation.

This script deliberately does not use the 132 behavioral feature values.  It
builds a target-centred external+internal ETH-transaction TN and its released-code
Temporal-TSGN, trains a dual-branch DiffPool detector on the saved training
split, selects a checkpoint using a training-only validation split, freezes the
checkpoint, and evaluates append-only behavior attacks.

This is an inductive adaptation, not an exact reproduction of the original
TSGN DiffPool result.
"""

import argparse
import contextlib
import csv
import hashlib
import json
import math
import os
import random
import sys
import tempfile
import time
import warnings
from collections import OrderedDict
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "eth_phishing_matplotlib")
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for import_path in (SCRIPT_DIR, REPO_ROOT):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from analyze_feature_importance import resolve_split_addresses  # noqa: E402
from extract_features import read_transactions_from_file  # noqa: E402
from run_behavior_attacks import (  # noqa: E402
    ALLOWED_OPERATORS,
    append_normal_transactions,
    estimate_benign_behavior,
    generate_transactions,
    generated_costs,
    history_metadata,
    load_history,
    parse_budgets,
    parse_csv_choices,
    resolve_raw_directories,
    stable_rng,
)
from run_graph2vec_behavior_attacks import (  # noqa: E402
    TOPOLOGY_AWARE_STRATEGY,
    choose_debug_test_addresses,
    load_address_labels,
    resolve_observation_timestamp,
    topology_aware_transactions,
)
from run_tsgn_behavior_attacks import (  # noqa: E402
    address_hash,
    build_temporal_tsgn,
    build_tn_graph,
    graph_account_addresses,
    latex_escape,
    load_token_histories,
    load_tsgn_modules,
    normalize_scoped_tn_rows,
    resolve_token_directories,
    stratified_cap,
    token_history_coverage,
    TRANSACTION_SCOPES,
)


MODEL_ID = "inductive_star_temporal_tsgn_diffpool"
DETECTOR_LABEL = "Inductive star-form Temporal-TSGN + DiffPool adaptation"
GRAPH_CACHE_SCHEMA_VERSION = "star_tn_temporal_tsgn_native_token_arrays_v5"
FIRST_POOL_CLUSTERS = 750
SECOND_POOL_CLUSTERS = 188
HIDDEN_CHANNELS = 64
EMBEDDING_DIMENSION = 64
NORMALIZATION_VERSION = "masked_arithmetic_batch_norm_v4"
NODE_FEATURE_TRANSFORMS = ("raw", "log1p")

ATTACK_RESULT_COLUMNS = [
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
    "total_incoming_value_eth",
    "total_outgoing_value_eth",
    "total_transferred_value_eth",
    "attack_start_timestamp",
    "first_generated_timestamp",
    "last_generated_timestamp",
    "attack_time_span_seconds",
    "tn_nodes",
    "temporal_tsgn_nodes",
    "evaluation_success",
]

ATTACK_SUMMARY_COLUMNS = [
    "model",
    "operator",
    "strategy",
    "budget",
    "combined_allocation",
    "test_phishing_targets",
    "eligible_targets",
    "successful_attacks",
    "conditional_ASR",
    "global_ASR",
    "common_target_count",
    "common_target_successes",
    "common_target_ASR",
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

TOPOLOGY_RESULT_COLUMNS = ATTACK_RESULT_COLUMNS[:-3] + [
    "topology_aware_auxiliary",
    "unique_generated_aux_addresses",
    "clean_tn_nodes",
    "adv_tn_nodes",
    "new_tn_nodes",
    "clean_tn_edges",
    "adv_tn_edges",
    "new_tn_edges",
    "clean_temporal_tsgn_nodes",
    "adv_temporal_tsgn_nodes",
    "new_temporal_tsgn_nodes",
    "clean_temporal_tsgn_edges",
    "adv_temporal_tsgn_edges",
    "new_temporal_tsgn_edges",
    "clean_embedding_hash",
    "adv_embedding_hash",
    "embedding_changed",
    "probability_changed",
    "predicted_label_changed",
    "evaluation_success",
]
TOPOLOGY_GENERATED_COLUMNS = GENERATED_COLUMNS + [
    "topology_aware_auxiliary",
    "unique_generated_aux_addresses",
]
TOPOLOGY_SUMMARY_COLUMNS = ATTACK_SUMMARY_COLUMNS + [
    "avg_actual_added_tx_count",
    "avg_unique_generated_aux_addresses",
    "avg_new_tn_nodes",
    "avg_new_tn_edges",
    "avg_new_temporal_tsgn_nodes",
    "avg_new_temporal_tsgn_edges",
    "fraction_tn_graph_changed",
    "fraction_temporal_tsgn_graph_changed",
    "fraction_embedding_changed",
    "fraction_probability_changed",
    "fraction_predicted_label_changed",
]


def load_torch_runtime():
    try:
        import torch
        import torch.nn.functional as functional
        import torch_geometric
        from torch.utils.data import DataLoader, Dataset, Sampler
        from torch_geometric.nn import DenseSAGEConv, dense_diff_pool
    except Exception as error:
        raise RuntimeError(
            "DiffPool requires PyTorch and PyTorch Geometric. The smoke-tested "
            "isolated runtime is available with PYTHONPATH=/tmp/diffpool_torch."
        ) from error
    return {
        "torch": torch,
        "F": functional,
        "torch_geometric": torch_geometric,
        "DataLoader": DataLoader,
        "Dataset": Dataset,
        "Sampler": Sampler,
        "DenseSAGEConv": DenseSAGEConv,
        "dense_diff_pool": dense_diff_pool,
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_csv", type=Path, required=True)
    parser.add_argument("--raw_tx_path", type=Path, required=True)
    parser.add_argument("--tsgn_dir", type=Path, required=True)
    parser.add_argument("--split_dir", type=Path, required=True)
    parser.add_argument("--ml_attack_dir", type=Path, required=True)
    parser.add_argument("--graph2vec_attack_dir", type=Path)
    parser.add_argument(
        "--checkpoint_dir",
        type=Path,
        help="Existing main DiffPool result directory; required or auto-resolved for topology-aware inference.",
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--comparison_output_dir", type=Path, required=True)
    parser.add_argument(
        "--operators", default="incoming,outgoing,diversification,value,combined"
    )
    parser.add_argument(
        "--strategy",
        choices=("benign_sampling", TOPOLOGY_AWARE_STRATEGY),
        default="benign_sampling",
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
    parser.add_argument(
        "--transaction_scope",
        choices=TRANSACTION_SCOPES,
        default="normal_internal_token",
        help=(
            "Ethereum records used for TN construction. normal_internal_token "
            "is the closest available match to the paper's homogeneous graph."
        ),
    )
    parser.add_argument(
        "--node_feature_transform",
        choices=NODE_FEATURE_TRANSFORMS,
        default=None,
        help=(
            "Transform weighted in/out-degree node features before DiffPool. "
            "If omitted, ETH-only scopes use raw weighted degree and "
            "normal_internal_token uses signed log1p to keep heterogeneous ERC "
            "token amounts numerically stable while preserving ERC topology "
            "and TTSGN negative log-weight signs."
        ),
    )
    parser.add_argument(
        "--allow_incomplete_token_data",
        action="store_true",
        help="Debug only: treat missing token files as empty instead of failing.",
    )
    parser.add_argument("--max_train_samples", type=int)
    parser.add_argument("--max_targets", type=int)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--large_graph_threshold", type=int, default=3000)
    parser.add_argument(
        "--max_dense_nodes",
        type=int,
        default=10000,
        help=(
            "Maximum nodes allowed for either dense DiffPool branch. Graphs above "
            "this limit are excluded transparently and written to "
            "diffpool_dense_infeasible_addresses.csv. Use <=0 to disable, but "
            "very large dense graphs can require tens of GiB."
        ),
    )
    parser.add_argument("--validation_size", type=float, default=0.1)
    parser.add_argument(
        "--patience",
        type=int,
        default=0,
        help=(
            "Optional early-stopping patience in epochs. The released Diffpool.py "
            "runs the full requested epoch count, so the default 0 disables early "
            "stopping while still saving the best validation checkpoint."
        ),
    )
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument(
        "--aux_loss_weight",
        type=float,
        default=0.0,
        help="Released code ignored DiffPool auxiliary losses; default preserves that behavior.",
    )
    parser.add_argument(
        "--mixed_precision", choices=("auto", "on", "off"), default="auto"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--observation_timestamp", type=int)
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
        "epochs",
        "batch_size",
        "large_graph_threshold",
    ):
        if getattr(args, name) < 1:
            parser.error(f"--{name} must be positive")
    if args.max_dense_nodes == 0:
        parser.error("--max_dense_nodes must be positive or negative to disable")
    if args.patience < 0:
        parser.error("--patience must be nonnegative; use 0 to disable early stopping")
    if args.max_train_samples is not None and args.max_train_samples < 20:
        parser.error("--max_train_samples must be at least 20")
    if args.max_targets is not None and args.max_targets < 1:
        parser.error("--max_targets must be positive")
    if args.allow_incomplete_token_data and not (
        args.max_train_samples is not None and args.max_targets is not None
    ):
        parser.error(
            "--allow_incomplete_token_data requires both --max_train_samples "
            "and --max_targets"
        )
    if args.node_feature_transform is None:
        args.node_feature_transform = (
            "log1p"
            if args.transaction_scope == "normal_internal_token"
            else "raw"
        )
    if not 0 < args.validation_size < 0.5:
        parser.error("--validation_size must be between 0 and 0.5")
    if args.learning_rate <= 0 or args.weight_decay < 0 or args.aux_loss_weight < 0:
        parser.error("Learning rate must be positive and loss weights nonnegative")
    for name in (
        "input_csv",
        "raw_tx_path",
        "tsgn_dir",
        "split_dir",
        "ml_attack_dir",
        "output_dir",
        "comparison_output_dir",
    ):
        setattr(args, name, getattr(args, name).resolve())
    if args.graph2vec_attack_dir is not None:
        args.graph2vec_attack_dir = args.graph2vec_attack_dir.resolve()
    if args.checkpoint_dir is not None:
        args.checkpoint_dir = args.checkpoint_dir.resolve()
    return args


def set_seeds(seed, torch):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    with contextlib.suppress(Exception):
        torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_device(torch):
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def process_rss_mb():
    try:
        import psutil

        return psutil.Process(os.getpid()).memory_info().rss / (1024**2)
    except Exception:
        return float("nan")


class MemoryTracker:
    def __init__(self):
        self.samples = []

    def sample(self, stage):
        value = process_rss_mb()
        self.samples.append({"stage": stage, "rss_mb": value})
        return value

    @property
    def peak_rss_mb(self):
        values = [item["rss_mb"] for item in self.samples if np.isfinite(item["rss_mb"])]
        return max(values) if values else float("nan")


def raw_graph_size_estimates(
    addresses,
    normal_dir,
    internal_dir,
    token_directories=None,
    transaction_scope="normal_internal",
):
    """Cheap exact TN node/edge counts before materializing Temporal-TSGN."""
    rows = []
    for position, address in enumerate(addresses, start=1):
        normal = read_transactions_from_file(address, normal_dir)
        internal = read_transactions_from_file(address, internal_dir)
        token_histories = (
            load_token_histories(address, token_directories)
            if token_directories
            else {}
        )
        normalized = normalize_scoped_tn_rows(
            address, normal, internal, transaction_scope, token_histories
        )
        nodes = set()
        edges = set()
        for transaction in normalized:
            nodes.update((transaction["from"], transaction["to"]))
            edges.add((transaction["from"], transaction["to"]))
        rows.append(
            {
                "address": address,
                "tn_nodes": len(nodes),
                "tn_edges": len(edges),
                # Every simple TN edge becomes one Temporal-TSGN node.
                "temporal_tsgn_nodes": len(edges),
            }
        )
        if position % 1000 == 0:
            print(f"  scanned raw graph sizes: {position}/{len(addresses)}")
    return pd.DataFrame(rows).set_index("address")


def graph_size_summary(frame, threshold):
    result = {}
    for column in ("tn_nodes", "temporal_tsgn_nodes"):
        values = frame[column].to_numpy(dtype=float)
        result[column] = {
            "count": int(len(values)),
            "minimum": int(np.min(values)) if len(values) else 0,
            "median": float(np.median(values)) if len(values) else 0.0,
            "p95": float(np.quantile(values, 0.95)) if len(values) else 0.0,
            "p99": float(np.quantile(values, 0.99)) if len(values) else 0.0,
            "maximum": int(np.max(values)) if len(values) else 0,
            "over_3000": int(np.sum(values > 3000)),
            "over_large_graph_threshold": int(np.sum(values > threshold)),
        }
    max_nodes = int(
        max(frame["tn_nodes"].max(), frame["temporal_tsgn_nodes"].max())
    )
    adjacency_mib = max_nodes * max_nodes * 4 / (1024**2)
    result["largest_graph_minimum_memory_estimate"] = {
        "max_nodes": max_nodes,
        "one_float32_dense_adjacency_mib": adjacency_mib,
        "dual_branch_float32_input_adjacency_mib": 2 * adjacency_mib,
        "one_first_assignment_matrix_mib": max_nodes
        * FIRST_POOL_CLUSTERS
        * 4
        / (1024**2),
        "note": "Lower bound only; activations, gradients, pooled adjacency and optimizer state add memory.",
    }
    return result


def dense_graph_size(row):
    return int(max(row["tn_nodes"], row["temporal_tsgn_nodes"], 1))


def split_dense_feasible_addresses(addresses, size_lookup, max_dense_nodes, split_name):
    """Return DiffPool-feasible addresses and transparent dense-exclusion rows.

    DiffPool's released architecture operates on dense adjacency tensors.  The
    dynamic padding used here preserves graph contents, but it cannot make a
    100k-node dense graph feasible: a single branch would require tens of GiB.
    We therefore exclude only those graphs that exceed an explicit node limit
    and save the exclusion list for paper reporting.
    """
    feasible = []
    excluded = []
    limit_enabled = max_dense_nodes is not None and int(max_dense_nodes) > 0
    for address in addresses:
        key = str(address).lower()
        if key not in size_lookup.index:
            excluded.append(
                {
                    "address": key,
                    "split": split_name,
                    "tn_nodes": np.nan,
                    "tn_edges": np.nan,
                    "temporal_tsgn_nodes": np.nan,
                    "max_branch_nodes": np.nan,
                    "max_dense_nodes": int(max_dense_nodes)
                    if max_dense_nodes is not None
                    else "",
                    "reason": "missing_graph_size",
                }
            )
            continue
        row = size_lookup.loc[key]
        branch_nodes = dense_graph_size(row)
        if limit_enabled and branch_nodes > int(max_dense_nodes):
            excluded.append(
                {
                    "address": key,
                    "split": split_name,
                    "tn_nodes": int(row["tn_nodes"]),
                    "tn_edges": int(row["tn_edges"]),
                    "temporal_tsgn_nodes": int(row["temporal_tsgn_nodes"]),
                    "max_branch_nodes": branch_nodes,
                    "max_dense_nodes": int(max_dense_nodes),
                    "reason": "dense_diffpool_memory_infeasible",
                }
            )
        else:
            feasible.append(key)
    return feasible, excluded


def graph_to_arrays(graph, node_feature_transform="raw"):
    nodes = list(graph.nodes())
    number_of_nodes = len(nodes)
    if number_of_nodes == 0:
        return {
            "x": np.zeros((1, 2), dtype=np.float32),
            "edge_index": np.empty((2, 0), dtype=np.int64),
            "number_of_nodes": 0,
            "number_of_edges": 0,
        }
    node_index = {node: index for index, node in enumerate(nodes)}
    features = np.asarray(
        [
            [
                float(graph.in_degree(node, weight="weight")),
                float(graph.out_degree(node, weight="weight")),
            ]
            for node in nodes
        ],
        dtype=np.float64,
    )
    float32_limit = np.finfo(np.float32).max / 4.0
    features = np.nan_to_num(
        features, nan=0.0, posinf=float32_limit, neginf=-float32_limit
    )
    if node_feature_transform == "log1p":
        features = np.sign(features) * np.log1p(np.abs(features))
    elif node_feature_transform != "raw":
        raise ValueError(
            f"Unknown node_feature_transform={node_feature_transform!r}"
        )
    features = np.nan_to_num(
        features, nan=0.0, posinf=float32_limit, neginf=-float32_limit
    )
    features = np.clip(features, -float32_limit, float32_limit).astype(np.float32)
    edges = [(node_index[left], node_index[right]) for left, right in graph.edges()]
    edge_index = (
        np.asarray(edges, dtype=np.int64).T
        if edges
        else np.empty((2, 0), dtype=np.int64)
    )
    return {
        "x": features,
        "edge_index": edge_index,
        "number_of_nodes": number_of_nodes,
        "number_of_edges": len(edges),
    }


def build_graph_pair(
    address,
    normal_data,
    internal_data,
    token_histories,
    nx,
    module,
    transaction_scope="normal_internal",
    node_feature_transform="raw",
):
    rows = normalize_scoped_tn_rows(
        address,
        normal_data,
        internal_data,
        transaction_scope,
        token_histories,
    )
    tn_graph = build_tn_graph(rows, nx)
    temporal_graph = build_temporal_tsgn(tn_graph, module, nx)
    return {
        "address": address,
        "tn": graph_to_arrays(tn_graph, node_feature_transform),
        "temporal": graph_to_arrays(temporal_graph, node_feature_transform),
    }


def cache_key(address, source_signature=""):
    payload = (
        f"{GRAPH_CACHE_SCHEMA_VERSION}|{str(address).lower()}|{source_signature}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class GraphPairStore:
    def __init__(
        self,
        cache_dir,
        normal_dir,
        internal_dir,
        token_directories,
        nx,
        module,
        transaction_scope="normal_internal",
        node_feature_transform="raw",
        memory_items=32,
    ):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.normal_dir = normal_dir
        self.internal_dir = internal_dir
        self.token_directories = token_directories or {}
        self.nx = nx
        self.module = module
        self.transaction_scope = transaction_scope
        self.node_feature_transform = node_feature_transform
        self.memory_items = memory_items
        self.memory = OrderedDict()
        self.built_sizes = {}

    def path(self, address):
        return self.cache_dir / f"{cache_key(address, self.source_signature(address))}.npz"

    def source_signature(self, address):
        signatures = [
            f"scope={self.transaction_scope}",
            f"node_feature_transform={self.node_feature_transform}",
        ]
        directories = [self.normal_dir]
        if self.transaction_scope == "normal_internal":
            directories.append(self.internal_dir)
        elif self.transaction_scope == "normal_internal_token":
            directories.append(self.internal_dir)
            directories.extend(self.token_directories.values())
        for directory in directories:
            candidates = (
                directory / f"{str(address).lower()}.json",
                directory / f"{address}.json",
            )
            for path in candidates:
                if path.exists():
                    stat = path.stat()
                    signatures.append(
                        f"{directory.name}/{path.name}|{stat.st_size}|{stat.st_mtime_ns}"
                    )
                    break
            else:
                signatures.append(f"{directory.name}/missing")
        return "||".join(signatures)

    def _remember(self, address, pair):
        self.memory[address] = pair
        self.memory.move_to_end(address)
        while len(self.memory) > self.memory_items:
            self.memory.popitem(last=False)

    def get(self, address):
        if address in self.memory:
            self.memory.move_to_end(address)
            return self.memory[address]
        path = self.path(address)
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                pair = {
                    "address": address,
                    "tn": {
                        "x": data["tn_x"],
                        "edge_index": data["tn_edge_index"],
                        "number_of_nodes": int(data["tn_number_of_nodes"]),
                        "number_of_edges": int(data["tn_number_of_edges"]),
                    },
                    "temporal": {
                        "x": data["temporal_x"],
                        "edge_index": data["temporal_edge_index"],
                        "number_of_nodes": int(data["temporal_number_of_nodes"]),
                        "number_of_edges": int(data["temporal_number_of_edges"]),
                    },
                }
        else:
            normal, internal = load_history(address, self.normal_dir, self.internal_dir)
            token_histories = (
                load_token_histories(address, self.token_directories)
                if self.token_directories
                else {}
            )
            pair = build_graph_pair(
                address,
                normal,
                internal,
                token_histories,
                self.nx,
                self.module,
                self.transaction_scope,
                self.node_feature_transform,
            )
            np.savez_compressed(
                path,
                cache_schema_version=np.asarray(GRAPH_CACHE_SCHEMA_VERSION),
                tn_x=pair["tn"]["x"],
                tn_edge_index=pair["tn"]["edge_index"],
                tn_number_of_nodes=pair["tn"]["number_of_nodes"],
                tn_number_of_edges=pair["tn"]["number_of_edges"],
                temporal_x=pair["temporal"]["x"],
                temporal_edge_index=pair["temporal"]["edge_index"],
                temporal_number_of_nodes=pair["temporal"]["number_of_nodes"],
                temporal_number_of_edges=pair["temporal"]["number_of_edges"],
            )
        self.built_sizes[address] = {
            "tn_nodes": pair["tn"]["number_of_nodes"],
            "tn_edges": pair["tn"]["number_of_edges"],
            "temporal_tsgn_nodes": pair["temporal"]["number_of_nodes"],
            "temporal_tsgn_edges": pair["temporal"]["number_of_edges"],
        }
        self._remember(address, pair)
        return pair


def make_dataset_class(Dataset):
    class GraphPairDataset(Dataset):
        def __init__(self, addresses, label_lookup, store):
            self.addresses = list(addresses)
            self.label_lookup = label_lookup
            self.store = store

        def __len__(self):
            return len(self.addresses)

        def __getitem__(self, index):
            address = self.addresses[index]
            return self.store.get(address), int(self.label_lookup[address])

    return GraphPairDataset


def make_batch_sampler_class(Sampler):
    class DynamicSizeBatchSampler(Sampler):
        def __init__(
            self,
            addresses,
            size_lookup,
            batch_size,
            large_threshold,
            shuffle,
            seed,
        ):
            self.addresses = list(addresses)
            self.size_lookup = size_lookup
            self.batch_size = int(batch_size)
            self.large_threshold = int(large_threshold)
            self.shuffle = bool(shuffle)
            self.seed = int(seed)
            self.epoch = 0

        def set_epoch(self, epoch):
            self.epoch = int(epoch)

        def graph_size(self, index):
            row = self.size_lookup.loc[self.addresses[index]]
            return int(max(row["tn_nodes"], row["temporal_tsgn_nodes"], 1))

        def batches(self):
            indices = list(range(len(self.addresses)))
            if self.shuffle:
                rng = np.random.default_rng(self.seed + self.epoch)
                rng.shuffle(indices)
                # Sort only within moderately sized random buckets. This reduces
                # dynamic-padding waste without making every epoch deterministic by size.
                width = max(self.batch_size * 20, self.batch_size)
                ordered = []
                for start in range(0, len(indices), width):
                    bucket = indices[start : start + width]
                    bucket.sort(key=self.graph_size)
                    ordered.extend(bucket)
                indices = ordered
            else:
                indices.sort(key=self.graph_size)
            result = []
            current = []
            for index in indices:
                if self.graph_size(index) > self.large_threshold:
                    if current:
                        result.append(current)
                        current = []
                    result.append([index])
                    continue
                current.append(index)
                if len(current) == self.batch_size:
                    result.append(current)
                    current = []
            if current:
                result.append(current)
            return result

        def __iter__(self):
            return iter(self.batches())

        def __len__(self):
            return len(self.batches())

    return DynamicSizeBatchSampler


def make_collate(torch):
    def dense_branch(items, branch):
        actual_nodes = [int(pair[branch]["number_of_nodes"]) for pair, _ in items]
        padded_nodes = max(1, max(actual_nodes, default=0))
        batch_size = len(items)
        x = torch.zeros((batch_size, padded_nodes, 2), dtype=torch.float32)
        adjacency = torch.zeros(
            (batch_size, padded_nodes, padded_nodes), dtype=torch.float32
        )
        mask = torch.zeros((batch_size, padded_nodes), dtype=torch.bool)
        for batch_index, (pair, _) in enumerate(items):
            graph = pair[branch]
            count = int(graph["number_of_nodes"])
            if count:
                x[batch_index, :count] = torch.from_numpy(graph["x"][:count])
                mask[batch_index, :count] = True
                edge_index = graph["edge_index"]
                if edge_index.shape[1]:
                    adjacency[
                        batch_index,
                        torch.from_numpy(edge_index[0]),
                        torch.from_numpy(edge_index[1]),
                    ] = 1.0
        return x, adjacency, mask, actual_nodes

    def collate(items):
        tn_x, tn_adj, tn_mask, tn_nodes = dense_branch(items, "tn")
        tt_x, tt_adj, tt_mask, tt_nodes = dense_branch(items, "temporal")
        return {
            "addresses": [pair["address"] for pair, _ in items],
            "labels": torch.tensor([label for _, label in items], dtype=torch.long),
            "tn_x": tn_x,
            "tn_adj": tn_adj,
            "tn_mask": tn_mask,
            "tn_nodes": tn_nodes,
            "tn_all_nodes_valid": bool(
                tn_nodes
                and all(count == tn_x.shape[1] for count in tn_nodes)
                and len(tn_nodes) * tn_x.shape[1] > 1
            ),
            "tt_x": tt_x,
            "tt_adj": tt_adj,
            "tt_mask": tt_mask,
            "tt_nodes": tt_nodes,
            "tt_all_nodes_valid": bool(
                tt_nodes
                and all(count == tt_x.shape[1] for count in tt_nodes)
                and len(tt_nodes) * tt_x.shape[1] > 1
            ),
        }

    return collate


def move_batch(batch, device):
    result = dict(batch)
    for key in ("labels", "tn_x", "tn_adj", "tn_mask", "tt_x", "tt_adj", "tt_mask"):
        result[key] = batch[key].to(device)
    return result


def make_model_classes(torch, F, DenseSAGEConv, dense_diff_pool):
    class MaskedBatchNorm(torch.nn.Module):
        """BatchNorm that excludes padding without MPS boolean indexing.

        Boolean selection such as ``flat[mask]`` dispatches ``nonzero_mps`` and
        synchronizes the Metal command queue. With many GNN layers this made an
        epoch roughly ten times slower. For padded inputs we instead compute
        masked moments using dense tensor arithmetic. Unpadded pooled inputs
        still use PyTorch's fused BatchNorm implementation.
        """

        def __init__(self, channels, eps=1e-3):
            super().__init__()
            self.norm = torch.nn.BatchNorm1d(
                channels,
                eps=float(eps),
                momentum=0.1,
            )

        def reset_running_stats(self):
            self.norm.reset_running_stats()

        def forward(self, x, mask=None):
            batch_size, nodes, channels = x.shape
            flat = x.reshape(-1, channels)
            if mask is None:
                return self.norm(flat).reshape(batch_size, nodes, channels)

            mask_values = mask.unsqueeze(-1).to(dtype=x.dtype)
            valid_count = mask_values.sum()
            denominator = valid_count.clamp_min(1.0)
            batch_mean = (x * mask_values).sum(dim=(0, 1)) / denominator
            centered = x - batch_mean.view(1, 1, channels)
            batch_variance = (
                centered.square() * mask_values
            ).sum(dim=(0, 1)) / denominator

            if self.training:
                # A singleton cannot estimate variance. Select running moments
                # through an on-device scalar condition; unlike Python bool or
                # boolean indexing this does not synchronize MPS.
                can_update = valid_count > 1.0
                mean = torch.where(
                    can_update,
                    batch_mean,
                    self.norm.running_mean.detach(),
                )
                variance = torch.where(
                    can_update,
                    batch_variance,
                    self.norm.running_var.detach(),
                )
                with torch.no_grad():
                    unbiased_variance = batch_variance * valid_count / (
                        valid_count - 1.0
                    ).clamp_min(1.0)
                    momentum = float(self.norm.momentum)
                    next_mean = (
                        (1.0 - momentum) * self.norm.running_mean
                        + momentum * batch_mean.detach()
                    )
                    next_variance = (
                        (1.0 - momentum) * self.norm.running_var
                        + momentum * unbiased_variance.detach()
                    )
                    self.norm.running_mean.copy_(
                        torch.where(can_update, next_mean, self.norm.running_mean)
                    )
                    self.norm.running_var.copy_(
                        torch.where(
                            can_update,
                            next_variance,
                            self.norm.running_var,
                        )
                    )
                    self.norm.num_batches_tracked.add_(
                        can_update.to(dtype=self.norm.num_batches_tracked.dtype)
                    )
            else:
                mean = self.norm.running_mean
                variance = self.norm.running_var

            normalized = (x - mean.view(1, 1, channels)) / torch.sqrt(
                variance.view(1, 1, channels) + self.norm.eps
            )
            if self.norm.affine:
                normalized = (
                    normalized * self.norm.weight.view(1, 1, channels)
                    + self.norm.bias.view(1, 1, channels)
                )
            return normalized * mask_values

    class ReleasedGNN(torch.nn.Module):
        def __init__(self, in_channels, hidden_channels, out_channels, lin=True):
            super().__init__()
            self.conv1 = DenseSAGEConv(in_channels, hidden_channels, normalize=False)
            self.bn1 = MaskedBatchNorm(hidden_channels)
            self.conv2 = DenseSAGEConv(hidden_channels, hidden_channels, normalize=False)
            self.bn2 = MaskedBatchNorm(hidden_channels)
            self.conv3 = DenseSAGEConv(hidden_channels, out_channels, normalize=False)
            self.bn3 = MaskedBatchNorm(out_channels)
            self.lin = (
                torch.nn.Linear(2 * hidden_channels + out_channels, out_channels)
                if lin
                else None
            )

        def forward(self, x, adjacency, mask=None, all_nodes_valid=False):
            normalization_mask = None if all_nodes_valid else mask
            x1 = self.bn1(
                F.relu(self.conv1(x, adjacency, mask)), normalization_mask
            )
            x2 = self.bn2(
                F.relu(self.conv2(x1, adjacency, mask)), normalization_mask
            )
            x3 = self.bn3(
                F.relu(self.conv3(x2, adjacency, mask)), normalization_mask
            )
            output = torch.cat([x1, x2, x3], dim=-1)
            if self.lin is not None:
                output = F.relu(self.lin(output))
                if mask is not None:
                    output = output * mask.unsqueeze(-1).to(output.dtype)
            return output

    class DiffPoolBranch(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gnn1_pool = ReleasedGNN(2, HIDDEN_CHANNELS, FIRST_POOL_CLUSTERS)
            self.gnn1_embed = ReleasedGNN(2, HIDDEN_CHANNELS, HIDDEN_CHANNELS, lin=False)
            self.gnn2_pool = ReleasedGNN(
                3 * HIDDEN_CHANNELS,
                HIDDEN_CHANNELS,
                SECOND_POOL_CLUSTERS,
            )
            self.gnn2_embed = ReleasedGNN(
                3 * HIDDEN_CHANNELS,
                HIDDEN_CHANNELS,
                HIDDEN_CHANNELS,
                lin=False,
            )
            self.gnn3_embed = ReleasedGNN(
                3 * HIDDEN_CHANNELS,
                HIDDEN_CHANNELS,
                HIDDEN_CHANNELS,
                lin=False,
            )
            self.lin = torch.nn.Linear(3 * HIDDEN_CHANNELS, EMBEDDING_DIMENSION)

        def forward(self, x, adjacency, mask, all_nodes_valid=False):
            assignment = self.gnn1_pool(
                x, adjacency, mask, all_nodes_valid=all_nodes_valid
            )
            embedded = self.gnn1_embed(
                x, adjacency, mask, all_nodes_valid=all_nodes_valid
            )
            embedded, adjacency, link1, entropy1 = dense_diff_pool(
                embedded, adjacency, assignment, mask
            )
            assignment = self.gnn2_pool(embedded, adjacency)
            embedded = self.gnn2_embed(embedded, adjacency)
            embedded, adjacency, link2, entropy2 = dense_diff_pool(
                embedded, adjacency, assignment
            )
            embedded = self.gnn3_embed(embedded, adjacency)
            embedding = F.relu(self.lin(embedded.mean(dim=1)))
            return embedding, link1 + link2, entropy1 + entropy2

    class DualDiffPool(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.tn_branch = DiffPoolBranch()
            self.temporal_branch = DiffPoolBranch()
            self.fusion = torch.nn.Linear(2 * EMBEDDING_DIMENSION, EMBEDDING_DIMENSION)
            self.classifier = torch.nn.Linear(EMBEDDING_DIMENSION, 2)

        def forward(self, batch):
            tn, tn_link, tn_entropy = self.tn_branch(
                batch["tn_x"],
                batch["tn_adj"],
                batch["tn_mask"],
                all_nodes_valid=batch["tn_all_nodes_valid"],
            )
            temporal, tt_link, tt_entropy = self.temporal_branch(
                batch["tt_x"],
                batch["tt_adj"],
                batch["tt_mask"],
                all_nodes_valid=batch["tt_all_nodes_valid"],
            )
            embedding = F.relu(self.fusion(torch.cat([tn, temporal], dim=-1)))
            logits = self.classifier(embedding)
            return logits, embedding, tn_link + tt_link, tn_entropy + tt_entropy

    return DualDiffPool


def reset_masked_batch_norm_statistics(model):
    """Reset valid-node BatchNorm statistics for the current epoch."""
    for module in model.modules():
        if module.__class__.__name__ == "MaskedBatchNorm":
            module.reset_running_stats()


def autocast_context(torch, device, enabled):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def tensor_row_hash(row):
    values = row.detach().float().cpu().contiguous().numpy()
    return hashlib.sha256(values.tobytes()).hexdigest()


def evaluate_loader(
    model,
    loader,
    device,
    torch,
    mixed_precision,
    memory_tracker=None,
    include_embedding_hash=False,
):
    model.eval()
    addresses = []
    labels = []
    predictions = []
    probabilities = []
    embedding_hashes = []
    with torch.no_grad():
        for batch in loader:
            batch = move_batch(batch, device)
            with autocast_context(torch, device, mixed_precision):
                logits, embedding, _, _ = model(batch)
            probability = torch.softmax(logits.float(), dim=-1)[:, 1]
            prediction = torch.argmax(logits, dim=-1)
            addresses.extend(batch["addresses"])
            labels.extend(batch["labels"].cpu().tolist())
            predictions.extend(prediction.cpu().tolist())
            probabilities.extend(probability.cpu().tolist())
            if include_embedding_hash:
                embedding_hashes.extend(tensor_row_hash(row) for row in embedding)
            if memory_tracker is not None:
                memory_tracker.sample("inference_batch")
    output = {
            "address": addresses,
            "true_label": labels,
            "prediction": predictions,
            "phishing_probability": probabilities,
        }
    if include_embedding_hash:
        output["embedding_hash"] = embedding_hashes
    return pd.DataFrame(output)


def classification_metrics(frame, debug_subset):
    labels = frame["true_label"].to_numpy(dtype=int)
    predictions = frame["prediction"].to_numpy(dtype=int)
    probabilities = frame["phishing_probability"].to_numpy(dtype=float)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, labels=[0, 1], zero_division=0
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        labels, predictions, average="macro", zero_division=0
    )
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    return {
        "model": MODEL_ID,
        "detector": DETECTOR_LABEL,
        "evaluated_test_samples": len(frame),
        "accuracy": accuracy_score(labels, predictions),
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "benign_precision": precision[0],
        "benign_recall": recall[0],
        "benign_f1": f1[0],
        "phishing_precision": precision[1],
        "phishing_recall": recall[1],
        "phishing_f1": f1[1],
        "roc_auc": roc_auc_score(labels, probabilities)
        if len(set(labels)) == 2
        else np.nan,
        "confusion_tn": int(matrix[0, 0]),
        "confusion_fp": int(matrix[0, 1]),
        "confusion_fn": int(matrix[1, 0]),
        "confusion_tp": int(matrix[1, 1]),
        "debug_subset": bool(debug_subset),
    }


def probability_diagnostics(frame, tolerance=1e-7):
    probabilities = frame["phishing_probability"].to_numpy(dtype=float)
    if not np.isfinite(probabilities).all():
        raise AssertionError("DiffPool produced non-finite probabilities")
    low = probabilities <= tolerance
    high = probabilities >= 1.0 - tolerance
    return {
        "sample_count": int(len(probabilities)),
        "minimum": float(np.min(probabilities)) if len(probabilities) else np.nan,
        "maximum": float(np.max(probabilities)) if len(probabilities) else np.nan,
        "saturated_low_fraction": float(low.mean()) if len(probabilities) else np.nan,
        "saturated_high_fraction": float(high.mean()) if len(probabilities) else np.nan,
        "interior_fraction": float((~(low | high)).mean())
        if len(probabilities)
        else np.nan,
        "unique_probability_count": int(pd.Series(probabilities).nunique()),
        "tolerance": float(tolerance),
    }


def model_fingerprint(model, torch):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def resolve_frozen_checkpoint_dir(args):
    if args.checkpoint_dir is not None:
        candidates = [args.checkpoint_dir]
    else:
        preferred = (
            "temporal_tsgn_diffpool_smoke"
            if args.max_targets is not None
            else "temporal_tsgn_diffpool_attacks"
        )
        candidates = [
            args.output_dir.parent / preferred,
            args.output_dir.parent / "temporal_tsgn_diffpool_attacks",
        ]
    for directory in candidates:
        if directory == args.output_dir:
            continue
        if (
            (directory / "diffpool_best_checkpoint.pt").exists()
            and (directory / "diffpool_model_metadata.json").exists()
        ):
            return directory.resolve()
    raise FileNotFoundError(
        "Topology-aware supplementary inference requires an existing main "
        "DiffPool checkpoint. Provide --checkpoint_dir or create the matching "
        "main benign_sampling result first."
    )


def train_model(
    model,
    train_loader,
    train_sampler,
    validation_loader,
    device,
    args,
    torch,
    F,
    checkpoint_path,
    mixed_precision,
    memory_tracker,
):
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scaler = torch.amp.GradScaler("cuda", enabled=mixed_precision and device.type == "cuda")
    best_score = -float("inf")
    best_epoch = 0
    patience_used = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        train_sampler.set_epoch(epoch)
        # Dynamic batches vary from a handful of nodes to thousands. Rebuild
        # valid-node BatchNorm statistics each epoch; padding is excluded using
        # dense mask arithmetic without MPS boolean indexing/synchronization.
        reset_masked_batch_norm_statistics(model)
        model.train()
        total_loss = 0.0
        total_examples = 0
        started = time.time()
        for batch_index, batch in enumerate(train_loader, start=1):
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(torch, device, mixed_precision):
                logits, _, link_loss, entropy_loss = model(batch)
                classification_loss = F.cross_entropy(logits, batch["labels"])
                loss = classification_loss + args.aux_loss_weight * (
                    link_loss + entropy_loss
                )
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            count = int(batch["labels"].shape[0])
            total_loss += float(loss.detach().cpu()) * count
            total_examples += count
            memory_tracker.sample("training_batch")
            if batch_index % 250 == 0:
                print(
                    f"  epoch {epoch:03d}: processed {batch_index} batches; "
                    f"elapsed={time.time() - started:.1f}s",
                    flush=True,
                )

        validation = evaluate_loader(
            model, validation_loader, device, torch, mixed_precision
        )
        _, _, validation_f1, _ = precision_recall_fscore_support(
            validation["true_label"],
            validation["prediction"],
            average="macro",
            zero_division=0,
        )
        epoch_row = {
            "epoch": epoch,
            "train_loss": total_loss / max(total_examples, 1),
            "validation_macro_f1": float(validation_f1),
            "elapsed_seconds": time.time() - started,
            "rss_mb": process_rss_mb(),
        }
        history.append(epoch_row)
        improved = validation_f1 > best_score + 1e-12
        if improved:
            best_score = float(validation_f1)
            best_epoch = epoch
            patience_used = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "best_epoch": best_epoch,
                    "best_validation_macro_f1": best_score,
                    "detector_label": DETECTOR_LABEL,
                    "architecture": {
                        "branches": ["tn", "temporal_tsgn"],
                        "first_pool_clusters": FIRST_POOL_CLUSTERS,
                        "second_pool_clusters": SECOND_POOL_CLUSTERS,
                        "hidden_channels": HIDDEN_CHANNELS,
                        "embedding_dimension_per_branch": EMBEDDING_DIMENSION,
                        "normalization": NORMALIZATION_VERSION,
                        "transaction_scope": args.transaction_scope,
                        "node_feature_transform": args.node_feature_transform,
                    },
                },
                checkpoint_path,
            )
        else:
            patience_used += 1
        print(
            f"Epoch {epoch:03d}: loss={epoch_row['train_loss']:.5f}; "
            f"val_macro_f1={validation_f1:.5f}; best={best_score:.5f}; "
            f"time={epoch_row['elapsed_seconds']:.1f}s"
        )
        if args.patience > 0 and patience_used >= args.patience:
            print(f"Early stopping after epoch {epoch}; best epoch={best_epoch}")
            break
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return history, checkpoint


def pair_loader(pair, label, collate, DataLoader):
    return DataLoader(
        [(pair, int(label))],
        batch_size=1,
        shuffle=False,
        collate_fn=collate,
        num_workers=0,
    )


def predict_pair(
    model,
    pair,
    label,
    collate,
    DataLoader,
    device,
    torch,
    mixed_precision,
    include_embedding_hash=False,
):
    frame = evaluate_loader(
        model,
        pair_loader(pair, label, collate, DataLoader),
        device,
        torch,
        mixed_precision,
        include_embedding_hash=include_embedding_hash,
    )
    row = frame.iloc[0]
    result = (int(row["prediction"]), float(row["phishing_probability"]))
    if include_embedding_hash:
        return (*result, str(row["embedding_hash"]))
    return result


def load_external_eligible_sets(ml_attack_dir, graph2vec_attack_dir):
    result = {}
    ml_path = ml_attack_dir / "attack_results.csv"
    if ml_path.exists():
        frame = pd.read_csv(ml_path, usecols=["model", "address"])
        for model, selected in frame.groupby("model"):
            result[str(model)] = set(selected["address"].astype(str).str.lower())
    if graph2vec_attack_dir is not None:
        candidates = [
            graph2vec_attack_dir / "topology_aware_attack_results.csv",
            graph2vec_attack_dir / "graph2vec_attack_results.csv",
        ]
        for path in candidates:
            if path.exists():
                frame = pd.read_csv(path, usecols=["address"])
                result["graph2vec"] = set(frame["address"].astype(str).str.lower())
                break
    return result


def summarize_attacks(
    attacks,
    test_phishing_targets,
    eligible_targets,
    common_targets,
    debug_subset,
):
    rows = []
    group_columns = ["model", "operator", "strategy", "budget", "combined_allocation"]
    for identity, frame in attacks.groupby(group_columns, sort=False, dropna=False):
        successful = int(frame["success"].astype(bool).sum())
        common = frame[frame["address"].isin(common_targets)]
        common_successes = int(common["success"].astype(bool).sum())
        rows.append(
            {
                **dict(zip(group_columns, identity)),
                "test_phishing_targets": int(test_phishing_targets),
                "eligible_targets": int(eligible_targets),
                "successful_attacks": successful,
                "conditional_ASR": successful / eligible_targets
                if eligible_targets
                else 0.0,
                "global_ASR": successful / test_phishing_targets
                if test_phishing_targets
                else 0.0,
                "common_target_count": len(common_targets),
                "common_target_successes": common_successes,
                "common_target_ASR": common_successes / len(common_targets)
                if common_targets
                else np.nan,
                "adversarial_phishing_recall": 1.0 - successful / eligible_targets
                if eligible_targets
                else 0.0,
                "avg_clean_phishing_prob": float(frame["clean_phishing_prob"].mean()),
                "avg_adv_phishing_prob": float(frame["adv_phishing_prob"].mean()),
                "avg_probability_drop": float(frame["probability_drop"].mean()),
                "debug_subset": bool(debug_subset),
            }
        )
    return pd.DataFrame(rows, columns=ATTACK_SUMMARY_COLUMNS)


def summarize_topology_attacks(
    attacks,
    test_phishing_targets,
    eligible_targets,
    common_targets,
    debug_subset,
):
    summary = summarize_attacks(
        attacks,
        test_phishing_targets,
        eligible_targets,
        common_targets,
        debug_subset,
    )
    grouping = ["model", "operator", "strategy", "budget", "combined_allocation"]
    rows = []
    for _, item in summary.iterrows():
        selected = attacks.copy()
        for column in grouping:
            selected = selected[selected[column] == item[column]]
        rows.append(
            {
                **item.to_dict(),
                "avg_actual_added_tx_count": float(
                    selected["actual_added_tx_count"].mean()
                ),
                "avg_unique_generated_aux_addresses": float(
                    selected["unique_generated_aux_addresses"].mean()
                ),
                "avg_new_tn_nodes": float(selected["new_tn_nodes"].mean()),
                "avg_new_tn_edges": float(selected["new_tn_edges"].mean()),
                "avg_new_temporal_tsgn_nodes": float(
                    selected["new_temporal_tsgn_nodes"].mean()
                ),
                "avg_new_temporal_tsgn_edges": float(
                    selected["new_temporal_tsgn_edges"].mean()
                ),
                "fraction_tn_graph_changed": float(
                    (
                        (selected["new_tn_nodes"] != 0)
                        | (selected["new_tn_edges"] != 0)
                    ).mean()
                ),
                "fraction_temporal_tsgn_graph_changed": float(
                    (
                        (selected["new_temporal_tsgn_nodes"] != 0)
                        | (selected["new_temporal_tsgn_edges"] != 0)
                    ).mean()
                ),
                "fraction_embedding_changed": float(
                    selected["embedding_changed"].astype(bool).mean()
                ),
                "fraction_probability_changed": float(
                    selected["probability_changed"].astype(bool).mean()
                ),
                "fraction_predicted_label_changed": float(
                    selected["predicted_label_changed"].astype(bool).mean()
                ),
            }
        )
    return pd.DataFrame(rows, columns=TOPOLOGY_SUMMARY_COLUMNS)


def topology_visibility_summary(attacks):
    grouping = ["model", "operator", "strategy", "budget", "combined_allocation"]
    return (
        attacks.groupby(grouping, dropna=False)
        .agg(
            targets=("address", "size"),
            avg_actual_added_tx_count=("actual_added_tx_count", "mean"),
            avg_unique_generated_aux_addresses=(
                "unique_generated_aux_addresses",
                "mean",
            ),
            median_unique_generated_aux_addresses=(
                "unique_generated_aux_addresses",
                "median",
            ),
            avg_new_tn_nodes=("new_tn_nodes", "mean"),
            avg_new_tn_edges=("new_tn_edges", "mean"),
            avg_new_temporal_tsgn_nodes=("new_temporal_tsgn_nodes", "mean"),
            avg_new_temporal_tsgn_edges=("new_temporal_tsgn_edges", "mean"),
            fraction_tn_graph_changed=(
                "new_tn_nodes",
                lambda values: float((values != 0).mean()),
            ),
            fraction_temporal_tsgn_graph_changed=(
                "new_temporal_tsgn_nodes",
                lambda values: float((values != 0).mean()),
            ),
            fraction_embedding_changed=(
                "embedding_changed",
                lambda values: float(values.astype(bool).mean()),
            ),
            fraction_probability_changed=(
                "probability_changed",
                lambda values: float(values.astype(bool).mean()),
            ),
            fraction_predicted_label_changed=(
                "predicted_label_changed",
                lambda values: float(values.astype(bool).mean()),
            ),
        )
        .reset_index()
    )


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def write_diffpool_topology_outputs(
    args,
    attacks,
    summary,
    visibility,
    checkpoint_dir,
    clean,
):
    operators = [
        value
        for value in ("incoming", "outgoing", "diversification", "value", "combined")
        if value in set(summary["operator"])
    ]
    colors = {
        "incoming": "#4C78A8",
        "outgoing": "#F58518",
        "diversification": "#54A24B",
        "value": "#E45756",
        "combined": "#B279A2",
    }

    main_path = checkpoint_dir / "diffpool_attack_summary.csv"
    main = pd.read_csv(main_path) if main_path.exists() else None
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8), sharey=True)
    axes = np.asarray(axes).ravel()
    for axis, operator in zip(axes, operators):
        if main is not None:
            selected = main[
                (main["operator"] == operator)
                & (main["strategy"] == "benign_sampling")
            ]
            if not selected.empty:
                selected = selected.groupby("budget", as_index=False)[
                    "conditional_ASR"
                ].mean()
                axis.plot(
                    selected["budget"],
                    selected["conditional_ASR"],
                    marker="o",
                    label="main benign_sampling",
                    color="#777777",
                )
        selected = summary[summary["operator"] == operator].sort_values("budget")
        axis.plot(
            selected["budget"],
            selected["conditional_ASR"],
            marker="s",
            label="topology-aware supplementary",
            color=colors[operator],
        )
        axis.set_title(operator.title())
        axis.set_xlabel("Maximum transaction budget")
        axis.grid(True, alpha=0.25)
    for axis in axes[:3]:
        axis.set_ylabel("Conditional ASR")
    for axis in axes[len(operators) :]:
        axis.axis("off")
    handles, labels = axes[0].get_legend_handles_labels() if operators else ([], [])
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    base = args.comparison_output_dir / "figure_diffpool_main_vs_topology_aware_asr_vs_budget"
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.5))
    metrics = [
        ("avg_unique_generated_aux_addresses", "Unique auxiliary addresses"),
        ("avg_new_tn_edges", "New TN edges"),
        ("avg_new_temporal_tsgn_nodes", "New Temporal-TSGN nodes"),
        ("avg_new_temporal_tsgn_edges", "New Temporal-TSGN edges"),
    ]
    for axis, (metric, ylabel) in zip(axes.ravel(), metrics):
        for operator, selected in visibility.groupby("operator"):
            selected = selected.sort_values("budget")
            axis.plot(
                selected["budget"],
                selected[metric],
                marker="o",
                label=operator,
                color=colors.get(operator, "#777777"),
            )
        axis.set_xlabel("Maximum transaction budget")
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.25)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=max(1, len(labels)), frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    base = args.comparison_output_dir / "figure_diffpool_topology_growth_vs_budget"
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8.5, 5.2))
    for operator, selected in summary.groupby("operator"):
        selected = selected.sort_values("budget")
        axis.plot(
            selected["budget"],
            selected["avg_probability_drop"],
            marker="o",
            label=operator,
            color=colors.get(operator, "#777777"),
        )
    axis.set_xlabel("Maximum transaction budget")
    axis.set_ylabel("Average phishing-probability drop")
    axis.grid(True, alpha=0.25)
    if operators:
        axis.legend(frameon=False, ncol=min(5, len(operators)))
    save_figure(
        fig,
        args.comparison_output_dir / "figure_diffpool_probability_drop_vs_budget",
    )

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{Topology-aware supplementary attacks against the inductive star-form Temporal-TSGN + DiffPool adaptation.}",
        r"\label{tab:diffpool_topology_aware}",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Operator & Budget & Eligible & Global ASR & Cond. ASR & Common ASR & New TN edges & New T-TSGN nodes & Emb. changed \\",
        r"\midrule",
    ]
    for _, row in summary.sort_values(["operator", "budget"]).iterrows():
        common = "--" if pd.isna(row["common_target_ASR"]) else f"{row['common_target_ASR']:.3f}"
        lines.append(
            f"{latex_escape(row['operator'])} & {int(row['budget'])} & "
            f"{int(row['eligible_targets'])} & {row['global_ASR']:.3f} & "
            f"{row['conditional_ASR']:.3f} & {common} & "
            f"{row['avg_new_tn_edges']:.2f} & "
            f"{row['avg_new_temporal_tsgn_nodes']:.2f} & "
            f"{row['fraction_embedding_changed']:.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    (args.output_dir / "latex_diffpool_topology_aware_table.tex").write_text(
        "\n".join(lines), encoding="utf-8"
    )

    topology_growth = summary.sort_values(["operator", "budget"]).groupby("operator").agg(
        min_budget=("budget", "min"),
        max_budget=("budget", "max"),
        min_aux=("avg_unique_generated_aux_addresses", "first"),
        max_aux=("avg_unique_generated_aux_addresses", "last"),
        min_edges=("avg_new_tn_edges", "first"),
        max_edges=("avg_new_tn_edges", "last"),
        min_asr=("conditional_ASR", "min"),
        max_asr=("conditional_ASR", "max"),
    )
    eligible_count = (
        int(summary["eligible_targets"].iloc[0]) if not summary.empty else 0
    )
    notes = [
        "# DiffPool topology-aware supplementary attack audit",
        "",
        "The topology-aware attack is a supplementary upper-bound/sensitivity test for graph-based detectors. It deliberately increases auxiliary counterparties to test whether DiffPool becomes more vulnerable when graph topology changes, while the main benign_sampling attack remains the realistic limited-auxiliary threat model.",
        "",
        f"Frozen checkpoint source: `{checkpoint_dir}`.",
        f"Clean accuracy on this evaluation subset: {clean.iloc[0]['accuracy']:.4f}.",
        f"Eligible clean-correct phishing targets: {eligible_count}.",
        "",
        "## Q1. Did topology change with budget?",
        "",
    ]
    for operator, row in topology_growth.iterrows():
        notes.append(
            f"- {operator}: average auxiliaries {row['min_aux']:.2f} -> {row['max_aux']:.2f}; "
            f"new TN edges {row['min_edges']:.2f} -> {row['max_edges']:.2f}."
        )
    notes.extend(
        [
            "",
            "## Q2. Did probabilities change?",
            "",
            f"- Changed embedding fraction: {attacks['embedding_changed'].astype(bool).mean():.4f}.",
            f"- Changed probability fraction: {attacks['probability_changed'].astype(bool).mean():.4f}.",
            f"- Changed label fraction: {attacks['predicted_label_changed'].astype(bool).mean():.4f}.",
            "",
            "## Q3. Does ASR increase with budget?",
            "",
        ]
    )
    for operator, row in topology_growth.iterrows():
        notes.append(
            f"- {operator}: conditional ASR range {row['min_asr']:.4f}–{row['max_asr']:.4f}."
        )
    notes.extend(
        [
            "",
            "## Q4. Interpretation",
            "",
            "Graph and embedding hashes distinguish topology visibility from classifier behavior. If topology and embeddings change while ASR remains flat, the result is model behavior rather than a stale graph or cache. If topology fails to grow, benign-sampled auxiliary/count saturation remains an attack-generator limitation.",
            "",
            "## Q5. Reporting safety",
            "",
            "These results are safe to report only as a topology-aware supplementary sensitivity experiment. They must not replace the main benign_sampling threat model and must not be described as exact TSGN reproduction.",
            "",
        ]
    )
    (args.output_dir / "diffpool_topology_final_audit.md").write_text(
        "\n".join(notes), encoding="utf-8"
    )


def write_latex(clean, summary, output_dir):
    row = clean.iloc[0]
    clean_values = " & ".join(
        [
            f"{row['accuracy']:.3f}",
            f"{row['macro_f1']:.3f}",
            f"{row['phishing_precision']:.3f}",
            f"{row['phishing_recall']:.3f}",
            f"{row['phishing_f1']:.3f}",
            f"{row['roc_auc']:.3f}",
        ]
    ) + r" \\"
    clean_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Clean performance of the inductive star-form Temporal-TSGN + DiffPool adaptation.}",
        r"\label{tab:diffpool_clean}",
        r"\begin{tabular}{rrrrrr}",
        r"\toprule",
        r"Accuracy & Macro-F1 & Phish. precision & Phish. recall & Phish. F1 & ROC-AUC \\ ",
        r"\midrule",
        clean_values,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    (output_dir / "latex_diffpool_clean_table.tex").write_text(
        "\n".join(clean_lines), encoding="utf-8"
    )
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{Append-only attacks against the inductive star-form Temporal-TSGN + DiffPool adaptation.}",
        r"\label{tab:diffpool_attacks}",
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\toprule",
        r"Operator & Budget & Test phish & Eligible & Success & Global ASR & Cond. ASR & Common ASR & Adv. recall & Prob. drop \\ ",
        r"\midrule",
    ]
    for _, item in summary.iterrows():
        common = "--" if pd.isna(item["common_target_ASR"]) else f"{item['common_target_ASR']:.3f}"
        lines.append(
            f"{latex_escape(item['operator'])} & {int(item['budget'])} & "
            f"{int(item['test_phishing_targets'])} & {int(item['eligible_targets'])} & "
            f"{int(item['successful_attacks'])} & {item['global_ASR']:.3f} & "
            f"{item['conditional_ASR']:.3f} & {common} & "
            f"{item['adversarial_phishing_recall']:.3f} & "
            f"{item['avg_probability_drop']:.3f} \\\\" 
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    (output_dir / "latex_diffpool_attack_summary_table.tex").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def add_common_target_asr(summary, results_path, common_targets):
    summary = summary.copy()
    if not common_targets or not results_path.exists():
        summary["common_target_ASR"] = np.nan
        return summary
    results = pd.read_csv(results_path)
    required = {
        "model",
        "operator",
        "strategy",
        "budget",
        "combined_allocation",
        "address",
        "success",
    }
    if not required.issubset(results.columns):
        summary["common_target_ASR"] = np.nan
        return summary
    selected = results[
        results["address"].astype(str).str.lower().isin(common_targets)
    ].copy()
    groups = ["model", "operator", "strategy", "budget", "combined_allocation"]
    rows = []
    for identity, frame in selected.groupby(groups, dropna=False):
        observed = set(frame["address"].astype(str).str.lower())
        value = (
            float(frame["success"].astype(bool).sum()) / len(common_targets)
            if observed == set(common_targets)
            else np.nan
        )
        rows.append({**dict(zip(groups, identity)), "common_target_ASR": value})
    common = pd.DataFrame(rows)
    summary = summary.drop(columns=["common_target_ASR"], errors="ignore")
    return summary.merge(common, on=groups, how="left")


def comparison_sources(args, diffpool_summary, common_targets):
    frames = []
    ml_summary = args.ml_attack_dir / "attack_summary.csv"
    if ml_summary.exists():
        frame = pd.read_csv(ml_summary)
        frame = frame[frame["strategy"] == "benign_sampling"].copy()
        frame = add_common_target_asr(
            frame, args.ml_attack_dir / "attack_results.csv", common_targets
        )
        frame["detector"] = frame["model"].map(
            {"xgboost": "XGBoost", "lightgbm": "LightGBM"}
        )
        frame["avg_probability_drop"] = frame.get("avg_prob_drop", np.nan)
        frames.append(frame)
    if args.graph2vec_attack_dir is not None:
        graph_candidates = [
            (
                args.graph2vec_attack_dir / "topology_aware_attack_summary.csv",
                args.graph2vec_attack_dir / "topology_aware_attack_results.csv",
            ),
            (
                args.graph2vec_attack_dir / "graph2vec_attack_summary.csv",
                args.graph2vec_attack_dir / "graph2vec_attack_results.csv",
            ),
        ]
        for graph_path, graph_results_path in graph_candidates:
            if not graph_path.exists():
                continue
            frame = pd.read_csv(graph_path)
            frame = add_common_target_asr(
                frame,
                graph_results_path,
                common_targets,
            )
            frame["detector"] = "Inductive Temporal-TSGN + Graph2Vec"
            frames.append(frame)
            break
    frame = diffpool_summary.copy()
    frame["detector"] = DETECTOR_LABEL
    frames.append(frame)
    keep = [
        "detector",
        "model",
        "operator",
        "strategy",
        "budget",
        "combined_allocation",
        "test_phishing_targets",
        "eligible_targets",
        "successful_attacks",
        "global_ASR",
        "conditional_ASR",
        "common_target_ASR",
        "adversarial_phishing_recall",
        "avg_probability_drop",
    ]
    normalized = []
    for candidate in frames:
        for column in keep:
            if column not in candidate:
                candidate[column] = np.nan
        normalized.append(candidate[keep])
    return pd.concat(normalized, ignore_index=True)


def write_comparison(frame, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_dir / "ml_graph2vec_diffpool_attack_summary.csv", index=False)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{Behavior-attack comparison across tabular and graph detectors.}",
        r"\label{tab:ml_graph_diffpool}",
        r"\begin{tabular}{lllrrrr}",
        r"\toprule",
        r"Detector & Operator & Budget & Eligible & Global ASR & Conditional ASR & Common-target ASR \\ ",
        r"\midrule",
    ]
    for _, row in frame.iterrows():
        common = "--" if pd.isna(row["common_target_ASR"]) else f"{row['common_target_ASR']:.3f}"
        lines.append(
            f"{latex_escape(row['detector'])} & {latex_escape(row['operator'])} & "
            f"{int(row['budget'])} & {int(row['eligible_targets'])} & "
            f"{row['global_ASR']:.3f} & {row['conditional_ASR']:.3f} & {common} \\\\" 
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    (output_dir / "latex_ml_graph2vec_diffpool_table.tex").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    colors = {
        "XGBoost": "#4C78A8",
        "LightGBM": "#F58518",
        "Inductive Temporal-TSGN + Graph2Vec": "#54A24B",
        DETECTOR_LABEL: "#B279A2",
    }
    for metric, stem, ylabel in (
        ("global_ASR", "global_asr", "Global ASR"),
        ("conditional_ASR", "conditional_asr", "Conditional ASR"),
        ("common_target_ASR", "common_target_asr", "Common-target ASR"),
    ):
        if metric not in frame or frame[metric].notna().sum() == 0:
            continue
        operators = [
            value
            for value in ("incoming", "outgoing", "diversification", "value", "combined")
            if value in set(frame["operator"])
        ]
        fig, axes = plt.subplots(2, 3, figsize=(13.5, 8), sharey=True)
        axes = np.asarray(axes).ravel()
        for axis, operator in zip(axes, operators):
            selected = frame[frame["operator"] == operator]
            for detector, group in selected.groupby("detector"):
                group = group.groupby("budget", as_index=False)[metric].mean()
                axis.plot(
                    group["budget"],
                    group[metric],
                    marker="o",
                    linewidth=1.8,
                    label=detector,
                    color=colors.get(detector, "#777777"),
                )
            axis.set_title(operator.title())
            axis.set_xlabel("Transaction budget")
            axis.grid(True, alpha=0.25)
        for axis in axes[:3]:
            axis.set_ylabel(ylabel)
        for axis in axes[len(operators) :]:
            axis.axis("off")
        handles = {}
        for axis in axes[: len(operators)]:
            found, labels = axis.get_legend_handles_labels()
            handles.update(dict(zip(labels, found)))
        fig.legend(
            list(handles.values()),
            list(handles),
            loc="lower center",
            ncol=min(4, len(handles)),
            frameon=False,
        )
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        base = output_dir / f"figure_ml_graph2vec_diffpool_{stem}_vs_budget"
        fig.savefig(base.with_suffix(".png"), dpi=300)
        fig.savefig(base.with_suffix(".pdf"))
        plt.close(fig)


def write_reproduction_notes(output_dir, metadata, clean):
    row = clean.iloc[0]
    lines = [
        "# Inductive star-form Temporal-TSGN + DiffPool adaptation",
        "",
        "This is not an exact reproduction of the original TSGN DiffPool result. It is an inductive star-form Temporal-TSGN + DiffPool adaptation trained from scratch on the current address-split dataset.",
        "",
        "## Detector",
        "",
        f"- Input transaction scope: `{metadata['transaction_scope']}`; the default unifies external/normal ETH transfers, internal ETH-transfer records, and downloaded ERC20/ERC721/ERC1155 token-transfer records.",
        "- Input graph: target-centred star-form TN plus its released-code Temporal-TSGN.",
        "- The all-zero sink address is excluded from detector fitting because it is neither an EOA nor a contract account; the saved split is otherwise unchanged.",
        "- No 132-dimensional behavioral feature value is loaded by the detector.",
        "- Two released-style dense DiffPool branches are used, one for TN and one for Temporal-TSGN; their graph embeddings are concatenated for binary classification.",
        f"- Pooling cluster counts: {FIRST_POOL_CLUSTERS} then {SECOND_POOL_CLUSTERS}.",
        f"- Node features: weighted in-degree and weighted out-degree, with `{metadata['node_feature_transform']}` feature transform. `raw` preserves the released TTSGN DiffPool branch for ETH-only scopes; `log1p` is used for ERC-inclusive runs to keep heterogeneous token magnitudes finite without removing ERC topology.",
        "- Masks are applied to DenseSAGE and BatchNorm. Padded nodes are excluded through dense mask arithmetic, avoiding the MPS synchronization caused by boolean indexing; running statistics are reset at the start of every epoch.",
        "",
        "## Inductive and leakage controls",
        "",
        "- DiffPool fitting uses only the saved training addresses.",
        "- A stratified validation subset is taken only from the training split.",
        "- The best checkpoint is selected by validation macro-F1; test predictions never select a checkpoint. By default the model trains for the full requested epoch count, matching the released Diffpool.py loop, unless a positive --patience is explicitly supplied.",
        "- Clean and adversarial test graphs use the same frozen checkpoint and per-sample probability inference.",
        "- Benign attack distributions use only benign training accounts.",
        "",
        "## Dynamic padding and graph preservation",
        "",
        "The released fixed 3000-node input padding is replaced with per-batch dynamic padding. No evaluated graph is truncated or rewritten. The 750/188 DiffPool cluster counts remain fixed model parameters and do not impose an input-node limit. Graphs above the large-graph batching threshold automatically use batch size one.",
        f"The corpus contains {metadata['graph_size_statistics']['tn_nodes']['over_3000']} TN graphs above 3000 nodes; maximum TN nodes={metadata['graph_size_statistics']['tn_nodes']['maximum']}.",
        f"Dense DiffPool feasibility limit: max_dense_nodes={metadata['dense_feasibility']['max_dense_nodes']}. Excluded dense-infeasible graphs={metadata['dense_feasibility']['excluded_dense_infeasible_addresses']}; dense-infeasible test phishing graphs={metadata['dense_feasibility']['excluded_dense_infeasible_test_phishing']}. These graphs are excluded rather than truncated because dense adjacency tensors would require prohibitive memory.",
        "",
        "## Clean performance",
        "",
        f"- Accuracy: {row['accuracy']:.4f}",
        f"- Macro-F1: {row['macro_f1']:.4f}",
        f"- Phishing F1: {row['phishing_f1']:.4f}",
        f"- ROC-AUC: {row['roc_auc']:.4f}",
        f"- Debug subset: {bool(row['debug_subset'])}",
        "",
        "## Remaining limitations",
        "",
        "- This is a dual-branch inductive adaptation; the released repository does not provide the paper's complete TN+Temporal-TSGN DiffPool fusion code.",
        "- Valid-node masked-arithmetic BatchNorm excludes padded nodes without MPS boolean-index synchronization. Unmasked pooled layers retain PyTorch's fused BatchNorm. This is not bitwise equivalent to the released fixed-padding implementation.",
        "- Dense DiffPool has quadratic adjacency memory even with dynamic padding; preserving very large graphs can require substantial CPU/GPU memory.",
        "- Simple DiGraph construction collapses repeated directed transactions, matching released Temporal-TSGN behavior but reducing count sensitivity.",
        "- Token-transfer histories are mapped into the same from/to/value/timestamp graph schema. The released repository does not publish the raw token-normalization code, so ERC20 decimal conversion and ERC721/ERC1155 unit handling are documented reimplementation policy rather than a verifiable released-code detail.",
        "- Accounts without either normal or internal records remain empty graphs; this is a dataset-coverage limitation absent from the paper's curated graph datasets.",
        "- Model-specific conditional ASR must not be interpreted as a common-target comparison.",
        "",
    ]
    (output_dir / "diffpool_reproduction_notes.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main():
    args = parse_args()
    topology_aware = args.strategy == TOPOLOGY_AWARE_STRATEGY
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.comparison_output_dir.mkdir(parents=True, exist_ok=True)
    if topology_aware:
        mixed_main_outputs = [
            args.output_dir / "diffpool_attack_results.csv",
            args.output_dir / "diffpool_attack_summary.csv",
            args.output_dir / "diffpool_generated_transactions.csv",
        ]
        if any(path.exists() for path in mixed_main_outputs):
            raise AssertionError(
                "Topology-aware outputs cannot share a directory with main benign_sampling results"
            )
    runtime = load_torch_runtime()
    torch = runtime["torch"]
    F = runtime["F"]
    DataLoader = runtime["DataLoader"]
    GraphPairDataset = make_dataset_class(runtime["Dataset"])
    DynamicSizeBatchSampler = make_batch_sampler_class(runtime["Sampler"])
    collate = make_collate(torch)
    DualDiffPool = make_model_classes(
        torch, F, runtime["DenseSAGEConv"], runtime["dense_diff_pool"]
    )
    set_seeds(args.seed, torch)
    device = resolve_device(torch)
    mixed_precision = args.mixed_precision == "on" or (
        args.mixed_precision == "auto" and device.type == "cuda"
    )
    if args.mixed_precision == "on" and device.type != "cuda":
        warnings.warn("Mixed precision requested but unavailable; using float32")
        mixed_precision = False
    print(f"Detector: {DETECTOR_LABEL}")
    print(f"Device: {device}; mixed precision={mixed_precision}")
    print(f"Normalization: {NORMALIZATION_VERSION}")
    print(f"Transaction scope: {args.transaction_scope}")
    print(f"Node feature transform: {args.node_feature_transform}")
    checkpoint_dir = resolve_frozen_checkpoint_dir(args) if topology_aware else None
    if topology_aware:
        print("Attack framing: topology-aware supplementary attack (not main threat model)")
        print(f"Frozen checkpoint source: {checkpoint_dir}")

    addresses, labels, unused_columns = load_address_labels(args.input_csv)
    label_lookup = dict(zip(addresses, labels.astype(int)))
    train_addresses, test_addresses, split_source = resolve_split_addresses(
        addresses, labels, args.split_dir, args.split_dir, args.seed
    )
    ml_predictions_path = args.split_dir / "test_predictions.csv"
    if not ml_predictions_path.exists():
        raise FileNotFoundError("ML test_predictions.csv is required to verify split equality")
    ml_test = set(
        pd.read_csv(ml_predictions_path, usecols=["address"])["address"]
        .astype(str)
        .str.lower()
    )
    if set(test_addresses) != ml_test:
        raise AssertionError("DiffPool test split differs from ML baselines")
    if set(train_addresses) & set(test_addresses):
        raise AssertionError("Train/test address overlap")
    observation_timestamp, observation_source = resolve_observation_timestamp(args)
    normal_dir, internal_dir = resolve_raw_directories(args.raw_tx_path)
    graph_dataset_addresses = graph_account_addresses(addresses)
    graph_train_addresses = graph_account_addresses(train_addresses)
    excluded_non_accounts = sorted(set(addresses) - set(graph_dataset_addresses))
    token_directories = {}
    token_coverage = {"complete": True, "token_types": {}}
    if args.transaction_scope == "normal_internal_token":
        token_directories = resolve_token_directories(args.raw_tx_path)
        token_coverage = token_history_coverage(
            graph_dataset_addresses, token_directories
        )
        print(f"Token history coverage complete={token_coverage['complete']}")
        if not token_coverage["complete"] and not args.allow_incomplete_token_data:
            raise RuntimeError(
                "Token downloads are incomplete. Resume the downloader before a "
                "paper run, or use --allow_incomplete_token_data only for a "
                "capped debug smoke test."
            )

    memory_tracker = MemoryTracker()
    memory_tracker.sample("startup")
    checkpoint_source_metadata = None
    if topology_aware:
        checkpoint_source_metadata = json.loads(
            (checkpoint_dir / "diffpool_model_metadata.json").read_text(
                encoding="utf-8"
            )
        )
        if checkpoint_source_metadata.get("uses_132_tabular_feature_values") is not False:
            raise AssertionError("Frozen checkpoint metadata does not exclude 132 features")
        source_normalization = checkpoint_source_metadata.get("architecture", {}).get(
            "normalization"
        )
        if source_normalization != NORMALIZATION_VERSION:
            raise AssertionError(
                "Frozen DiffPool checkpoint predates the dynamic-batch normalization "
                "fix. Retrain the main benign_sampling detector before running the "
                "topology-aware supplementary experiment."
            )
        if checkpoint_source_metadata.get("transaction_scope") != args.transaction_scope:
            raise AssertionError(
                "Frozen DiffPool checkpoint transaction scope differs from this run"
            )
        if (
            checkpoint_source_metadata.get("architecture", {}).get(
                "node_feature_transform"
            )
            != args.node_feature_transform
        ):
            raise AssertionError(
                "Frozen DiffPool checkpoint node feature transform differs from this run"
            )
        source_split = checkpoint_source_metadata.get("split", {})
        if source_split.get("saved_train_address_hash") != address_hash(train_addresses):
            raise AssertionError("Frozen DiffPool checkpoint uses a different train split")
        if source_split.get("saved_test_address_hash") != address_hash(test_addresses):
            raise AssertionError("Frozen DiffPool checkpoint uses a different test split")
        size_path = checkpoint_dir / "diffpool_graph_size_statistics.csv"
        if not size_path.exists():
            raise FileNotFoundError(size_path)
        size_lookup = pd.read_csv(size_path).set_index("address")
        size_lookup.index = size_lookup.index.astype(str).str.lower()
        size_statistics = checkpoint_source_metadata["graph_size_statistics"]
    else:
        print("Scanning graph sizes for all addresses (no graph truncation)...")
        size_lookup = raw_graph_size_estimates(
            list(graph_dataset_addresses),
            normal_dir,
            internal_dir,
            token_directories,
            args.transaction_scope,
        )
        size_statistics = graph_size_summary(size_lookup, args.large_graph_threshold)
        size_lookup.reset_index().to_csv(
            args.output_dir / "diffpool_graph_size_statistics.csv", index=False
        )
        print(json.dumps(size_statistics, indent=2))
    memory_tracker.sample("after_size_scan")

    graph_test_addresses = graph_account_addresses(test_addresses)
    feasible_train_addresses, train_dense_exclusions = split_dense_feasible_addresses(
        sorted(graph_train_addresses),
        size_lookup,
        args.max_dense_nodes,
        "train",
    )
    feasible_test_addresses, test_dense_exclusions = split_dense_feasible_addresses(
        sorted(graph_test_addresses),
        size_lookup,
        args.max_dense_nodes,
        "test",
    )
    dense_exclusions = pd.DataFrame(train_dense_exclusions + test_dense_exclusions)
    if not dense_exclusions.empty:
        dense_exclusions = dense_exclusions.sort_values(
            ["reason", "max_branch_nodes"], ascending=[True, False]
        )
        dense_exclusions.to_csv(
            args.output_dir / "diffpool_dense_infeasible_addresses.csv",
            index=False,
        )
    print(
        f"DiffPool dense feasibility: train {len(feasible_train_addresses)}/"
        f"{len(graph_train_addresses)}, test {len(feasible_test_addresses)}/"
        f"{len(graph_test_addresses)} under max_dense_nodes={args.max_dense_nodes}"
    )
    if not dense_exclusions.empty:
        largest = dense_exclusions.head(5)[
            ["address", "split", "max_branch_nodes", "reason"]
        ].to_dict("records")
        print(
            f"Excluded {len(dense_exclusions)} dense-infeasible graph(s); "
            f"largest examples={largest}"
        )
    if len(set(label_lookup[address] for address in feasible_train_addresses)) < 2:
        raise RuntimeError("Dense-feasible training pool has fewer than two classes")
    if not feasible_test_addresses:
        raise RuntimeError("No dense-feasible test addresses remain")

    if topology_aware:
        source_pool_count = int(
            checkpoint_source_metadata["training"]["selected_training_pool"]
        )
        source_cap = (
            source_pool_count
            if source_pool_count < len(graph_train_addresses)
            else None
        )
        selected_training_pool = stratified_cap(
            sorted(feasible_train_addresses), label_lookup, source_cap, args.seed
        )
    else:
        selected_training_pool = stratified_cap(
            sorted(feasible_train_addresses),
            label_lookup,
            args.max_train_samples,
            args.seed,
        )
    training_addresses, validation_addresses = train_test_split(
        selected_training_pool,
        test_size=args.validation_size,
        random_state=args.seed,
        stratify=[label_lookup[address] for address in selected_training_pool],
    )
    if topology_aware:
        source_split = checkpoint_source_metadata.get("split", {})
        if source_split.get("model_training_address_hash") != address_hash(
            training_addresses
        ):
            raise AssertionError(
                "Topology-aware run reconstructed a different DiffPool model-training "
                "partition; use the checkpoint's seed and validation_size."
            )
        if source_split.get("validation_address_hash") != address_hash(
            validation_addresses
        ):
            raise AssertionError(
                "Topology-aware run reconstructed a different DiffPool validation "
                "partition; use the checkpoint's seed and validation_size."
            )
    debug_subset = (
        bool(checkpoint_source_metadata.get("debug_subset"))
        if topology_aware
        else args.max_train_samples is not None
    ) or args.max_targets is not None
    evaluated_test = choose_debug_test_addresses(
        feasible_test_addresses, label_lookup, args.max_targets, args.seed
    )
    print(
        f"Saved train={len(train_addresses)}, model train={len(training_addresses)}, "
        f"validation={len(validation_addresses)}, saved test={len(test_addresses)}, "
        f"dense-feasible test={len(feasible_test_addresses)}, evaluated test="
        f"{len(evaluated_test)}, excluded non-account sinks={len(excluded_non_accounts)}, "
        f"dense-infeasible={len(dense_exclusions)}"
    )

    store = GraphPairStore(
        args.output_dir / "graph_cache",
        normal_dir,
        internal_dir,
        token_directories,
        load_tsgn_modules(args.tsgn_dir)[1],
        load_tsgn_modules(args.tsgn_dir)[2],
        args.transaction_scope,
        args.node_feature_transform,
    )
    TestDataset = GraphPairDataset(evaluated_test, label_lookup, store)
    test_sampler = DynamicSizeBatchSampler(
        evaluated_test,
        size_lookup,
        args.batch_size,
        args.large_graph_threshold,
        False,
        args.seed,
    )
    test_loader = DataLoader(
        TestDataset,
        batch_sampler=test_sampler,
        collate_fn=collate,
        num_workers=0,
    )

    model = DualDiffPool().to(device)
    topology_source_clean_probability_max_difference = None
    if topology_aware:
        checkpoint_path = checkpoint_dir / "diffpool_best_checkpoint.pt"
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
        if checkpoint.get("detector_label") != DETECTOR_LABEL:
            raise AssertionError("Checkpoint detector label does not match DiffPool")
        if (
            checkpoint.get("architecture", {}).get("normalization")
            != NORMALIZATION_VERSION
        ):
            raise AssertionError(
                "Checkpoint payload does not contain the required normalization version"
            )
        if (
            checkpoint.get("architecture", {}).get("transaction_scope")
            != args.transaction_scope
        ):
            raise AssertionError(
                "Checkpoint payload transaction scope differs from this run"
            )
        if (
            checkpoint.get("architecture", {}).get("node_feature_transform")
            != args.node_feature_transform
        ):
            raise AssertionError(
                "Checkpoint payload node feature transform differs from this run"
            )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        history_path = checkpoint_dir / "diffpool_training_history.csv"
        history = (
            pd.read_csv(history_path).to_dict("records")
            if history_path.exists()
            else []
        )
    else:
        TrainDataset = GraphPairDataset(training_addresses, label_lookup, store)
        ValidationDataset = GraphPairDataset(validation_addresses, label_lookup, store)
        train_sampler = DynamicSizeBatchSampler(
            training_addresses,
            size_lookup,
            args.batch_size,
            args.large_graph_threshold,
            True,
            args.seed,
        )
        validation_sampler = DynamicSizeBatchSampler(
            validation_addresses,
            size_lookup,
            args.batch_size,
            args.large_graph_threshold,
            False,
            args.seed,
        )
        train_loader = DataLoader(
            TrainDataset,
            batch_sampler=train_sampler,
            collate_fn=collate,
            num_workers=0,
        )
        validation_loader = DataLoader(
            ValidationDataset,
            batch_sampler=validation_sampler,
            collate_fn=collate,
            num_workers=0,
        )
        checkpoint_path = args.output_dir / "diffpool_best_checkpoint.pt"
        history, checkpoint = train_model(
            model,
            train_loader,
            train_sampler,
            validation_loader,
            device,
            args,
            torch,
            F,
            checkpoint_path,
            mixed_precision,
            memory_tracker,
        )
        pd.DataFrame(history).to_csv(
            args.output_dir / "diffpool_training_history.csv", index=False
        )
    frozen_before = model_fingerprint(model, torch)
    if topology_aware:
        recorded_fingerprint = checkpoint_source_metadata.get("checkpoint", {}).get(
            "fingerprint_before_test_inference"
        )
        if recorded_fingerprint != frozen_before:
            raise AssertionError(
                "Frozen checkpoint file does not match its main-run metadata fingerprint"
            )
    clean_predictions = evaluate_loader(
        model,
        test_loader,
        device,
        torch,
        mixed_precision,
        memory_tracker,
        include_embedding_hash=topology_aware,
    )
    clean_predictions.to_csv(
        args.output_dir
        / (
            "diffpool_topology_aware_clean_predictions.csv"
            if topology_aware
            else "diffpool_clean_predictions.csv"
        ),
        index=False,
    )
    if topology_aware:
        source_clean_path = checkpoint_dir / "diffpool_clean_predictions.csv"
        if not source_clean_path.exists():
            raise FileNotFoundError(
                "Main-run clean predictions are required to verify frozen topology inference: "
                f"{source_clean_path}"
            )
        source_clean = pd.read_csv(source_clean_path)
        required_clean_columns = {
            "address",
            "prediction",
            "phishing_probability",
        }
        if not required_clean_columns.issubset(source_clean.columns):
            raise ValueError("Main-run clean prediction schema is incomplete")
        source_clean["address"] = (
            source_clean["address"].astype(str).str.strip().str.lower()
        )
        current_clean = clean_predictions.copy()
        current_clean["address"] = (
            current_clean["address"].astype(str).str.strip().str.lower()
        )
        comparison = current_clean.merge(
            source_clean[list(required_clean_columns)],
            on="address",
            how="left",
            suffixes=("_current", "_source"),
            validate="one_to_one",
        )
        if comparison["prediction_source"].isna().any():
            raise AssertionError(
                "Topology-aware clean targets are absent from main-run predictions"
            )
        if not np.array_equal(
            comparison["prediction_current"].to_numpy(dtype=int),
            comparison["prediction_source"].to_numpy(dtype=int),
        ):
            raise AssertionError(
                "Frozen topology-aware inference changed main-run clean predictions"
            )
        topology_source_clean_probability_max_difference = float(
            np.max(
                np.abs(
                    comparison["phishing_probability_current"].to_numpy(dtype=float)
                    - comparison["phishing_probability_source"].to_numpy(dtype=float)
                )
            )
        ) if len(comparison) else 0.0
        if topology_source_clean_probability_max_difference > 1e-6:
            raise AssertionError(
                "Frozen topology-aware clean probabilities differ from the main run: "
                f"max_abs_difference={topology_source_clean_probability_max_difference:.3g}"
            )
    clean_probability_diagnostics = probability_diagnostics(clean_predictions)
    print(
        "Clean probability diagnostics: "
        f"interior={clean_probability_diagnostics['interior_fraction']:.4f}; "
        f"saturated_low={clean_probability_diagnostics['saturated_low_fraction']:.4f}; "
        f"saturated_high={clean_probability_diagnostics['saturated_high_fraction']:.4f}"
    )
    if clean_probability_diagnostics["interior_fraction"] < 0.5:
        warnings.warn(
            "More than half of clean DiffPool probabilities are numerically "
            "saturated; probability-drop metrics require caution."
        )
    clean = pd.DataFrame([classification_metrics(clean_predictions, debug_subset)])
    clean.to_csv(
        args.output_dir
        / (
            "diffpool_topology_aware_clean_performance.csv"
            if topology_aware
            else "diffpool_clean_performance.csv"
        ),
        index=False,
    )
    if model_fingerprint(model, torch) != frozen_before:
        raise AssertionError("Clean test inference updated the DiffPool checkpoint")

    original_full_test_phishing = {
        address for address in test_addresses if label_lookup[address] == 1
    }
    full_test_phishing = {
        address for address in feasible_test_addresses if label_lookup[address] == 1
    }
    dense_excluded_test_phishing = sorted(
        original_full_test_phishing - full_test_phishing
    )
    clean_lookup = clean_predictions.set_index("address")
    evaluated_phishing = [
        address for address in evaluated_test if label_lookup[address] == 1
    ]
    eligible = [
        address
        for address in evaluated_phishing
        if int(clean_lookup.loc[address, "prediction"]) == 1
    ]
    external_sets = load_external_eligible_sets(
        args.ml_attack_dir, args.graph2vec_attack_dir
    )
    if topology_aware:
        main_diffpool_results = checkpoint_dir / "diffpool_attack_results.csv"
        if main_diffpool_results.exists():
            main_frame = pd.read_csv(main_diffpool_results, usecols=["address"])
            external_sets["main_diffpool"] = set(
                main_frame["address"].astype(str).str.lower()
            )
    common_targets = set(eligible)
    for values in external_sets.values():
        common_targets &= values
    print(
        f"Full test phishing={len(original_full_test_phishing)}; "
        f"dense-feasible phishing={len(full_test_phishing)}; evaluated phishing="
        f"{len(evaluated_phishing)}; DiffPool eligible={len(eligible)}; "
        f"common targets={len(common_targets)}; dense-excluded phishing="
        f"{len(dense_excluded_test_phishing)}"
    )

    benign_train = sorted(
        address for address in train_addresses if label_lookup[address] == 0
    )
    sampler, benign_metadata = estimate_benign_behavior(
        benign_train, normal_dir, observation_timestamp
    )
    if benign_metadata.get("source_split") != "train":
        raise AssertionError("Benign sampler is not training-only")
    (args.output_dir / "diffpool_benign_behavior_statistics.json").write_text(
        json.dumps(benign_metadata, indent=2), encoding="utf-8"
    )

    generated_file = (
        args.output_dir
        / (
            "diffpool_topology_aware_generated_transactions.csv"
            if topology_aware
            else "diffpool_generated_transactions.csv"
        )
    ).open("w", encoding="utf-8", newline="")
    generated_writer = csv.DictWriter(
        generated_file,
        fieldnames=(TOPOLOGY_GENERATED_COLUMNS if topology_aware else GENERATED_COLUMNS),
    )
    generated_writer.writeheader()
    attack_rows = []
    try:
        for target_position, address in enumerate(eligible, start=1):
            normal_data, internal_data = load_history(address, normal_dir, internal_dir)
            token_histories = (
                load_token_histories(address, token_directories)
                if token_directories
                else {}
            )
            historical_rows = list(normal_data.get("result", []))
            metadata = history_metadata(address, normal_data, internal_data)
            clean_pair = store.get(address)
            normalized_rows = normalize_scoped_tn_rows(
                address,
                normal_data,
                internal_data,
                args.transaction_scope,
                token_histories,
            )
            historical_nodes = {
                str(value).lower()
                for row in normalized_rows
                for value in (row["from"], row["to"])
            }
            clean_pred = int(clean_lookup.loc[address, "prediction"])
            clean_probability = float(
                clean_lookup.loc[address, "phishing_probability"]
            )
            clean_embedding_hash = (
                str(clean_lookup.loc[address, "embedding_hash"])
                if topology_aware
                else None
            )
            for operator in args.operators:
                combined_allocation = (
                    args.combined_allocation
                    if operator == "combined"
                    else "not_applicable"
                )
                for budget in args.budgets:
                    if topology_aware:
                        generated, _, _, unique_generated_aux = (
                            topology_aware_transactions(
                                address,
                                operator,
                                budget,
                                combined_allocation,
                                metadata,
                                observation_timestamp,
                                sampler,
                                historical_nodes,
                                args,
                            )
                        )
                    else:
                        generated, _, _ = generate_transactions(
                            address=address,
                            model_name=MODEL_ID,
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
                        unique_generated_aux = generated_costs(generated)[
                            "auxiliary_address_count"
                        ]
                    timestamps = [int(item["generated_timestamp"]) for item in generated]
                    if not timestamps or any(
                        timestamp <= observation_timestamp
                        or timestamp <= metadata["latest_timestamp"]
                        for timestamp in timestamps
                    ):
                        raise AssertionError("Generated transaction is not append-only")
                    if any(
                        later <= earlier
                        for earlier, later in zip(timestamps, timestamps[1:])
                    ):
                        raise AssertionError("Generated timestamps are not strictly increasing")
                    adversarial_normal = append_normal_transactions(normal_data, generated)
                    if adversarial_normal.get("result", [])[: len(historical_rows)] != historical_rows:
                        raise AssertionError("Historical transaction content/order changed")
                    if len(adversarial_normal.get("result", [])) != len(
                        historical_rows
                    ) + len(generated):
                        raise AssertionError("Generated transactions were not appended")
                    for transaction in generated:
                        value_wei = int(transaction["value"])
                        generated_row = {
                                "address": address,
                                "model": MODEL_ID,
                                "operator": operator,
                                "strategy": args.strategy,
                                "budget": budget,
                                "combined_allocation": combined_allocation,
                                "synthetic_tx_id": transaction["synthetic_tx_id"],
                                "from_address": transaction["from"],
                                "to_address": transaction["to"],
                                "value_wei": value_wei,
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
                        if topology_aware:
                            generated_row.update(
                                {
                                    "topology_aware_auxiliary": True,
                                    "unique_generated_aux_addresses": unique_generated_aux,
                                }
                            )
                        generated_writer.writerow(generated_row)
                    adversarial_pair = build_graph_pair(
                        address,
                        adversarial_normal,
                        internal_data,
                        token_histories,
                        store.nx,
                        store.module,
                        args.transaction_scope,
                        args.node_feature_transform,
                    )
                    if topology_aware:
                        adv_pred, adv_probability, adv_embedding_hash = predict_pair(
                            model,
                            adversarial_pair,
                            1,
                            collate,
                            DataLoader,
                            device,
                            torch,
                            mixed_precision,
                            include_embedding_hash=True,
                        )
                    else:
                        adv_pred, adv_probability = predict_pair(
                            model,
                            adversarial_pair,
                            1,
                            collate,
                            DataLoader,
                            device,
                            torch,
                            mixed_precision,
                        )
                        adv_embedding_hash = None
                    costs = generated_costs(generated)
                    attack_row = {
                            "model": MODEL_ID,
                            "operator": operator,
                            "strategy": args.strategy,
                            "budget": budget,
                            "combined_allocation": combined_allocation,
                            "address": address,
                            "true_label": 1,
                            "clean_pred": clean_pred,
                            "adv_pred": adv_pred,
                            "clean_phishing_prob": clean_probability,
                            "adv_phishing_prob": adv_probability,
                            "probability_drop": clean_probability - adv_probability,
                            "success": bool(adv_pred == 0),
                            "actual_added_tx_count": len(generated),
                            "auxiliary_address_count": costs["auxiliary_address_count"],
                            "total_incoming_value_eth": costs["total_incoming_value"] / 1e18,
                            "total_outgoing_value_eth": costs["total_outgoing_value"] / 1e18,
                            "total_transferred_value_eth": costs["total_transferred_value"] / 1e18,
                            "attack_start_timestamp": generated[0]["attack_start_timestamp"],
                            "first_generated_timestamp": min(timestamps),
                            "last_generated_timestamp": max(timestamps),
                            "attack_time_span_seconds": max(timestamps) - min(timestamps),
                            "tn_nodes": adversarial_pair["tn"]["number_of_nodes"],
                            "temporal_tsgn_nodes": adversarial_pair["temporal"]["number_of_nodes"],
                            "evaluation_success": True,
                        }
                    if topology_aware:
                        topology_fields = {
                            "topology_aware_auxiliary": True,
                            "unique_generated_aux_addresses": unique_generated_aux,
                            "clean_tn_nodes": clean_pair["tn"]["number_of_nodes"],
                            "adv_tn_nodes": adversarial_pair["tn"]["number_of_nodes"],
                            "new_tn_nodes": adversarial_pair["tn"]["number_of_nodes"]
                            - clean_pair["tn"]["number_of_nodes"],
                            "clean_tn_edges": clean_pair["tn"]["number_of_edges"],
                            "adv_tn_edges": adversarial_pair["tn"]["number_of_edges"],
                            "new_tn_edges": adversarial_pair["tn"]["number_of_edges"]
                            - clean_pair["tn"]["number_of_edges"],
                            "clean_temporal_tsgn_nodes": clean_pair["temporal"][
                                "number_of_nodes"
                            ],
                            "adv_temporal_tsgn_nodes": adversarial_pair["temporal"][
                                "number_of_nodes"
                            ],
                            "new_temporal_tsgn_nodes": adversarial_pair["temporal"][
                                "number_of_nodes"
                            ]
                            - clean_pair["temporal"]["number_of_nodes"],
                            "clean_temporal_tsgn_edges": clean_pair["temporal"][
                                "number_of_edges"
                            ],
                            "adv_temporal_tsgn_edges": adversarial_pair["temporal"][
                                "number_of_edges"
                            ],
                            "new_temporal_tsgn_edges": adversarial_pair["temporal"][
                                "number_of_edges"
                            ]
                            - clean_pair["temporal"]["number_of_edges"],
                            "clean_embedding_hash": clean_embedding_hash,
                            "adv_embedding_hash": adv_embedding_hash,
                            "embedding_changed": clean_embedding_hash
                            != adv_embedding_hash,
                            "probability_changed": not math.isclose(
                                clean_probability,
                                adv_probability,
                                rel_tol=0.0,
                                abs_tol=1e-15,
                            ),
                            "predicted_label_changed": clean_pred != adv_pred,
                        }
                        expected_new_tn_nodes = unique_generated_aux + int(
                            address.lower() not in historical_nodes
                        )
                        if topology_fields["new_tn_nodes"] != expected_new_tn_nodes:
                            raise AssertionError(
                                "Topology-aware auxiliary/target nodes do not match TN growth"
                            )
                        attack_row.update(topology_fields)
                    attack_rows.append(attack_row)
                    memory_tracker.sample("adversarial_inference")
            print(f"  attacked eligible targets: {target_position}/{len(eligible)}")
    finally:
        generated_file.close()

    attacks = pd.DataFrame(
        attack_rows,
        columns=(TOPOLOGY_RESULT_COLUMNS if topology_aware else ATTACK_RESULT_COLUMNS),
    )
    if topology_aware:
        attacks.to_csv(
            args.output_dir / "diffpool_topology_aware_attack_results.csv",
            index=False,
        )
        summary = summarize_topology_attacks(
            attacks,
            len(full_test_phishing),
            len(eligible),
            common_targets,
            debug_subset,
        )
        summary.to_csv(
            args.output_dir / "diffpool_topology_aware_attack_summary.csv",
            index=False,
        )
        visibility = topology_visibility_summary(attacks)
        visibility.to_csv(
            args.output_dir / "diffpool_topology_visibility_summary.csv",
            index=False,
        )
    else:
        attacks.to_csv(args.output_dir / "diffpool_attack_results.csv", index=False)
        summary = summarize_attacks(
            attacks,
            len(full_test_phishing),
            len(eligible),
            common_targets,
            debug_subset,
        )
        summary.to_csv(args.output_dir / "diffpool_attack_summary.csv", index=False)
    frozen_after = model_fingerprint(model, torch)
    if frozen_after != frozen_before:
        raise AssertionError("Adversarial inference updated the DiffPool checkpoint")

    if device.type == "cuda":
        accelerator_peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
    else:
        accelerator_peak_mb = None
    metadata_output = {
        "model_id": MODEL_ID,
        "detector_label": DETECTOR_LABEL,
        "scientific_framing": "inductive star-form adaptation; not exact original TSGN DiffPool",
        "training_uses_only_saved_training_addresses": True,
        "validation_source": "stratified subset of saved training addresses",
        "checkpoint_selected_by": "validation macro-F1",
        "test_used_for_model_selection": False,
        "adversarial_training": False,
        "excluded_non_account_addresses": excluded_non_accounts,
        "dense_feasibility": {
            "max_dense_nodes": int(args.max_dense_nodes),
            "limit_enabled": int(args.max_dense_nodes) > 0,
            "saved_train_addresses": len(train_addresses),
            "graph_train_addresses": len(graph_train_addresses),
            "dense_feasible_train_addresses": len(feasible_train_addresses),
            "saved_test_addresses": len(test_addresses),
            "graph_test_addresses": len(graph_test_addresses),
            "dense_feasible_test_addresses": len(feasible_test_addresses),
            "excluded_dense_infeasible_addresses": int(len(dense_exclusions)),
            "excluded_dense_infeasible_test_phishing": int(
                len(dense_excluded_test_phishing)
            ),
            "exclusion_file": str(
                args.output_dir / "diffpool_dense_infeasible_addresses.csv"
            )
            if not dense_exclusions.empty
            else None,
            "reason": (
                "DiffPool uses dense adjacency tensors; graphs above the node "
                "limit are excluded rather than truncated or rewritten."
            ),
        },
        "transaction_scope": args.transaction_scope,
        "node_feature_transform": args.node_feature_transform,
        "normal_transactions_only": args.transaction_scope == "normal",
        "includes_internal_eth_transactions": args.transaction_scope
        in ("normal_internal", "normal_internal_token"),
        "includes_token_transfer_records": args.transaction_scope
        == "normal_internal_token",
        "token_history_coverage": token_coverage,
        "uses_132_tabular_feature_values": False,
        "dynamic_batch_padding": True,
        "graph_cache_schema_version": GRAPH_CACHE_SCHEMA_VERSION,
        "graph_cache_key_includes_raw_file_size_and_mtime": True,
        "graph_truncation": False,
        "graphs_dropped_for_size": 0,
        "large_graph_batch_size": 1,
        "large_graph_threshold": args.large_graph_threshold,
        "architecture": {
            "branches": ["tn", "temporal_tsgn"],
            "node_features": ["weighted_in_degree", "weighted_out_degree"],
            "dense_sage_layers_per_gnn": 3,
            "hidden_channels": HIDDEN_CHANNELS,
            "first_pool_clusters": FIRST_POOL_CLUSTERS,
            "second_pool_clusters": SECOND_POOL_CLUSTERS,
            "embedding_dimension_per_branch": EMBEDDING_DIMENSION,
            "fusion": "concatenate then Linear(128,64) then Linear(64,2)",
            "mask_handling": "DenseSAGE masks plus synchronization-free masked arithmetic BatchNorm",
            "normalization": NORMALIZATION_VERSION,
            "transaction_scope": args.transaction_scope,
            "node_feature_transform": args.node_feature_transform,
            "auxiliary_loss_weight": args.aux_loss_weight,
        },
        "optimizer": {
            "name": "Adam",
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
        },
        "training": {
            "requested_epochs": args.epochs,
            "epochs_completed": len(history),
            "best_epoch": int(checkpoint["best_epoch"]),
            "best_validation_macro_f1": float(
                checkpoint["best_validation_macro_f1"]
            ),
            "early_stopping_patience": args.patience,
            "early_stopping_enabled": args.patience > 0,
            "batch_size": args.batch_size,
            "selected_training_pool": len(selected_training_pool),
            "model_training_addresses": len(training_addresses),
            "validation_addresses": len(validation_addresses),
        },
        "split": {
            "source": split_source,
            "saved_train_address_hash": address_hash(train_addresses),
            "saved_test_address_hash": address_hash(test_addresses),
            "model_training_address_hash": address_hash(training_addresses),
            "validation_address_hash": address_hash(validation_addresses),
            "matches_ml_test_predictions": True,
        },
        "observation_timestamp": observation_timestamp,
        "observation_timestamp_source": observation_source,
        "graph_size_statistics": size_statistics,
        "clean_probability_diagnostics": clean_probability_diagnostics,
        "memory": {
            "device": str(device),
            "mixed_precision_enabled": mixed_precision,
            "rss_samples": memory_tracker.samples,
            "peak_process_rss_mb": memory_tracker.peak_rss_mb,
            "peak_accelerator_allocated_mb": accelerator_peak_mb,
        },
        "checkpoint": {
            "path": str(checkpoint_path),
            "fingerprint_before_test_inference": frozen_before,
            "fingerprint_after_adversarial_inference": frozen_after,
            "frozen_inference_verified": frozen_before == frozen_after,
        },
        "versions": {
            "python": sys.version,
            "torch": torch.__version__,
            "torch_geometric": runtime["torch_geometric"].__version__,
            "networkx": store.nx.__version__,
            "numpy": np.__version__,
            "sklearn": sklearn_version,
        },
        "unused_tabular_feature_count": len(unused_columns),
        "debug_subset": debug_subset,
        "external_common_target_models": sorted(external_sets),
        "attack_strategy": args.strategy,
        "topology_aware_supplementary_attack": topology_aware,
        "checkpoint_reused_without_training": topology_aware,
        "checkpoint_source_directory": str(checkpoint_dir)
        if checkpoint_dir is not None
        else None,
        "topology_source_clean_probability_max_difference": (
            topology_source_clean_probability_max_difference
        ),
    }
    metadata_name = (
        "diffpool_topology_aware_model_metadata.json"
        if topology_aware
        else "diffpool_model_metadata.json"
    )
    (args.output_dir / metadata_name).write_text(
        json.dumps(metadata_output, indent=2), encoding="utf-8"
    )
    if topology_aware:
        write_diffpool_topology_outputs(
            args,
            attacks,
            summary,
            visibility,
            checkpoint_dir,
            clean,
        )
    else:
        write_latex(clean, summary, args.output_dir)
        write_reproduction_notes(args.output_dir, metadata_output, clean)
        comparison = comparison_sources(args, summary, common_targets)
        write_comparison(comparison, args.comparison_output_dir)

    clean_row = clean.iloc[0]
    print(
        f"Clean accuracy={clean_row['accuracy']:.4f}; macro-F1="
        f"{clean_row['macro_f1']:.4f}; phishing-F1={clean_row['phishing_f1']:.4f}"
    )
    print(
        f"Large graphs preserved: over3000={size_statistics['tn_nodes']['over_3000']}; "
        f"maximum nodes={size_statistics['tn_nodes']['maximum']}; truncation=0"
    )
    print(
        f"Peak process RSS={memory_tracker.peak_rss_mb:.1f} MiB; "
        f"checkpoint frozen={frozen_before == frozen_after}"
    )
    if debug_subset:
        print("WARNING: debug subset active; these are smoke-test results only")


if __name__ == "__main__":
    main()
