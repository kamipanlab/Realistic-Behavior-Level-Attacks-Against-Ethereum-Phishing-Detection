#!/usr/bin/env python3
# KamiPan Lab 2026
"""Run append-only attacks against Inductive Temporal-TSGN + Graph2Vec.

The detector uses no 132-dimensional behavioral feature.  It trains two
Graph2Vec/Doc2Vec representation models on clean training graphs only: one for
the unified external+internal ETH transaction network (TN), and one for its
Temporal-TSGN.  Both models are
then frozen.  Clean and adversarial test graphs are embedded with the same
inductive ``infer_vector`` operation, their embeddings are concatenated, and a
PCA -> StandardScaler -> released-configuration RandomForest pipeline scores
them.

This is a leakage-free inductive adaptation, not an exact reproduction of the
paper's transductive Graph2Vec experiment and not the headline DiffPool result.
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
from sklearn import __version__ as sklearn_version
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for import_path in (SCRIPT_DIR, REPO_ROOT):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from analyze_feature_importance import resolve_split_addresses  # noqa: E402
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
    synthetic_address,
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


MODEL_ID = "inductive_temporal_tsgn_graph2vec"
DETECTOR_LABEL = "Inductive Temporal-TSGN + Graph2Vec"
PAPER_WL_HEIGHT = 3
RELEASED_WL_DEFAULT = 2
RF_CONFIGURATION = {
    "estimator": "RandomForestClassifier",
    "random_state": 1,
    "class_weight": None,
    "param_grid": {"n_estimators": [20, 50, 100, 200]},
    "cv": 10,
    "scoring": "default_accuracy",
}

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
    "evaluation_success",
]

ATTACK_SUMMARY_COLUMNS = [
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
    "adversarial_phishing_recall",
    "avg_clean_phishing_prob",
    "avg_adv_phishing_prob",
    "avg_probability_drop",
    "debug_subset",
]

TOPOLOGY_AWARE_STRATEGY = "topology_aware_benign_sampling"
TOPOLOGY_RESULT_COLUMNS = [
    "topology_aware_auxiliary",
    "unique_generated_aux_addresses",
    "new_tn_nodes",
    "new_tn_edges",
    "new_temporal_tsgn_nodes",
    "new_temporal_tsgn_edges",
    "clean_wl_token_count",
    "adv_wl_token_count",
    "wl_token_change_count",
    "known_token_fraction_clean",
    "known_token_fraction_adv",
    "oov_token_fraction_adv",
]
TOPOLOGY_ATTACK_RESULT_COLUMNS = ATTACK_RESULT_COLUMNS + TOPOLOGY_RESULT_COLUMNS
TOPOLOGY_SUMMARY_COLUMNS = ATTACK_SUMMARY_COLUMNS + [
    "common_target_count",
    "common_target_successes",
    "common_target_ASR",
    "avg_actual_added_tx_count",
    "avg_unique_generated_aux_addresses",
    "avg_new_tn_nodes",
    "avg_new_tn_edges",
    "avg_new_temporal_tsgn_nodes",
    "avg_new_temporal_tsgn_edges",
    "avg_wl_token_change_count",
    "avg_oov_token_fraction_adv",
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
TOPOLOGY_GENERATED_COLUMNS = GENERATED_COLUMNS + [
    "topology_aware_auxiliary",
    "unique_generated_aux_addresses",
]
PYTHON_HASH_REEXEC_MARKER = "GRAPH2VEC_PYTHONHASHSEED_READY"


def ensure_deterministic_python_hash_seed(seed):
    """Restart once with a fixed hash seed before any Doc2Vec work.

    Gensim 4.3.x initializes ``infer_vector`` with Python's process-salted
    built-in ``hash()``. NumPy/Gensim seeds alone therefore do not make
    inductive embeddings reproducible across separate main/topology runs.
    ``PYTHONHASHSEED`` is read only at interpreter startup, so setting the
    environment variable without a one-time exec would be ineffective.
    """
    desired = str(int(seed))
    if os.environ.get("PYTHONHASHSEED") == desired:
        return
    if os.environ.get(PYTHON_HASH_REEXEC_MARKER) == "1":
        raise RuntimeError("Unable to establish deterministic PYTHONHASHSEED")
    environment = os.environ.copy()
    environment["PYTHONHASHSEED"] = desired
    environment[PYTHON_HASH_REEXEC_MARKER] = "1"
    os.execvpe(
        sys.executable,
        [sys.executable, *sys.argv],
        environment,
    )


def load_gensim():
    """Import Gensim with an actionable error for incompatible environments."""
    try:
        from gensim import __version__ as gensim_version
        from gensim.models.doc2vec import Doc2Vec, TaggedDocument
    except Exception as error:
        raise RuntimeError(
            "Graph2Vec requires a compatible Gensim runtime. Tested versions are "
            "gensim==4.3.3, numpy==1.26.4, and scipy==1.12.0. Install these in an "
            "isolated environment; do not replace the ML baseline environment."
        ) from error
    return Doc2Vec, TaggedDocument, gensim_version


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_csv", type=Path, required=True)
    parser.add_argument("--raw_tx_path", type=Path, required=True)
    parser.add_argument("--tsgn_dir", type=Path, required=True)
    parser.add_argument("--ml_attack_dir", type=Path, required=True)
    parser.add_argument("--split_dir", type=Path, required=True)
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
            "Ethereum transaction records used to construct each graph. "
            "normal_internal_token is the closest available match to the "
            "paper's homogeneous transaction-network scope."
        ),
    )
    parser.add_argument(
        "--allow_incomplete_token_data",
        action="store_true",
        help="Debug only: treat missing token files as empty instead of failing.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_targets", type=int)
    parser.add_argument(
        "--max_train_samples",
        type=int,
        help="Debug-only stratified cap; omit for paper results.",
    )
    parser.add_argument("--wl_height", type=int, default=PAPER_WL_HEIGHT)
    parser.add_argument("--vector_size", type=int, default=1024)
    parser.add_argument("--doc2vec_epochs", type=int, default=1000)
    parser.add_argument("--doc2vec_workers", type=int, default=1)
    parser.add_argument("--doc2vec_min_count", type=int, default=5)
    parser.add_argument("--doc2vec_window", type=int, default=0)
    parser.add_argument("--doc2vec_alpha", type=float, default=0.025)
    parser.add_argument("--doc2vec_min_alpha", type=float, default=0.0001)
    parser.add_argument("--doc2vec_sample", type=float, default=0.0001)
    parser.add_argument("--inference_epochs", type=int, default=100)
    parser.add_argument("--inference_alpha", type=float, default=0.025)
    parser.add_argument("--inference_min_alpha", type=float, default=0.0001)
    parser.add_argument(
        "--observation_timestamp",
        type=int,
        help="Override the shared Section 5.3 observation timestamp.",
    )
    args = parser.parse_args()
    try:
        args.operators = parse_csv_choices(
            args.operators, ALLOWED_OPERATORS, "--operators"
        )
        args.budgets = parse_budgets(args.budgets)
    except argparse.ArgumentTypeError as error:
        parser.error(str(error))
    positive_names = (
        "max_aux_addresses",
        "wl_height",
        "vector_size",
        "doc2vec_epochs",
        "doc2vec_workers",
        "doc2vec_min_count",
        "inference_epochs",
    )
    for name in positive_names:
        if getattr(args, name) < 1:
            parser.error(f"--{name} must be positive")
    if args.max_targets is not None and args.max_targets < 1:
        parser.error("--max_targets must be positive")
    if args.max_train_samples is not None and args.max_train_samples < 20:
        parser.error("--max_train_samples must be at least 20 for cv=10")
    if args.allow_incomplete_token_data and not (
        args.max_train_samples is not None and args.max_targets is not None
    ):
        parser.error(
            "--allow_incomplete_token_data is restricted to runs that set both "
            "--max_train_samples and --max_targets"
        )
    for name in (
        "input_csv",
        "raw_tx_path",
        "tsgn_dir",
        "ml_attack_dir",
        "split_dir",
        "output_dir",
        "comparison_output_dir",
    ):
        setattr(args, name, getattr(args, name).resolve())
    return args


def load_address_labels(path):
    """Load only address and label; never read the 132 feature values."""
    header = pd.read_csv(path, nrows=0)
    columns = [str(column).strip() for column in header.columns]
    if "address" not in columns or "label" not in columns:
        raise ValueError("Input CSV must contain address and label")
    feature_columns = [column for column in columns if column not in {"address", "label"}]
    if len(feature_columns) != 132:
        raise ValueError(f"Expected 132 unused tabular columns, found {len(feature_columns)}")
    frame = pd.read_csv(path, usecols=["address", "label"])
    addresses = frame["address"].astype(str).str.strip().str.lower()
    if addresses.duplicated().any():
        raise ValueError("Duplicate addresses would cause split leakage")
    normalized_labels = frame["label"].astype(str).str.strip().str.lower()
    mapped = normalized_labels.map(
        {
            "0": 0,
            "0.0": 0,
            "benign": 0,
            "normal": 0,
            "non-phishing": 0,
            "non_phishing": 0,
            "1": 1,
            "1.0": 1,
            "phishing": 1,
            "phisher": 1,
            "malicious": 1,
        }
    )
    if mapped.isna().any():
        unknown = sorted(normalized_labels[mapped.isna()].unique().tolist())
        raise ValueError(f"Unsupported labels: {unknown}")
    labels = mapped.astype(int)
    if set(labels.unique()) != {0, 1}:
        raise ValueError("Labels must be benign=0 and phishing=1")
    return addresses, labels, feature_columns


def resolve_observation_timestamp(args):
    if args.observation_timestamp is not None:
        return int(args.observation_timestamp), "command line"
    statistics_path = args.ml_attack_dir / "benign_behavior_statistics.json"
    if not statistics_path.exists():
        raise FileNotFoundError(
            "The shared observation timestamp is unavailable. Provide "
            "--observation_timestamp or the Section 5.3 benign statistics file."
        )
    metadata = json.loads(statistics_path.read_text(encoding="utf-8"))
    if "observation_timestamp" not in metadata:
        raise ValueError(f"{statistics_path} has no observation_timestamp")
    return int(metadata["observation_timestamp"]), str(statistics_path)


def wl_subtree_tokens(graph, height):
    """Preserve the released Graph2vec.py WL document construction."""
    # Released Graph2Vec defaults to undirected input.  Edge weights are loaded
    # but WL labels are the (unweighted) node degrees.
    graph = graph.to_undirected()
    features = dict(graph.degree())
    tokens = [str(value) for _, value in features.items()]
    for _ in range(height):
        new_features = {}
        for node in graph.nodes():
            neighbor_labels = [features[neighbor] for neighbor in graph.neighbors(node)]
            payload = "_".join(
                [str(features[node])] + sorted(str(value) for value in neighbor_labels)
            )
            new_features[node] = hashlib.md5(payload.encode("utf-8")).hexdigest()
        tokens.extend(new_features.values())
        features = new_features
    return tokens


def graph_tokens(
    address,
    normal_data,
    internal_data,
    token_histories,
    nx,
    module,
    wl_height,
    transaction_scope="normal_internal",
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
    return (
        wl_subtree_tokens(tn_graph, wl_height),
        wl_subtree_tokens(temporal_graph, wl_height),
        {
            "tn_nodes": tn_graph.number_of_nodes(),
            "tn_edges": tn_graph.number_of_edges(),
            "temporal_tsgn_nodes": temporal_graph.number_of_nodes(),
            "temporal_tsgn_edges": temporal_graph.number_of_edges(),
        },
    )


def build_training_documents(
    addresses,
    allowed_training_addresses,
    forbidden_test_addresses,
    normal_dir,
    internal_dir,
    token_directories,
    nx,
    module,
    TaggedDocument,
    wl_height,
    transaction_scope="normal_internal",
):
    addresses = list(addresses)
    address_set = set(addresses)
    if not address_set <= set(allowed_training_addresses):
        raise AssertionError("Graph2Vec training contains a non-training address")
    if address_set & set(forbidden_test_addresses):
        raise AssertionError("Graph2Vec training contains a test address")
    tn_documents = []
    temporal_documents = []
    empty_tn = empty_temporal = 0
    for position, address in enumerate(addresses, start=1):
        normal_data, internal_data = load_history(address, normal_dir, internal_dir)
        token_histories = (
            load_token_histories(address, token_directories)
            if token_directories
            else {}
        )
        tn_tokens, temporal_tokens, _ = graph_tokens(
            address,
            normal_data,
            internal_data,
            token_histories,
            nx,
            module,
            wl_height,
            transaction_scope,
        )
        tn_documents.append(TaggedDocument(words=tn_tokens, tags=[f"tn::{address}"]))
        temporal_documents.append(
            TaggedDocument(words=temporal_tokens, tags=[f"temporal::{address}"])
        )
        empty_tn += int(not tn_tokens)
        empty_temporal += int(not temporal_tokens)
        if position % 250 == 0:
            print(f"  built training Graph2Vec documents: {position}/{len(addresses)}")
    return tn_documents, temporal_documents, empty_tn, empty_temporal


def train_doc2vec(Doc2Vec, documents, args, model_seed):
    model = Doc2Vec(
        vector_size=args.vector_size,
        window=args.doc2vec_window,
        min_count=args.doc2vec_min_count,
        dm=0,
        dbow_words=0,
        hs=0,
        negative=5,
        sample=args.doc2vec_sample,
        workers=args.doc2vec_workers,
        epochs=args.doc2vec_epochs,
        alpha=args.doc2vec_alpha,
        min_alpha=args.doc2vec_min_alpha,
        seed=model_seed,
    )
    model.build_vocab(documents)
    if len(model.wv) == 0:
        raise ValueError("Doc2Vec vocabulary is empty; training cannot continue")
    model.train(
        documents,
        total_examples=model.corpus_count,
        epochs=args.doc2vec_epochs,
        start_alpha=args.doc2vec_alpha,
        end_alpha=args.doc2vec_min_alpha,
    )
    return model


def model_fingerprint(model):
    digest = hashlib.sha256()
    digest.update(json.dumps(model.wv.index_to_key, ensure_ascii=False).encode("utf-8"))
    for name in ("vectors",):
        digest.update(np.ascontiguousarray(getattr(model.wv, name)).tobytes())
    if hasattr(model, "syn1neg"):
        digest.update(np.ascontiguousarray(model.syn1neg).tobytes())
    digest.update(np.ascontiguousarray(model.dv.vectors).tobytes())
    digest.update(str(model.corpus_count).encode("utf-8"))
    return {
        "sha256": digest.hexdigest(),
        "vocabulary_size": len(model.wv),
        "document_count": len(model.dv),
        "corpus_count": int(model.corpus_count),
    }


def inference_settings(args):
    return {
        "epochs": args.inference_epochs,
        "alpha": args.inference_alpha,
        "min_alpha": args.inference_min_alpha,
    }


def infer_tokens(model, tokens, args, base_seed, scope):
    settings = inference_settings(args)
    token_digest = hashlib.sha256("\x1f".join(tokens).encode("utf-8")).hexdigest()
    seed_payload = f"{base_seed}|{scope}|{token_digest}".encode("utf-8")
    inference_seed = int.from_bytes(hashlib.sha256(seed_payload).digest()[:4], "big")
    model.random.seed(inference_seed)
    vector = model.infer_vector(
        tokens,
        alpha=settings["alpha"],
        min_alpha=settings["min_alpha"],
        epochs=settings["epochs"],
    )
    vector = np.asarray(vector, dtype=float)
    if vector.shape != (model.vector_size,) or not np.isfinite(vector).all():
        raise ValueError("Doc2Vec inference returned an invalid vector")
    return vector


def training_embeddings(addresses, tn_model, temporal_model):
    rows = []
    for address in addresses:
        tn_tag = f"tn::{address}"
        temporal_tag = f"temporal::{address}"
        if tn_tag not in tn_model.dv or temporal_tag not in temporal_model.dv:
            raise AssertionError("Missing training document vector")
        rows.append(
            np.concatenate(
                [np.asarray(tn_model.dv[tn_tag]), np.asarray(temporal_model.dv[temporal_tag])]
            )
        )
    result = np.asarray(rows, dtype=float)
    if not np.isfinite(result).all():
        raise ValueError("Training Graph2Vec embeddings contain NaN/Inf")
    return result


def infer_address(
    address,
    normal_data,
    internal_data,
    token_histories,
    tn_model,
    temporal_model,
    nx,
    module,
    args,
):
    tn_tokens, temporal_tokens, stats = graph_tokens(
        address,
        normal_data,
        internal_data,
        token_histories,
        nx,
        module,
        args.wl_height,
        args.transaction_scope,
    )
    tn_vector = infer_tokens(tn_model, tn_tokens, args, args.seed, "tn")
    temporal_vector = infer_tokens(
        temporal_model, temporal_tokens, args, args.seed, "temporal_tsgn"
    )
    vector = np.concatenate([tn_vector, temporal_vector])
    if vector.shape != (2 * args.vector_size,) or not np.isfinite(vector).all():
        raise ValueError("Invalid concatenated Graph2Vec embedding")
    return vector, stats


def infer_token_pair(tn_tokens, temporal_tokens, tn_model, temporal_model, args):
    """Infer one frozen TN/Temporal-TSGN representation from prebuilt WL tokens."""
    tn_vector = infer_tokens(tn_model, tn_tokens, args, args.seed, "tn")
    temporal_vector = infer_tokens(
        temporal_model,
        temporal_tokens,
        args,
        args.seed,
        "temporal_tsgn",
    )
    vector = np.concatenate([tn_vector, temporal_vector])
    if vector.shape != (2 * args.vector_size,) or not np.isfinite(vector).all():
        raise ValueError("Invalid concatenated Graph2Vec embedding")
    return vector


def combined_wl_statistics(
    clean_tn_tokens,
    clean_temporal_tokens,
    adversarial_tn_tokens,
    adversarial_temporal_tokens,
    tn_model,
    temporal_model,
):
    """Measure graph visibility and OOV loss without updating either vocabulary."""

    def known_count(tokens, model):
        return sum(token in model.wv for token in tokens)

    clean_count = len(clean_tn_tokens) + len(clean_temporal_tokens)
    adversarial_count = len(adversarial_tn_tokens) + len(adversarial_temporal_tokens)
    clean_known = known_count(clean_tn_tokens, tn_model) + known_count(
        clean_temporal_tokens, temporal_model
    )
    adversarial_known = known_count(adversarial_tn_tokens, tn_model) + known_count(
        adversarial_temporal_tokens, temporal_model
    )
    clean_documents = Counter(("tn", token) for token in clean_tn_tokens)
    clean_documents.update(("temporal", token) for token in clean_temporal_tokens)
    adversarial_documents = Counter(("tn", token) for token in adversarial_tn_tokens)
    adversarial_documents.update(
        ("temporal", token) for token in adversarial_temporal_tokens
    )
    token_change = sum((clean_documents - adversarial_documents).values()) + sum(
        (adversarial_documents - clean_documents).values()
    )
    known_clean_fraction = clean_known / clean_count if clean_count else 0.0
    known_adversarial_fraction = (
        adversarial_known / adversarial_count if adversarial_count else 0.0
    )
    return {
        "clean_wl_token_count": clean_count,
        "adv_wl_token_count": adversarial_count,
        "wl_token_change_count": int(token_change),
        "known_token_fraction_clean": known_clean_fraction,
        "known_token_fraction_adv": known_adversarial_fraction,
        "oov_token_fraction_adv": 1.0 - known_adversarial_fraction,
    }


def topology_aware_transactions(
    address,
    operator,
    budget,
    combined_allocation,
    metadata,
    observation_timestamp,
    sampler,
    historical_nodes,
    args,
):
    """Generate the main benign-sampled attack, then diversify counterparties.

    Counts, timestamps, directions, and values are inherited from the main
    benign-sampling generator. Only the auxiliary-address assignment changes.
    """
    generated, allocation_mode, allocation = generate_transactions(
        address=address,
        model_name=MODEL_ID,
        operator=operator,
        strategy="benign_sampling",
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
    transaction_count = len(generated)
    if transaction_count < 1 or transaction_count > budget:
        raise AssertionError("Topology-aware transaction count violates the budget")

    rng = stable_rng(
        args.seed,
        address,
        TOPOLOGY_AWARE_STRATEGY,
        operator,
        budget,
        combined_allocation,
        "auxiliary_count",
    )

    def sampled_unique(metric):
        pool = sampler.pools.get(metric, np.array([], dtype=float))
        pool = pool[np.isfinite(pool) & (pool > 0)]
        if not len(pool):
            return transaction_count
        return max(
            1,
            int(round(sampler.robust_sample(metric, rng, default=1, positive=True))),
        )

    if operator == "incoming":
        sampled_count = sampled_unique("unique_incoming_addresses")
    elif operator == "outgoing":
        sampled_count = sampled_unique("unique_outgoing_addresses")
    else:
        sampled_count = max(
            sampled_unique("unique_incoming_addresses"),
            sampled_unique("unique_outgoing_addresses"),
        )
    auxiliary_count = min(
        transaction_count,
        int(budget),
        args.max_aux_addresses,
        sampled_count,
    )
    # The supplementary experiment explicitly tests topology growth. A sampled
    # benign count of one would reproduce the main threat model and invalidate
    # that sensitivity test, so multi-transaction configurations require two.
    if transaction_count > 1 and budget > 1:
        auxiliary_count = min(transaction_count, budget, args.max_aux_addresses, max(2, auxiliary_count))
    if auxiliary_count < 1:
        raise AssertionError("Topology-aware attack generated no auxiliary address")

    configuration = (
        f"{MODEL_ID}|{TOPOLOGY_AWARE_STRATEGY}|{operator}|{budget}|"
        f"{args.time_mode}|{combined_allocation}"
    )
    auxiliary_addresses = []
    candidate_index = 0
    forbidden = {str(node).lower() for node in historical_nodes}
    forbidden.add(address.lower())
    while len(auxiliary_addresses) < auxiliary_count:
        candidate = synthetic_address(
            args.seed,
            address,
            configuration,
            candidate_index,
        ).lower()
        candidate_index += 1
        if candidate in forbidden or candidate in auxiliary_addresses:
            continue
        auxiliary_addresses.append(candidate)

    remapped = []
    target = address.lower()
    for index, transaction in enumerate(generated):
        transaction = dict(transaction)
        auxiliary = auxiliary_addresses[index % auxiliary_count]
        incoming = str(transaction["to"]).lower() == target
        if incoming:
            transaction["from"] = auxiliary
            transaction["to"] = target
        else:
            transaction["from"] = target
            transaction["to"] = auxiliary
        synthetic_id = "0x" + hashlib.sha256(
            f"tx|{args.seed}|{configuration}|{address}|{index}|{auxiliary}".encode(
                "utf-8"
            )
        ).hexdigest()
        transaction["hash"] = synthetic_id
        transaction["synthetic_tx_id"] = synthetic_id
        remapped.append(transaction)

    used_auxiliaries = {
        str(transaction["from"]).lower()
        if str(transaction["to"]).lower() == target
        else str(transaction["to"]).lower()
        for transaction in remapped
    }
    if used_auxiliaries & forbidden:
        raise AssertionError("Generated auxiliary address already exists in clean TN")
    if len(used_auxiliaries) > transaction_count:
        raise AssertionError("More auxiliary addresses than generated transactions")
    if transaction_count > 1 and budget > 1 and len(used_auxiliaries) <= 1:
        raise AssertionError(
            "Topology-aware multi-transaction attack reused only one auxiliary"
        )
    return remapped, allocation_mode, allocation, len(used_auxiliaries)


def build_classifier(train_embeddings, train_labels, args):
    if min(pd.Series(train_labels).value_counts()) < 10:
        raise ValueError("Each training class needs at least 10 samples for cv=10")
    train_embeddings = np.asarray(train_embeddings, dtype=float)
    # PCA is fitted inside each of the ten CV folds. Its component count must
    # therefore fit the smallest fold-training partition, not merely the full
    # training matrix (important for --max_train_samples smoke tests).
    minimum_cv_train_size = len(train_embeddings) - math.ceil(
        len(train_embeddings) / 10
    )
    pca_dimension = min(
        args.vector_size,
        train_embeddings.shape[1],
        minimum_cv_train_size,
    )
    if pca_dimension < args.vector_size and args.max_train_samples is None:
        raise ValueError(
            "Full experiment cannot reduce below the original TN embedding dimension"
        )
    # Grid-search the complete preprocessing/classification pipeline. Keeping
    # PCA and StandardScaler outside GridSearchCV would leak fold-validation
    # information. Cache fold-local preprocessing so the four RF candidates do
    # not refit the same PCA, and avoid concurrent PCA calls: the macOS BLAS
    # runtime used by this project produced non-finite transforms when several
    # large PCA fits ran concurrently. Parallelism is an engineering setting;
    # the folds, estimator defaults, and parameter grid remain unchanged.
    with tempfile.TemporaryDirectory(prefix="graph2vec_cv_cache_") as cache_dir:
        pipeline = Pipeline(
            [
                ("pca", PCA(n_components=pca_dimension, random_state=args.seed)),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    RandomForestClassifier(random_state=1, class_weight=None),
                ),
            ],
            memory=joblib.Memory(cache_dir, verbose=0),
        )
        search = GridSearchCV(
            pipeline,
            param_grid={"classifier__n_estimators": [20, 50, 100, 200]},
            cv=10,
            n_jobs=1,
            return_train_score=True,
            error_score="raise",
        )
        search.fit(train_embeddings, train_labels)
        # Prediction does not need the fit-transform cache, and persisting a
        # deleted temporary path would be misleading.
        search.estimator.memory = None
        search.best_estimator_.memory = None
    return search, pca_dimension


def predict_pipeline(pipeline, embeddings):
    embeddings = np.asarray(embeddings, dtype=float)
    predictions = np.asarray(pipeline.predict(embeddings), dtype=int)
    classes = list(pipeline.classes_)
    if 1 not in classes:
        raise ValueError("RandomForest has no phishing class")
    probabilities = pipeline.predict_proba(embeddings)[:, classes.index(1)]
    if not np.isfinite(probabilities).all():
        raise ValueError("Classifier returned invalid probabilities")
    return predictions, probabilities


def choose_debug_test_addresses(test_addresses, label_lookup, maximum, seed):
    test_addresses = sorted(test_addresses)
    if maximum is None:
        return test_addresses
    rng = stable_rng(seed, "graph2vec_debug_test")
    selected = []
    for label in (0, 1):
        candidates = [address for address in test_addresses if label_lookup[address] == label]
        count = min(maximum, len(candidates))
        positions = np.sort(rng.choice(len(candidates), count, replace=False))
        selected.extend(candidates[int(position)] for position in positions)
    return sorted(selected)


def clean_metrics(labels, predictions, probabilities, debug_subset):
    labels = np.asarray(labels, dtype=int)
    predictions = np.asarray(predictions, dtype=int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, labels=[0, 1], zero_division=0
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        labels, predictions, average="macro", zero_division=0
    )
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    roc_auc = roc_auc_score(labels, probabilities) if len(set(labels)) == 2 else np.nan
    return {
        "model": MODEL_ID,
        "detector": DETECTOR_LABEL,
        "evaluated_test_samples": len(labels),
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
        "roc_auc": roc_auc,
        "confusion_tn": int(matrix[0, 0]),
        "confusion_fp": int(matrix[0, 1]),
        "confusion_fn": int(matrix[1, 0]),
        "confusion_tp": int(matrix[1, 1]),
        "debug_subset": bool(debug_subset),
    }


def summarize_attacks(
    results,
    full_test_phishing_targets,
    evaluated_test_phishing_targets,
    eligible_targets,
    debug_subset,
):
    rows = []
    group_columns = ["model", "operator", "strategy", "budget", "combined_allocation"]
    for identity, frame in results.groupby(group_columns, dropna=False):
        successful = int(frame["success"].astype(bool).sum())
        rows.append(
            {
                **dict(zip(group_columns, identity)),
                "full_test_phishing_targets": full_test_phishing_targets,
                "test_phishing_targets": full_test_phishing_targets,
                "evaluated_test_phishing_targets": evaluated_test_phishing_targets,
                "eligible_targets": eligible_targets,
                "successful_attacks": successful,
                "conditional_ASR": successful / eligible_targets if eligible_targets else 0.0,
                "global_ASR": (
                    successful / full_test_phishing_targets
                    if full_test_phishing_targets
                    else 0.0
                ),
                "adversarial_phishing_recall": (
                    1.0 - successful / eligible_targets if eligible_targets else 0.0
                ),
                "avg_clean_phishing_prob": float(frame["clean_phishing_prob"].mean()),
                "avg_adv_phishing_prob": float(frame["adv_phishing_prob"].mean()),
                "avg_probability_drop": float(frame["probability_drop"].mean()),
                "debug_subset": bool(debug_subset),
            }
        )
    return pd.DataFrame(rows, columns=ATTACK_SUMMARY_COLUMNS)


def resolve_common_targets(args, eligible_addresses):
    """Intersect eligible targets when ML/main-Graph2Vec artifacts are available."""
    common = set(eligible_addresses)
    external_sets = []
    ml_results_path = args.ml_attack_dir / "attack_results.csv"
    if ml_results_path.exists():
        ml = pd.read_csv(ml_results_path, usecols=["model", "address"])
        ml["address"] = ml["address"].astype(str).str.strip().str.lower()
        for _, frame in ml.groupby("model"):
            external_sets.append(set(frame["address"]))
    preferred_name = (
        "temporal_tsgn_graph2vec_smoke"
        if args.max_targets is not None
        else "temporal_tsgn_graph2vec_attacks"
    )
    main_candidates = [
        args.output_dir.parent / preferred_name / "graph2vec_attack_results.csv",
        args.output_dir.parent
        / "temporal_tsgn_graph2vec_attacks"
        / "graph2vec_attack_results.csv",
    ]
    for path in main_candidates:
        if path.exists() and path.parent != args.output_dir:
            main = pd.read_csv(path, usecols=["address"])
            external_sets.append(
                set(main["address"].astype(str).str.strip().str.lower())
            )
            break
    if not external_sets:
        return None
    for addresses in external_sets:
        common &= addresses
    return common


def summarize_topology_attacks(
    results,
    full_test_phishing_targets,
    evaluated_test_phishing_targets,
    eligible_targets,
    debug_subset,
    common_targets,
):
    summary = summarize_attacks(
        results,
        full_test_phishing_targets,
        evaluated_test_phishing_targets,
        eligible_targets,
        debug_subset,
    )
    group_columns = ["model", "operator", "strategy", "budget", "combined_allocation"]
    enriched = []
    for _, row in summary.iterrows():
        mask = np.ones(len(results), dtype=bool)
        for column in group_columns:
            mask &= results[column].eq(row[column]).to_numpy()
        frame = results.loc[mask]
        common_frame = (
            frame[frame["address"].isin(common_targets)]
            if common_targets is not None
            else frame.iloc[0:0]
        )
        common_count = len(common_targets) if common_targets is not None else 0
        common_successes = int(common_frame["success"].astype(bool).sum())
        enriched.append(
            {
                **row.to_dict(),
                "common_target_count": common_count,
                "common_target_successes": common_successes,
                "common_target_ASR": (
                    common_successes / common_count if common_count else np.nan
                ),
                "avg_actual_added_tx_count": float(
                    frame["actual_added_tx_count"].mean()
                ),
                "avg_unique_generated_aux_addresses": float(
                    frame["unique_generated_aux_addresses"].mean()
                ),
                "avg_new_tn_nodes": float(frame["new_tn_nodes"].mean()),
                "avg_new_tn_edges": float(frame["new_tn_edges"].mean()),
                "avg_new_temporal_tsgn_nodes": float(
                    frame["new_temporal_tsgn_nodes"].mean()
                ),
                "avg_new_temporal_tsgn_edges": float(
                    frame["new_temporal_tsgn_edges"].mean()
                ),
                "avg_wl_token_change_count": float(
                    frame["wl_token_change_count"].mean()
                ),
                "avg_oov_token_fraction_adv": float(
                    frame["oov_token_fraction_adv"].mean()
                ),
            }
        )
    return pd.DataFrame(enriched, columns=TOPOLOGY_SUMMARY_COLUMNS)


def topology_visibility_summaries(attacks):
    grouping = ["model", "operator", "strategy", "budget", "combined_allocation"]
    visibility = (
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
            avg_clean_wl_token_count=("clean_wl_token_count", "mean"),
            avg_adv_wl_token_count=("adv_wl_token_count", "mean"),
            avg_wl_token_change_count=("wl_token_change_count", "mean"),
        )
        .reset_index()
    )
    oov = (
        attacks.groupby(grouping, dropna=False)
        .agg(
            targets=("address", "size"),
            avg_known_token_fraction_clean=("known_token_fraction_clean", "mean"),
            avg_known_token_fraction_adv=("known_token_fraction_adv", "mean"),
            avg_oov_token_fraction_adv=("oov_token_fraction_adv", "mean"),
            median_oov_token_fraction_adv=("oov_token_fraction_adv", "median"),
            min_oov_token_fraction_adv=("oov_token_fraction_adv", "min"),
            max_oov_token_fraction_adv=("oov_token_fraction_adv", "max"),
        )
        .reset_index()
    )
    return visibility, oov


def resolve_main_graph2vec_summary(args):
    preferred_name = (
        "temporal_tsgn_graph2vec_smoke"
        if args.max_targets is not None
        else "temporal_tsgn_graph2vec_attacks"
    )
    candidates = [
        args.output_dir.parent / preferred_name / "graph2vec_attack_summary.csv",
        args.output_dir.parent
        / "temporal_tsgn_graph2vec_attacks"
        / "graph2vec_attack_summary.csv",
    ]
    for path in candidates:
        if path.exists() and path.parent != args.output_dir:
            return pd.read_csv(path), path
    return None, None


def save_figure(fig, path_without_suffix):
    fig.tight_layout()
    fig.savefig(path_without_suffix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(path_without_suffix.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def write_topology_aware_outputs(args, summary, visibility, oov):
    """Write supplementary-only tables, figures, and scientific framing."""
    main, main_path = resolve_main_graph2vec_summary(args)
    operators = [
        operator
        for operator in ("incoming", "outgoing", "diversification", "value", "combined")
        if operator in set(summary["operator"])
    ]
    colors = {"main benign_sampling": "#4C78A8", "topology-aware": "#E45756"}

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.0), sharey=True)
    axes = np.asarray(axes).reshape(-1)
    for axis, operator in zip(axes, operators):
        if main is not None:
            main_frame = main[main["operator"] == operator]
            if not main_frame.empty:
                main_frame = main_frame.groupby("budget", as_index=False)[
                    "conditional_ASR"
                ].mean()
                axis.plot(
                    main_frame["budget"],
                    main_frame["conditional_ASR"],
                    marker="o",
                    color=colors["main benign_sampling"],
                    label="main benign_sampling",
                )
        topology_frame = summary[summary["operator"] == operator].sort_values("budget")
        axis.plot(
            topology_frame["budget"],
            topology_frame["conditional_ASR"],
            marker="s",
            color=colors["topology-aware"],
            label="topology-aware",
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
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    base = args.comparison_output_dir / "figure_graph2vec_main_vs_topology_aware_asr"
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))
    visibility_metrics = (
        ("avg_new_tn_nodes", "Average new TN nodes"),
        ("avg_wl_token_change_count", "Average WL token changes"),
    )
    for axis, (metric, ylabel) in zip(axes[:2], visibility_metrics):
        for operator, frame in visibility.groupby("operator"):
            frame = frame.sort_values("budget")
            axis.plot(frame["budget"], frame[metric], marker="o", label=operator)
        axis.set_xlabel("Maximum transaction budget")
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.25)
    for operator, frame in oov.groupby("operator"):
        frame = frame.sort_values("budget")
        axes[2].plot(
            frame["budget"],
            frame["avg_oov_token_fraction_adv"],
            marker="o",
            label=operator,
        )
    axes[2].set_xlabel("Maximum transaction budget")
    axes[2].set_ylabel("Average adversarial OOV fraction")
    axes[2].grid(True, alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=max(1, len(labels)), frameon=False)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    base = args.comparison_output_dir / "figure_graph2vec_topology_visibility"
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)

    latex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{Topology-aware supplementary attacks against Inductive Temporal-TSGN + Graph2Vec.}",
        r"\label{tab:graph2vec_topology_aware}",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Operator & Budget & Eligible & Global ASR & Cond. ASR & New TN nodes & WL changes & OOV frac. & Aux. addr. \\",
        r"\midrule",
    ]
    for _, row in summary.sort_values(["operator", "budget"]).iterrows():
        latex_lines.append(
            f"{latex_escape(row['operator'])} & {int(row['budget'])} & "
            f"{int(row['eligible_targets'])} & {row['global_ASR']:.3f} & "
            f"{row['conditional_ASR']:.3f} & {row['avg_new_tn_nodes']:.2f} & "
            f"{row['avg_wl_token_change_count']:.2f} & "
            f"{row['avg_oov_token_fraction_adv']:.3f} & "
            f"{row['avg_unique_generated_aux_addresses']:.2f} \\\\"
        )
    latex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    (args.output_dir / "latex_graph2vec_topology_aware_table.tex").write_text(
        "\n".join(latex_lines), encoding="utf-8"
    )

    notes = [
        "# Topology-aware supplementary attack",
        "",
        "The topology-aware attack is a supplementary sensitivity experiment. It is not the main threat model. The main attack reuses limited auxiliary accounts to reflect realistic attacker resource constraints, while the topology-aware variant deliberately increases the number of auxiliary counterparties to test whether graph representation models become vulnerable when topology changes are introduced.",
        "",
        "- Transaction budget remains the maximum number of generated transactions.",
        "- Counts, directions, timestamps, values, and intervals use the main benign-sampling generator and training-benign distributions only.",
        "- Only auxiliary-address allocation is deliberately diversified.",
        "- Every auxiliary address is deterministic under the seed and absent from the clean target graph.",
        "- All transactions remain append-only after the observation timestamp.",
        "- TN and Temporal-TSGN graphs and WL documents are rebuilt before frozen Doc2Vec inference.",
        "- No adversarial graph updates Doc2Vec vocabulary or weights; no 132-feature vector is used.",
        f"- Main comparison source: {main_path if main_path is not None else 'not available'}.",
        "",
    ]
    (args.output_dir / "topology_aware_reproduction_notes.md").write_text(
        "\n".join(notes), encoding="utf-8"
    )


def write_latex(clean, summary, output_dir):
    clean_row = clean.iloc[0]
    clean_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Clean performance of Inductive Temporal-TSGN + Graph2Vec.}",
        r"\label{tab:graph2vec_clean}",
        r"\begin{tabular}{rrrrrr}",
        r"\toprule",
        r"Accuracy & Macro-F1 & Phish. precision & Phish. recall & Phish. F1 & ROC-AUC \\",
        r"\midrule",
        f"{clean_row['accuracy']:.3f} & {clean_row['macro_f1']:.3f} & "
        f"{clean_row['phishing_precision']:.3f} & {clean_row['phishing_recall']:.3f} & "
        f"{clean_row['phishing_f1']:.3f} & {clean_row['roc_auc']:.3f} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    (output_dir / "latex_graph2vec_clean_table.tex").write_text(
        "\n".join(clean_lines), encoding="utf-8"
    )
    attack_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{Append-only behavior attacks against Inductive Temporal-TSGN + Graph2Vec.}",
        r"\label{tab:graph2vec_attacks}",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Operator & Budget & Test phish & Eligible & Success & Global ASR & Cond. ASR & Adv. recall & Prob. drop \\",
        r"\midrule",
    ]
    for _, row in summary.iterrows():
        attack_lines.append(
            f"{latex_escape(row['operator'])} & {int(row['budget'])} & "
            f"{int(row['test_phishing_targets'])} & {int(row['eligible_targets'])} & "
            f"{int(row['successful_attacks'])} & {row['global_ASR']:.3f} & "
            f"{row['conditional_ASR']:.3f} & {row['adversarial_phishing_recall']:.3f} & "
            f"{row['avg_probability_drop']:.3f} \\\\"
        )
    attack_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    (output_dir / "latex_graph2vec_attack_summary_table.tex").write_text(
        "\n".join(attack_lines), encoding="utf-8"
    )


def comparison_frame(ml_attack_dir, graph2vec_summary):
    ml_path = ml_attack_dir / "attack_summary.csv"
    if not ml_path.exists():
        raise FileNotFoundError(ml_path)
    ml = pd.read_csv(ml_path)
    ml = ml[ml["strategy"] == "benign_sampling"].copy()
    ml["detector"] = ml["model"].map(
        {"xgboost": "XGBoost", "lightgbm": "LightGBM"}
    )
    if ml["detector"].isna().any():
        raise ValueError("Unexpected ML detector in attack summary")
    ml["adversarial_phishing_recall"] = ml.get(
        "adv_phishing_recall", 1.0 - ml["conditional_ASR"]
    )
    ml["avg_probability_drop"] = ml.get("avg_prob_drop", np.nan)
    keep = [
        "detector",
        "operator",
        "strategy",
        "budget",
        "combined_allocation",
        "test_phishing_targets",
        "eligible_targets",
        "successful_attacks",
        "global_ASR",
        "conditional_ASR",
        "adversarial_phishing_recall",
        "avg_probability_drop",
    ]
    ml = ml[keep]
    graph2vec = graph2vec_summary.copy()
    graph2vec["detector"] = DETECTOR_LABEL
    graph2vec = graph2vec[keep]
    return pd.concat([ml, graph2vec], ignore_index=True).sort_values(
        ["operator", "detector", "budget"]
    )


def write_comparison(comparison, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output_dir / "ml_vs_graph2vec_attack_summary.csv", index=False)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{Behavior-attack robustness of ML and inductive graph-representation detectors.}",
        r"\label{tab:ml_vs_graph2vec_attacks}",
        r"\begin{tabular}{lllrrrrr}",
        r"\toprule",
        r"Detector & Operator & Budget & Eligible & Global ASR & Cond. ASR & Adv. recall & Prob. drop \\",
        r"\midrule",
    ]
    for _, row in comparison.iterrows():
        lines.append(
            f"{latex_escape(row['detector'])} & {latex_escape(row['operator'])} & "
            f"{int(row['budget'])} & {int(row['eligible_targets'])} & "
            f"{row['global_ASR']:.3f} & {row['conditional_ASR']:.3f} & "
            f"{row['adversarial_phishing_recall']:.3f} & "
            f"{row['avg_probability_drop']:.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    (output_dir / "latex_ml_vs_graph2vec_table.tex").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    for metric, prefix, ylabel in (
        ("global_ASR", "global", "Global ASR"),
        ("conditional_ASR", "conditional", "Conditional ASR"),
    ):
        operators = [
            value
            for value in ("incoming", "outgoing", "diversification", "value", "combined")
            if value in set(comparison["operator"])
        ]
        fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.0), sharey=True)
        axes = np.asarray(axes).reshape(-1)
        colors = {
            "XGBoost": "#4C78A8",
            "LightGBM": "#F58518",
            DETECTOR_LABEL: "#54A24B",
        }
        for axis, operator in zip(axes, operators):
            selected = comparison[comparison["operator"] == operator]
            for detector, frame in selected.groupby("detector"):
                frame = frame.groupby("budget", as_index=False)[metric].mean()
                axis.plot(
                    frame["budget"],
                    frame[metric],
                    marker="o",
                    linewidth=1.8,
                    color=colors.get(detector, "#777777"),
                    label=detector,
                )
            axis.set_title(operator.title())
            axis.set_xlabel("Transaction budget")
            axis.grid(True, alpha=0.25)
        for axis in axes[:3]:
            axis.set_ylabel(ylabel)
        for axis in axes[len(operators):]:
            axis.axis("off")
        legend = {}
        for axis in axes[: len(operators)]:
            handles, labels = axis.get_legend_handles_labels()
            legend.update(dict(zip(labels, handles)))
        order = [name for name in ("XGBoost", "LightGBM", DETECTOR_LABEL) if name in legend]
        fig.legend(
            [legend[name] for name in order],
            order,
            loc="lower center",
            ncol=3,
            frameon=False,
        )
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        base = output_dir / f"figure_ml_vs_graph2vec_{prefix}_asr_vs_budget"
        fig.savefig(base.with_suffix(".png"), dpi=300)
        fig.savefig(base.with_suffix(".pdf"))
        plt.close(fig)


def write_reproduction_notes(output_dir, metadata, clean):
    row = clean.iloc[0]
    lines = [
        "# Inductive Temporal-TSGN + Graph2Vec Reproduction Notes",
        "",
        "This experiment instantiates the Temporal-TSGN framework with the Graph2Vec whole-graph representation branch. It is a true graph representation learning baseline.",
        "",
        "The original TSGN Graph2Vec experiment is transductive. This implementation is an inductive adaptation: only clean training graphs fit the two Doc2Vec models; both models are frozen; and clean/adversarial test graphs use the same deterministic inference operation. This prevents train-test leakage and permits repeated inference for the same attacked account.",
        "",
        "Use the name **Inductive Temporal-TSGN + Graph2Vec baseline**.",
        "",
        "Do not describe this as an exact reproduction of original TSGN or as the headline DiffPool TSGN result.",
        "",
        "## Representation and detector",
        "",
        f"- Transaction scope: `{metadata['transaction_scope']}`. The paper run uses external/normal, internal ETH, ERC20, ERC721, and ERC1155 transfers.",
        "- ERC20 values are divided by tokenDecimal; ERC721 uses one unit per event; ERC1155 uses tokenValue. The paper defines a homogeneous amount-weighted graph but does not publish this raw-token conversion code.",
        "- The all-zero sink address is excluded from detector fitting because it is neither an EOA nor a contract account; the saved train/test partition is otherwise unchanged.",
        f"- Paper-selected WL height: {metadata['wl_height']} (released Graph2vec.py default: {RELEASED_WL_DEFAULT}).",
        f"- Separate TN and Temporal-TSGN Doc2Vec models: yes.",
        f"- Vector size per model: {metadata['graph2vec_vector_size']}.",
        f"- Fusion: concatenate TN and Temporal-TSGN, then PCA to {metadata['pca_dimension']} dimensions.",
        "- Classifier: PCA, StandardScaler, and the released RandomForest configuration are wrapped by GridSearchCV, so preprocessing is fitted independently inside every training CV fold.",
        "- The 132 behavioral feature values are never loaded or supplied to this detector.",
        "",
        "## Leakage controls",
        "",
        f"- Training-only fitting: {metadata['training_uses_only_training_graphs']}.",
        f"- Inductive clean-test inference: {metadata['clean_test_inferred_inductively']}.",
        f"- Inductive adversarial inference: {metadata['adversarial_test_inferred_inductively']}.",
        "- Frozen-model fingerprints are checked after clean and adversarial inference.",
        "- PYTHONHASHSEED is fixed before process startup because Gensim infer_vector initialization uses Python's built-in hash.",
        "- Benign attack distributions use benign accounts from the training split only.",
        "",
        "## Clean smoke/full performance",
        "",
        f"- Accuracy: {row['accuracy']:.4f}.",
        f"- Macro-F1: {row['macro_f1']:.4f}.",
        f"- Phishing F1: {row['phishing_f1']:.4f}.",
        f"- Debug subset: {bool(row['debug_subset'])}.",
        "",
        "## Interpretation",
        "",
        "Global ASR is the primary cross-model metric. Conditional ASR uses model-specific clean-correct targets and must be qualified. Probability drops are meaningful within a detector but should not be compared directly across differently calibrated models.",
        "",
        "## Remaining limitations",
        "",
        "- Token inclusion matches the paper's stated scope, but exact token amount normalization cannot be verified from the released preprocessing code because that code is absent.",
        "- Accounts without normal, internal, or token records remain empty graphs; the paper's curated graph datasets do not establish comparability for those samples.",
        "- Inductive Doc2Vec inference differs from the paper's transductive document-vector lookup.",
        "- Empty transaction graphs yield empty WL documents and inference is driven by the frozen Doc2Vec prior.",
        "- The paper specifies WL height 3 while the released script defaults to 2; this implementation follows the paper.",
        "- Debug runs with --max_train_samples reduce PCA below the 1024-dimensional paper target when mathematically necessary and are not paper results.",
        "- Graph2Vec is stochastic internally; workers=1 and deterministic per-document inference seeds are used for reproducibility.",
        "",
    ]
    (output_dir / "graph2vec_reproduction_notes.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main():
    args = parse_args()
    ensure_deterministic_python_hash_seed(args.seed)
    topology_aware = args.strategy == TOPOLOGY_AWARE_STRATEGY
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.comparison_output_dir.mkdir(parents=True, exist_ok=True)
    main_outputs = (
        args.output_dir / "graph2vec_attack_results.csv",
        args.output_dir / "graph2vec_attack_summary.csv",
    )
    topology_outputs = (
        args.output_dir / "topology_aware_attack_results.csv",
        args.output_dir / "topology_aware_attack_summary.csv",
    )
    if topology_aware and any(path.exists() for path in main_outputs):
        raise AssertionError(
            "Topology-aware Graph2Vec outputs must use a directory separate from "
            "the main benign_sampling results."
        )
    if not topology_aware and any(path.exists() for path in topology_outputs):
        raise AssertionError(
            "Main Graph2Vec outputs must not share a directory with topology-aware results."
        )
    Doc2Vec, TaggedDocument, gensim_version = load_gensim()
    code_dir, nx, module, _ = load_tsgn_modules(args.tsgn_dir)
    print(f"Released Temporal-TSGN code: {code_dir}")
    print(f"Detector: {DETECTOR_LABEL}")
    print(f"Transaction scope: {args.transaction_scope}")
    if topology_aware:
        print("Attack framing: topology-aware supplementary attack (not main threat model)")

    addresses, labels, unused_columns = load_address_labels(args.input_csv)
    label_lookup = dict(zip(addresses, labels.astype(int)))
    train_addresses, test_addresses, split_source = resolve_split_addresses(
        addresses, labels, args.split_dir, args.split_dir, args.seed
    )
    # Explicitly tie the split to the ML prediction artifact.
    ml_predictions_path = args.split_dir / "test_predictions.csv"
    if not ml_predictions_path.exists():
        raise FileNotFoundError("ML test_predictions.csv is required to prove split equality")
    ml_test_addresses = set(
        pd.read_csv(ml_predictions_path, usecols=["address"])["address"]
        .astype(str)
        .str.strip()
        .str.lower()
    )
    if set(test_addresses) != ml_test_addresses:
        raise AssertionError("Graph2Vec and ML test splits differ")
    if set(train_addresses) & set(test_addresses):
        raise AssertionError("Train/test address overlap")
    observation_timestamp, observation_source = resolve_observation_timestamp(args)
    normal_dir, internal_dir = resolve_raw_directories(args.raw_tx_path)
    token_directories = {}
    token_coverage = {"complete": True, "token_types": {}}
    if args.transaction_scope == "normal_internal_token":
        token_directories = resolve_token_directories(args.raw_tx_path)
        token_coverage = token_history_coverage(
            graph_account_addresses(addresses), token_directories
        )
        print(f"Token history coverage complete={token_coverage['complete']}")
        if not token_coverage["complete"] and not args.allow_incomplete_token_data:
            raise RuntimeError(
                "Token downloads are incomplete. Resume the downloader before a "
                "paper run, or use --allow_incomplete_token_data only with a "
                "capped debug smoke test."
            )

    graph_train_addresses = graph_account_addresses(train_addresses)
    excluded_non_accounts = sorted(set(train_addresses) - set(graph_train_addresses))
    selected_train = stratified_cap(
        sorted(graph_train_addresses),
        label_lookup,
        args.max_train_samples,
        args.seed,
    )
    if set(selected_train) & set(test_addresses):
        raise AssertionError("Debug/full Graph2Vec training leaked a test address")
    debug_subset = args.max_targets is not None or args.max_train_samples is not None
    print(
        f"Dataset addresses={len(addresses)}; saved train={len(train_addresses)}; "
        f"saved test={len(test_addresses)}; Graph2Vec train={len(selected_train)}; "
        f"excluded non-account sinks={len(excluded_non_accounts)}"
    )
    print(f"Unused tabular feature columns={len(unused_columns)}")
    if topology_aware:
        # Fail before expensive Doc2Vec fitting when a discovered main result
        # is too old to support deterministic cross-run comparison.
        _, preflight_main_summary_path = resolve_main_graph2vec_summary(args)
        if preflight_main_summary_path is not None:
            preflight_main_dir = preflight_main_summary_path.parent
            required_main_artifacts = (
                preflight_main_dir / "graph2vec_model_metadata.json",
                preflight_main_dir / "graph2vec_clean_predictions.csv",
            )
            missing_main_artifacts = [
                path for path in required_main_artifacts if not path.exists()
            ]
            if missing_main_artifacts:
                raise RuntimeError(
                    "The discovered main Graph2Vec result predates deterministic "
                    "clean-prediction auditing. Rerun main benign_sampling first. "
                    f"Missing: {missing_main_artifacts}"
                )
            preflight_metadata = json.loads(
                required_main_artifacts[0].read_text(encoding="utf-8")
            )
            if preflight_metadata.get("transaction_scope") != args.transaction_scope:
                raise AssertionError(
                    "Main and topology-aware Graph2Vec transaction scopes differ"
                )

    benign_train = sorted(
        address for address in graph_train_addresses if label_lookup[address] == 0
    )
    sampler, benign_metadata = estimate_benign_behavior(
        benign_train, normal_dir, observation_timestamp
    )
    if benign_metadata.get("source_split") != "train":
        raise AssertionError("Benign sampler is not training-only")

    tn_documents, temporal_documents, empty_tn, empty_temporal = (
        build_training_documents(
            selected_train,
            graph_train_addresses,
            test_addresses,
            normal_dir,
            internal_dir,
            token_directories,
            nx,
            module,
            TaggedDocument,
            args.wl_height,
            args.transaction_scope,
        )
    )
    print("Training TN Graph2Vec on training graphs only...")
    tn_model = train_doc2vec(Doc2Vec, tn_documents, args, args.seed + 101)
    print("Training Temporal-TSGN Graph2Vec on training graphs only...")
    temporal_model = train_doc2vec(
        Doc2Vec, temporal_documents, args, args.seed + 202
    )
    tn_model_path = args.output_dir / "graph2vec_tn.model"
    temporal_model_path = args.output_dir / "graph2vec_temporal_tsgn.model"
    tn_model.save(str(tn_model_path))
    temporal_model.save(str(temporal_model_path))
    frozen_before = {
        "tn": model_fingerprint(tn_model),
        "temporal_tsgn": model_fingerprint(temporal_model),
    }
    clean_inference_configuration = inference_settings(args)

    train_embeddings = training_embeddings(selected_train, tn_model, temporal_model)
    train_labels = np.asarray([label_lookup[address] for address in selected_train])
    pipeline, pca_dimension = build_classifier(train_embeddings, train_labels, args)
    best_pipeline = pipeline.best_estimator_
    joblib.dump(pipeline, args.output_dir / "graph2vec_classifier_pipeline.pkl")
    joblib.dump(best_pipeline.named_steps["pca"], args.output_dir / "graph2vec_pca.pkl")
    joblib.dump(
        best_pipeline.named_steps["scaler"], args.output_dir / "graph2vec_scaler.pkl"
    )
    joblib.dump(
        best_pipeline.named_steps["classifier"],
        args.output_dir / "graph2vec_random_forest.pkl",
    )

    evaluated_test = choose_debug_test_addresses(
        test_addresses, label_lookup, args.max_targets, args.seed
    )
    clean_vectors = []
    clean_topology_lookup = {}
    for position, address in enumerate(evaluated_test, start=1):
        normal_data, internal_data = load_history(address, normal_dir, internal_dir)
        token_histories = (
            load_token_histories(address, token_directories)
            if token_directories
            else {}
        )
        if topology_aware:
            clean_tn_tokens, clean_temporal_tokens, clean_stats = graph_tokens(
                address,
                normal_data,
                internal_data,
                token_histories,
                nx,
                module,
                args.wl_height,
                args.transaction_scope,
            )
            vector = infer_token_pair(
                clean_tn_tokens,
                clean_temporal_tokens,
                tn_model,
                temporal_model,
                args,
            )
            clean_topology_lookup[address] = {
                "tn_tokens": clean_tn_tokens,
                "temporal_tokens": clean_temporal_tokens,
                "stats": clean_stats,
            }
        else:
            vector, _ = infer_address(
                address,
                normal_data,
                internal_data,
                token_histories,
                tn_model,
                temporal_model,
                nx,
                module,
                args,
            )
        clean_vectors.append(vector)
        if position % 250 == 0:
            print(f"  inferred clean test Graph2Vec vectors: {position}/{len(evaluated_test)}")
    clean_predictions, clean_probabilities = predict_pipeline(pipeline, clean_vectors)
    clean_labels = np.asarray([label_lookup[address] for address in evaluated_test])
    pd.DataFrame(
        {
            "address": evaluated_test,
            "true_label": clean_labels,
            "prediction": clean_predictions,
            "phishing_probability": clean_probabilities,
        }
    ).to_csv(
        args.output_dir
        / (
            "topology_aware_clean_predictions.csv"
            if topology_aware
            else "graph2vec_clean_predictions.csv"
        ),
        index=False,
    )
    clean_row = clean_metrics(
        clean_labels, clean_predictions, clean_probabilities, debug_subset
    )
    clean_frame = pd.DataFrame([clean_row])
    clean_frame.to_csv(args.output_dir / "graph2vec_clean_performance.csv", index=False)
    clean_pred_lookup = dict(zip(evaluated_test, clean_predictions))
    clean_prob_lookup = dict(zip(evaluated_test, clean_probabilities))
    after_clean = {
        "tn": model_fingerprint(tn_model),
        "temporal_tsgn": model_fingerprint(temporal_model),
    }
    if after_clean != frozen_before:
        raise AssertionError("Clean test inference updated a Doc2Vec model")
    topology_main_clean_probability_max_difference = None
    topology_main_result_directory = None
    if topology_aware:
        _, main_summary_path = resolve_main_graph2vec_summary(args)
        if main_summary_path is not None:
            topology_main_result_directory = main_summary_path.parent
            main_metadata_path = (
                topology_main_result_directory / "graph2vec_model_metadata.json"
            )
            main_clean_path = (
                topology_main_result_directory / "graph2vec_clean_predictions.csv"
            )
            if not main_metadata_path.exists() or not main_clean_path.exists():
                raise RuntimeError(
                    "The discovered main Graph2Vec result predates deterministic "
                    "clean-prediction auditing. Rerun the main benign_sampling "
                    f"experiment before topology-aware comparison: {topology_main_result_directory}"
                )
            main_metadata = json.loads(main_metadata_path.read_text(encoding="utf-8"))
            compatibility_pairs = (
                ("training_address_hash", address_hash(selected_train)),
                ("saved_train_address_hash", address_hash(train_addresses)),
                ("saved_test_address_hash", address_hash(test_addresses)),
            )
            for key, current_value in compatibility_pairs:
                if main_metadata.get(key) != current_value:
                    raise AssertionError(
                        f"Topology-aware Graph2Vec differs from the main run: {key}"
                    )
            if main_metadata.get("frozen_fingerprint_before_inference") != frozen_before:
                raise AssertionError(
                    "Topology-aware Graph2Vec detector fingerprint differs from the main run"
                )
            if main_metadata.get("rf_best_params") != {
                "n_estimators": int(
                    pipeline.best_params_["classifier__n_estimators"]
                )
            }:
                raise AssertionError(
                    "Topology-aware Graph2Vec RandomForest differs from the main run"
                )
            main_clean = pd.read_csv(main_clean_path)
            required_clean_columns = {
                "address",
                "prediction",
                "phishing_probability",
            }
            if not required_clean_columns.issubset(main_clean.columns):
                raise ValueError("Main Graph2Vec clean prediction schema is incomplete")
            current_clean = pd.DataFrame(
                {
                    "address": evaluated_test,
                    "prediction": clean_predictions,
                    "phishing_probability": clean_probabilities,
                }
            )
            for frame in (main_clean, current_clean):
                frame["address"] = (
                    frame["address"].astype(str).str.strip().str.lower()
                )
            comparison = current_clean.merge(
                main_clean[list(required_clean_columns)],
                on="address",
                how="left",
                suffixes=("_current", "_main"),
                validate="one_to_one",
            )
            if comparison["prediction_main"].isna().any():
                raise AssertionError(
                    "Topology-aware clean targets are absent from main Graph2Vec predictions"
                )
            if not np.array_equal(
                comparison["prediction_current"].to_numpy(dtype=int),
                comparison["prediction_main"].to_numpy(dtype=int),
            ):
                raise AssertionError(
                    "Topology-aware Graph2Vec changed main-run clean predictions"
                )
            topology_main_clean_probability_max_difference = float(
                np.max(
                    np.abs(
                        comparison["phishing_probability_current"].to_numpy(
                            dtype=float
                        )
                        - comparison["phishing_probability_main"].to_numpy(
                            dtype=float
                        )
                    )
                )
            ) if len(comparison) else 0.0
            if topology_main_clean_probability_max_difference > 1e-12:
                raise AssertionError(
                    "Topology-aware Graph2Vec clean probabilities differ from the "
                    "main run: max_abs_difference="
                    f"{topology_main_clean_probability_max_difference:.3g}"
                )

    full_test_phishing = sorted(
        address for address in test_addresses if label_lookup[address] == 1
    )
    evaluated_phishing = [
        address for address in evaluated_test if label_lookup[address] == 1
    ]
    eligible = [
        address for address in evaluated_phishing if clean_pred_lookup[address] == 1
    ]
    print(
        f"Full test phishing={len(full_test_phishing)}; "
        f"evaluated phishing={len(evaluated_phishing)}; eligible={len(eligible)}"
    )

    generated_path = args.output_dir / (
        "topology_aware_generated_transactions.csv"
        if topology_aware
        else "graph2vec_generated_transactions.csv"
    )
    generated_file = generated_path.open("w", encoding="utf-8", newline="")
    generated_columns = (
        TOPOLOGY_GENERATED_COLUMNS if topology_aware else GENERATED_COLUMNS
    )
    generated_writer = csv.DictWriter(generated_file, fieldnames=generated_columns)
    generated_writer.writeheader()
    attack_rows = []
    try:
        for target_index, address in enumerate(eligible, start=1):
            normal_data, internal_data = load_history(address, normal_dir, internal_dir)
            token_histories = (
                load_token_histories(address, token_directories)
                if token_directories
                else {}
            )
            historical_count = len(normal_data.get("result", []))
            metadata = history_metadata(address, normal_data, internal_data)
            clean_tn_graph = build_tn_graph(
                normalize_scoped_tn_rows(
                    address,
                    normal_data,
                    internal_data,
                    args.transaction_scope,
                    token_histories,
                ),
                nx,
            )
            historical_nodes = {str(node).lower() for node in clean_tn_graph.nodes()}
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
                    timestamps = [int(tx["generated_timestamp"]) for tx in generated]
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
                    historical_after = adversarial_normal.get("result", [])[:historical_count]
                    if historical_after != normal_data.get("result", []):
                        raise AssertionError("Historical transaction order/content changed")
                    if len(adversarial_normal.get("result", [])) != historical_count + len(generated):
                        raise AssertionError("Generated transactions were not appended")
                    for transaction in generated:
                        # Wei is integer-valued and commonly exceeds float's
                        # exact 53-bit range. Preserve the exact logged amount.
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
                    topology_metrics = {}
                    if topology_aware:
                        adv_tn_tokens, adv_temporal_tokens, adv_stats = graph_tokens(
                            address,
                            adversarial_normal,
                            internal_data,
                            token_histories,
                            nx,
                            module,
                            args.wl_height,
                            args.transaction_scope,
                        )
                        adversarial_vector = infer_token_pair(
                            adv_tn_tokens,
                            adv_temporal_tokens,
                            tn_model,
                            temporal_model,
                            args,
                        )
                        clean_visibility = clean_topology_lookup[address]
                        topology_metrics = combined_wl_statistics(
                            clean_visibility["tn_tokens"],
                            clean_visibility["temporal_tokens"],
                            adv_tn_tokens,
                            adv_temporal_tokens,
                            tn_model,
                            temporal_model,
                        )
                        clean_stats = clean_visibility["stats"]
                        topology_metrics.update(
                            {
                                "topology_aware_auxiliary": True,
                                "unique_generated_aux_addresses": unique_generated_aux,
                                "new_tn_nodes": adv_stats["tn_nodes"]
                                - clean_stats["tn_nodes"],
                                "new_tn_edges": adv_stats["tn_edges"]
                                - clean_stats["tn_edges"],
                                "new_temporal_tsgn_nodes": adv_stats[
                                    "temporal_tsgn_nodes"
                                ]
                                - clean_stats["temporal_tsgn_nodes"],
                                "new_temporal_tsgn_edges": adv_stats[
                                    "temporal_tsgn_edges"
                                ]
                                - clean_stats["temporal_tsgn_edges"],
                            }
                        )
                        expected_new_tn_nodes = unique_generated_aux + int(
                            address.lower() not in historical_nodes
                        )
                        if topology_metrics["new_tn_nodes"] != expected_new_tn_nodes:
                            raise AssertionError(
                                "Topology-aware auxiliary/target nodes do not match TN growth"
                            )
                    else:
                        adversarial_vector, _ = infer_address(
                            address,
                            adversarial_normal,
                            internal_data,
                            token_histories,
                            tn_model,
                            temporal_model,
                            nx,
                            module,
                            args,
                        )
                    adv_prediction, adv_probability = predict_pipeline(
                        pipeline, [adversarial_vector]
                    )
                    costs = generated_costs(generated)
                    attack_row = {
                            "model": MODEL_ID,
                            "operator": operator,
                            "strategy": args.strategy,
                            "budget": budget,
                            "combined_allocation": combined_allocation,
                            "address": address,
                            "true_label": 1,
                            "clean_pred": int(clean_pred_lookup[address]),
                            "adv_pred": int(adv_prediction[0]),
                            "clean_phishing_prob": float(clean_prob_lookup[address]),
                            "adv_phishing_prob": float(adv_probability[0]),
                            "probability_drop": float(
                                clean_prob_lookup[address] - adv_probability[0]
                            ),
                            "success": bool(adv_prediction[0] == 0),
                            "actual_added_tx_count": len(generated),
                            "auxiliary_address_count": costs["auxiliary_address_count"],
                            "total_incoming_value_eth": costs["total_incoming_value"] / 1e18,
                            "total_outgoing_value_eth": costs["total_outgoing_value"] / 1e18,
                            "total_transferred_value_eth": costs["total_transferred_value"] / 1e18,
                            "attack_start_timestamp": generated[0]["attack_start_timestamp"],
                            "first_generated_timestamp": min(timestamps),
                            "last_generated_timestamp": max(timestamps),
                            "attack_time_span_seconds": max(timestamps) - min(timestamps),
                            "evaluation_success": True,
                        }
                    attack_row.update(topology_metrics)
                    attack_rows.append(attack_row)
            print(f"  attacked eligible targets: {target_index}/{len(eligible)}")
    finally:
        generated_file.close()

    result_columns = (
        TOPOLOGY_ATTACK_RESULT_COLUMNS if topology_aware else ATTACK_RESULT_COLUMNS
    )
    attacks = pd.DataFrame(attack_rows, columns=result_columns)
    if topology_aware:
        attacks.to_csv(
            args.output_dir / "topology_aware_attack_results.csv", index=False
        )
        common_targets = resolve_common_targets(args, eligible)
        summary = summarize_topology_attacks(
            attacks,
            len(full_test_phishing),
            len(evaluated_phishing),
            len(eligible),
            debug_subset,
            common_targets,
        )
        summary.to_csv(
            args.output_dir / "topology_aware_attack_summary.csv", index=False
        )
        visibility, oov = topology_visibility_summaries(attacks)
        visibility.to_csv(
            args.output_dir / "topology_aware_graph_visibility_summary.csv",
            index=False,
        )
        oov.to_csv(
            args.output_dir / "topology_aware_oov_summary.csv", index=False
        )
    else:
        attacks.to_csv(args.output_dir / "graph2vec_attack_results.csv", index=False)
        summary = summarize_attacks(
            attacks,
            len(full_test_phishing),
            len(evaluated_phishing),
            len(eligible),
            debug_subset,
        )
        summary.to_csv(args.output_dir / "graph2vec_attack_summary.csv", index=False)

    after_adversarial = {
        "tn": model_fingerprint(tn_model),
        "temporal_tsgn": model_fingerprint(temporal_model),
    }
    if after_adversarial != frozen_before:
        raise AssertionError("Adversarial inference updated a Doc2Vec model")
    adversarial_inference_configuration = inference_settings(args)
    if clean_inference_configuration != adversarial_inference_configuration:
        raise AssertionError("Clean/adversarial inference settings differ")

    metadata = {
        "model_id": MODEL_ID,
        "detector_label": DETECTOR_LABEL,
        "scientific_framing": "inductive adaptation; not exact original TSGN and not DiffPool",
        "transaction_scope": args.transaction_scope,
        "transaction_scope_source": (
            "paper homogeneous ETH/token transaction-network description; "
            "explicit Etherscan token normalization policy documented in notes"
        ),
        "includes_internal_eth_transactions": args.transaction_scope
        in ("normal_internal", "normal_internal_token"),
        "includes_token_transfer_records": args.transaction_scope
        == "normal_internal_token",
        "token_history_coverage": token_coverage,
        "wl_height": args.wl_height,
        "wl_height_source": "paper" if args.wl_height == PAPER_WL_HEIGHT else "command line",
        "released_graph2vec_default_wl_height": RELEASED_WL_DEFAULT,
        "graph2vec_vector_size": args.vector_size,
        "doc2vec_mode": "dbow (dm=0)",
        "doc2vec_dm": 0,
        "doc2vec_dbow_words": 0,
        "doc2vec_hierarchical_softmax": 0,
        "doc2vec_negative_samples": 5,
        "doc2vec_window": args.doc2vec_window,
        "doc2vec_min_count": args.doc2vec_min_count,
        "doc2vec_down_sampling": args.doc2vec_sample,
        "doc2vec_epochs": args.doc2vec_epochs,
        "doc2vec_workers": args.doc2vec_workers,
        "doc2vec_alpha": args.doc2vec_alpha,
        "doc2vec_min_alpha": args.doc2vec_min_alpha,
        "inference_epochs": args.inference_epochs,
        "inference_alpha": args.inference_alpha,
        "inference_min_alpha": args.inference_min_alpha,
        "random_seeds": {
            "experiment": args.seed,
            "python_hash_seed": int(os.environ["PYTHONHASHSEED"]),
            "tn_doc2vec": args.seed + 101,
            "temporal_tsgn_doc2vec": args.seed + 202,
            "random_forest": 1,
        },
        "training_uses_only_training_graphs": True,
        "clean_test_inferred_inductively": True,
        "adversarial_test_inferred_inductively": True,
        "test_or_adversarial_vocabulary_updates": False,
        "adversarial_training": False,
        "training_address_count": len(selected_train),
        "excluded_non_account_addresses": excluded_non_accounts,
        "training_address_hash": address_hash(selected_train),
        "saved_train_address_hash": address_hash(train_addresses),
        "saved_test_address_hash": address_hash(test_addresses),
        "split_source": split_source,
        "split_matches_ml_test_predictions": True,
        "observation_timestamp": observation_timestamp,
        "observation_timestamp_source": observation_source,
        "pca_dimension": pca_dimension,
        "paper_target_pca_dimension": args.vector_size,
        "debug_reduced_pca": pca_dimension != args.vector_size,
        "rf_configuration": RF_CONFIGURATION,
        "grid_search_n_jobs": 1,
        "grid_search_error_score": "raise",
        "grid_search_fold_preprocessing_cache": True,
        "rf_best_params": {
            "n_estimators": int(pipeline.best_params_["classifier__n_estimators"])
        },
        "rf_best_cv_accuracy": float(pipeline.best_score_),
        "cv_preprocessing_fitted_within_each_fold": True,
        "sklearn_version": sklearn_version,
        "gensim_version": gensim_version,
        "networkx_version": nx.__version__,
        "numpy_version": np.__version__,
        "inference_settings": clean_inference_configuration,
        "frozen_fingerprint_before_inference": frozen_before,
        "frozen_fingerprint_after_clean_inference": after_clean,
        "frozen_fingerprint_after_adversarial_inference": after_adversarial,
        "empty_tn_training_documents": empty_tn,
        "empty_temporal_tsgn_training_documents": empty_temporal,
        "unused_tabular_feature_count": len(unused_columns),
        "debug_subset": debug_subset,
        "attack_strategy": args.strategy,
        "topology_aware_supplementary_attack": topology_aware,
        "topology_main_result_directory": (
            str(topology_main_result_directory)
            if topology_main_result_directory is not None
            else None
        ),
        "topology_main_clean_probability_max_difference": (
            topology_main_clean_probability_max_difference
        ),
    }
    (args.output_dir / "graph2vec_model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    if topology_aware:
        write_topology_aware_outputs(args, summary, visibility, oov)
    else:
        write_reproduction_notes(args.output_dir, metadata, clean_frame)
        write_latex(clean_frame, summary, args.output_dir)
        comparison = comparison_frame(args.ml_attack_dir, summary)
        write_comparison(comparison, args.comparison_output_dir)

    normalized_label = DETECTOR_LABEL.lower()
    if "exact" in normalized_label or "diffpool" in normalized_label:
        raise AssertionError("Detector was assigned a scientifically invalid label")

    print(
        f"Clean accuracy={clean_row['accuracy']:.4f}; macro-F1={clean_row['macro_f1']:.4f}; "
        f"phishing-F1={clean_row['phishing_f1']:.4f}"
    )
    if not summary.empty:
        print_columns = [
            "operator",
            "budget",
            "global_ASR",
            "conditional_ASR",
            "eligible_targets",
        ]
        if topology_aware:
            print_columns.extend(
                [
                    "avg_unique_generated_aux_addresses",
                    "avg_new_tn_nodes",
                    "avg_wl_token_change_count",
                    "avg_oov_token_fraction_adv",
                ]
            )
        print(summary[print_columns].to_string(index=False))
    print("Frozen Doc2Vec fingerprints remained unchanged after all inference.")
    if debug_subset:
        print("WARNING: debug subset active; these are smoke-test results only")


if __name__ == "__main__":
    main()
