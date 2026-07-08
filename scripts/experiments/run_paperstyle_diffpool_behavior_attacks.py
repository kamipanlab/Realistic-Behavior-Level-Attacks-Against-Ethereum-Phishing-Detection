#!/usr/bin/env python3
# KamiPan Lab 2026
"""Paper-style Temporal-TSGN + DiffPool representation attack evaluation.

This script implements the DiffPool branch in the paper-style representation
protocol instead of using the lower-performing end-to-end dual DiffPool
classifier:

  TN graph -> supervised DiffPool encoder -> TN embedding
  Temporal-TSGN graph -> supervised DiffPool encoder -> Temporal embedding
  concatenate -> StandardScaler -> PCA -> StandardScaler -> RandomForest GridSearchCV

The fitted encoders, PCA, scaler and RandomForest are frozen for clean and
append-only adversarial test inference.  This preserves the behavior-attack
protocol while moving the detector closer to the original TSGN experimental
style, where graph representations are concatenated, reduced by PCA and fed to
RandomForest.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import tempfile
import time
import warnings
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
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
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
)
from run_diffpool_behavior_attacks import (  # noqa: E402
    DETECTOR_LABEL as END_TO_END_DIFFPOOL_LABEL,
    EMBEDDING_DIMENSION,
    GENERATED_COLUMNS,
    GRAPH_CACHE_SCHEMA_VERSION,
    HIDDEN_CHANNELS,
    NORMALIZATION_VERSION,
    NODE_FEATURE_TRANSFORMS,
    SECOND_POOL_CLUSTERS,
    FIRST_POOL_CLUSTERS,
    GraphPairStore,
    autocast_context,
    build_graph_pair,
    graph_size_summary,
    load_torch_runtime,
    make_batch_sampler_class,
    make_collate,
    make_dataset_class,
    make_model_classes,
    model_fingerprint,
    move_batch,
    probability_diagnostics,
    process_rss_mb,
    raw_graph_size_estimates,
    reset_masked_batch_norm_statistics,
    resolve_device,
    set_seeds,
    split_dense_feasible_addresses,
)
from run_graph2vec_behavior_attacks import (  # noqa: E402
    TOPOLOGY_AWARE_STRATEGY,
    choose_debug_test_addresses,
    load_address_labels,
    resolve_observation_timestamp,
    topology_aware_transactions,
)
from run_tsgn_behavior_attacks import (  # noqa: E402
    TRANSACTION_SCOPES,
    address_hash,
    graph_account_addresses,
    load_tsgn_modules,
    load_token_histories,
    normalize_scoped_tn_rows,
    resolve_token_directories,
    stratified_cap,
    token_history_coverage,
)


MODEL_ID = "paperstyle_temporal_tsgn_diffpool_rf"
DETECTOR_LABEL = "Paper-style Temporal-TSGN + DiffPool representation + RF"

CLEAN_COLUMNS = [
    "model",
    "detector",
    "evaluated_test_samples",
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "benign_precision",
    "benign_recall",
    "benign_f1",
    "phishing_precision",
    "phishing_recall",
    "phishing_f1",
    "roc_auc",
    "confusion_tn",
    "confusion_fp",
    "confusion_fn",
    "confusion_tp",
    "debug_subset",
]

ATTACK_COLUMNS = [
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
    "clean_tn_nodes",
    "adv_tn_nodes",
    "clean_temporal_tsgn_nodes",
    "adv_temporal_tsgn_nodes",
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
    "adversarial_phishing_recall",
    "avg_clean_phishing_prob",
    "avg_adv_phishing_prob",
    "avg_probability_drop",
    "debug_subset",
]


def parse_args() -> argparse.Namespace:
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
    )
    parser.add_argument(
        "--node_feature_transform",
        choices=NODE_FEATURE_TRANSFORMS,
        default=None,
        help=(
            "Weighted-degree feature transform for DiffPool. Defaults to log1p "
            "for ERC-inclusive scope and raw for ETH-only scopes."
        ),
    )
    parser.add_argument("--allow_incomplete_token_data", action="store_true")
    parser.add_argument("--max_train_samples", type=int)
    parser.add_argument("--max_targets", type=int)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--large_graph_threshold", type=int, default=3000)
    parser.add_argument("--max_dense_nodes", type=int, default=10000)
    parser.add_argument("--validation_size", type=float, default=0.1)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--aux_loss_weight", type=float, default=0.0)
    parser.add_argument("--mixed_precision", choices=("auto", "on", "off"), default="auto")
    parser.add_argument(
        "--rf_n_jobs",
        type=int,
        default=1,
        help=(
            "Parallel jobs for RandomForest GridSearchCV. The released code used "
            "n_jobs=-1, but the local macOS sandbox may block loky semaphores; "
            "default 1 preserves the same grid without changing model candidates."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--observation_timestamp", type=int)
    args = parser.parse_args()
    try:
        args.operators = parse_csv_choices(args.operators, ALLOWED_OPERATORS, "--operators")
        args.budgets = parse_budgets(args.budgets)
    except argparse.ArgumentTypeError as error:
        parser.error(str(error))
    for name in ("max_aux_addresses", "epochs", "batch_size", "large_graph_threshold"):
        if getattr(args, name) < 1:
            parser.error(f"--{name} must be positive")
    if args.max_dense_nodes == 0:
        parser.error("--max_dense_nodes must be positive or negative to disable")
    if args.max_train_samples is not None and args.max_train_samples < 40:
        parser.error("--max_train_samples must be at least 40 for RF cv=10 smoke tests")
    if args.max_targets is not None and args.max_targets < 1:
        parser.error("--max_targets must be positive")
    if not 0 < args.validation_size < 0.5:
        parser.error("--validation_size must be between 0 and 0.5")
    if args.node_feature_transform is None:
        args.node_feature_transform = (
            "log1p" if args.transaction_scope == "normal_internal_token" else "raw"
        )
    if args.allow_incomplete_token_data and not (
        args.max_train_samples is not None and args.max_targets is not None
    ):
        parser.error("--allow_incomplete_token_data is only allowed for capped smoke tests")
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


def make_branch_classifier_class(torch, DualDiffPool):
    class DiffPoolBranchClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            # Reuse the audited released-style branch implementation.  The TN and
            # Temporal encoders are trained as separate models below.
            self.encoder = DualDiffPool().tn_branch
            self.classifier = torch.nn.Linear(EMBEDDING_DIMENSION, 2)

        def forward(self, batch, branch_name):
            if branch_name == "tn":
                prefix = "tn"
            elif branch_name == "temporal":
                prefix = "tt"
            else:
                raise ValueError(f"Unknown branch {branch_name!r}")
            embedding, link_loss, entropy_loss = self.encoder(
                batch[f"{prefix}_x"],
                batch[f"{prefix}_adj"],
                batch[f"{prefix}_mask"],
                all_nodes_valid=batch[f"{prefix}_all_nodes_valid"],
            )
            logits = self.classifier(embedding)
            return logits, embedding, link_loss, entropy_loss

    return DiffPoolBranchClassifier


def branch_loader(addresses, label_lookup, store, batch_size, size_lookup, large_threshold, shuffle, seed, DatasetClass, SamplerClass, DataLoader, collate):
    dataset = DatasetClass(addresses, label_lookup, store)
    sampler = SamplerClass(addresses, size_lookup, batch_size, large_threshold, shuffle, seed)
    loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=collate, num_workers=0)
    return loader, sampler


def evaluate_branch(model, loader, branch_name, device, torch, mixed_precision, include_embeddings=False):
    model.eval()
    rows = []
    embeddings = {}
    with torch.no_grad():
        for batch in loader:
            batch = move_batch(batch, device)
            with autocast_context(torch, device, mixed_precision):
                logits, embedding, _, _ = model(batch, branch_name)
            probability = torch.softmax(logits.float(), dim=-1)[:, 1]
            prediction = torch.argmax(logits, dim=-1)
            for idx, address in enumerate(batch["addresses"]):
                row = {
                    "address": address,
                    "true_label": int(batch["labels"][idx].cpu().item()),
                    "prediction": int(prediction[idx].cpu().item()),
                    "phishing_probability": float(probability[idx].cpu().item()),
                }
                rows.append(row)
                if include_embeddings:
                    embeddings[address] = (
                        embedding[idx].detach().float().cpu().numpy().astype(float)
                    )
    frame = pd.DataFrame(rows)
    return frame, embeddings


def train_branch_model(
    branch_name,
    model,
    train_loader,
    train_sampler,
    validation_loader,
    args,
    device,
    torch,
    F,
    mixed_precision,
    checkpoint_path,
):
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scaler = torch.amp.GradScaler("cuda", enabled=mixed_precision and device.type == "cuda")
    history = []
    best_score = -float("inf")
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        train_sampler.set_epoch(epoch)
        reset_masked_batch_norm_statistics(model)
        model.train()
        total_loss = 0.0
        total_examples = 0
        started = time.time()
        for batch_index, batch in enumerate(train_loader, start=1):
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(torch, device, mixed_precision):
                logits, _, link_loss, entropy_loss = model(batch, branch_name)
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
            if batch_index % 250 == 0:
                print(
                    f"  {branch_name} epoch {epoch:03d}: processed {batch_index} batches; "
                    f"elapsed={time.time() - started:.1f}s",
                    flush=True,
                )
        validation, _ = evaluate_branch(
            model, validation_loader, branch_name, device, torch, mixed_precision
        )
        validation_precision, validation_recall, validation_f1, _ = precision_recall_fscore_support(
            validation["true_label"],
            validation["prediction"],
            labels=[0, 1],
            zero_division=0,
        )
        _, _, validation_macro_f1, _ = precision_recall_fscore_support(
            validation["true_label"],
            validation["prediction"],
            average="macro",
            zero_division=0,
        )
        # The released Diffpool.py selects the checkpoint by phishing-class
        # F1 (its test() helper manually computes TP/FP/FN for label 1).
        # Keep that model-selection criterion here; macro-F1 is only logged.
        validation_phishing_f1 = float(validation_f1[1])
        row = {
            "branch": branch_name,
            "epoch": epoch,
            "train_loss": total_loss / max(total_examples, 1),
            "validation_macro_f1": float(validation_macro_f1),
            "validation_phishing_precision": float(validation_precision[1]),
            "validation_phishing_recall": float(validation_recall[1]),
            "validation_phishing_f1": validation_phishing_f1,
            "elapsed_seconds": time.time() - started,
            "rss_mb": process_rss_mb(),
        }
        history.append(row)
        if validation_phishing_f1 > best_score + 1e-12:
            best_score = validation_phishing_f1
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "branch": branch_name,
                    "best_epoch": best_epoch,
                    "best_validation_phishing_f1": best_score,
                    "best_validation_macro_f1": float(validation_macro_f1),
                    "architecture": {
                        "encoder": "released_style_dense_diffpool_branch",
                        "first_pool_clusters": FIRST_POOL_CLUSTERS,
                        "second_pool_clusters": SECOND_POOL_CLUSTERS,
                        "hidden_channels": HIDDEN_CHANNELS,
                        "embedding_dimension": EMBEDDING_DIMENSION,
                        "normalization": NORMALIZATION_VERSION,
                        "transaction_scope": args.transaction_scope,
                        "node_feature_transform": args.node_feature_transform,
                    },
                },
                checkpoint_path,
            )
        print(
            f"{branch_name} epoch {epoch:03d}: loss={row['train_loss']:.5f}; "
            f"val_phishing_f1={validation_phishing_f1:.5f}; "
            f"val_macro_f1={validation_macro_f1:.5f}; best={best_score:.5f}; "
            f"time={row['elapsed_seconds']:.1f}s",
            flush=True,
        )
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return history, checkpoint


def build_rf_pipeline(train_embeddings, train_labels, args):
    train_embeddings = np.asarray(train_embeddings, dtype=float)
    train_labels = np.asarray(train_labels, dtype=int)
    if not np.isfinite(train_embeddings).all():
        raise ValueError("Training DiffPool embeddings contain NaN/Inf")
    counts = pd.Series(train_labels).value_counts()
    if counts.min() < 10:
        raise ValueError("Each class needs at least 10 training samples for cv=10")
    minimum_cv_train_size = len(train_embeddings) - math.ceil(len(train_embeddings) / 10)
    pca_dimension = min(EMBEDDING_DIMENSION, train_embeddings.shape[1], minimum_cv_train_size)
    if pca_dimension < EMBEDDING_DIMENSION and args.max_train_samples is None:
        raise ValueError("Full run cannot reduce below DiffPool embedding dimension")
    pipeline = Pipeline(
        [
            # The released classification.py standardizes learned/features
            # before RandomForest.  For the concatenated TN+Temporal embedding
            # with PCA fusion, pre-PCA scaling also prevents extreme DiffPool
            # activations from producing unstable PCA projections; the second
            # scaler keeps the RF input standardized after dimensionality
            # reduction.
            ("pre_pca_scaler", StandardScaler()),
            ("pca", PCA(n_components=pca_dimension, random_state=args.seed)),
            ("post_pca_scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(random_state=1, class_weight=None),
            ),
        ]
    )
    search = GridSearchCV(
        pipeline,
        param_grid={"classifier__n_estimators": [20, 50, 100, 200]},
        cv=10,
        n_jobs=args.rf_n_jobs,
        return_train_score=True,
        error_score="raise",
    )
    with warnings.catch_warnings():
        # Some local sklearn/Accelerate combinations emit spurious RuntimeWarning
        # messages from PCA's matmul path even for small finite inputs.  We keep
        # explicit finite checks before/after prediction, so suppress only these
        # known linear-algebra warnings to avoid flooding long full runs.
        warnings.filterwarnings(
            "ignore",
            category=RuntimeWarning,
            message=".*encountered in matmul.*",
        )
        search.fit(train_embeddings, train_labels)
    return search, pca_dimension


def predict_pipeline(search, embeddings):
    embeddings = np.asarray(embeddings, dtype=float)
    if not np.isfinite(embeddings).all():
        raise ValueError("DiffPool embeddings contain NaN/Inf before RF prediction")
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=RuntimeWarning,
            message=".*encountered in matmul.*",
        )
        predictions = np.asarray(search.predict(embeddings), dtype=int)
        probabilities_all = search.predict_proba(embeddings)
    classes = list(search.classes_)
    if 1 not in classes:
        raise ValueError("RF has no phishing class")
    probabilities = probabilities_all[:, classes.index(1)]
    if not np.isfinite(probabilities).all():
        raise ValueError("RF returned invalid probabilities")
    return predictions, probabilities


def clean_metrics(addresses, labels, predictions, probabilities, debug_subset):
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
        "evaluated_test_samples": len(addresses),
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
        "roc_auc": roc_auc_score(labels, probabilities) if len(set(labels)) == 2 else np.nan,
        "confusion_tn": int(matrix[0, 0]),
        "confusion_fp": int(matrix[0, 1]),
        "confusion_fn": int(matrix[1, 0]),
        "confusion_tp": int(matrix[1, 1]),
        "debug_subset": bool(debug_subset),
    }


def summarize_attack_rows(rows, full_test_phishing, evaluated_phishing, debug_subset):
    if not rows:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)
    frame = pd.DataFrame(rows)
    summaries = []
    for keys, group in frame.groupby(["operator", "strategy", "budget", "combined_allocation"], dropna=False):
        operator, strategy, budget, combined_allocation = keys
        eligible = len(group)
        successes = int(group["success"].sum())
        summaries.append(
            {
                "model": MODEL_ID,
                "operator": operator,
                "strategy": strategy,
                "budget": int(budget),
                "combined_allocation": combined_allocation,
                "full_test_phishing_targets": len(full_test_phishing),
                "test_phishing_targets": len(full_test_phishing),
                "evaluated_test_phishing_targets": len(evaluated_phishing),
                "eligible_targets": eligible,
                "successful_attacks": successes,
                "conditional_ASR": successes / eligible if eligible else np.nan,
                "global_ASR": successes / len(full_test_phishing) if full_test_phishing else np.nan,
                "adversarial_phishing_recall": 1.0 - successes / eligible if eligible else np.nan,
                "avg_clean_phishing_prob": group["clean_phishing_prob"].mean(),
                "avg_adv_phishing_prob": group["adv_phishing_prob"].mean(),
                "avg_probability_drop": group["probability_drop"].mean(),
                "debug_subset": bool(debug_subset),
            }
        )
    return pd.DataFrame(summaries, columns=SUMMARY_COLUMNS).sort_values(
        ["operator", "budget"]
    )


def concatenate_embeddings(addresses, tn_embeddings, temporal_embeddings):
    rows = []
    for address in addresses:
        if address not in tn_embeddings or address not in temporal_embeddings:
            raise KeyError(f"Missing DiffPool embedding for {address}")
        rows.append(np.concatenate([tn_embeddings[address], temporal_embeddings[address]]))
    result = np.asarray(rows, dtype=float)
    if result.shape != (len(addresses), 2 * EMBEDDING_DIMENSION):
        raise ValueError("Invalid concatenated DiffPool embedding shape")
    if not np.isfinite(result).all():
        raise ValueError("DiffPool embeddings contain NaN/Inf")
    return result


def embedding_diagnostics(name, embeddings):
    values = np.asarray(embeddings, dtype=float)
    abs_values = np.abs(values)
    return {
        "name": name,
        "shape": list(values.shape),
        "finite": bool(np.isfinite(values).all()),
        "min": float(np.nanmin(values)) if values.size else 0.0,
        "max": float(np.nanmax(values)) if values.size else 0.0,
        "max_abs": float(np.nanmax(abs_values)) if values.size else 0.0,
        "median_abs": float(np.nanmedian(abs_values)) if values.size else 0.0,
        "p99_abs": float(np.nanquantile(abs_values, 0.99)) if values.size else 0.0,
    }


def pair_to_embedding(pair, tn_model, temporal_model, collate, DataLoader, device, torch, mixed_precision):
    loader = DataLoader([(pair, 1)], batch_size=1, shuffle=False, collate_fn=collate, num_workers=0)
    tn_frame, tn_embeddings = evaluate_branch(
        tn_model, loader, "tn", device, torch, mixed_precision, include_embeddings=True
    )
    temporal_frame, temporal_embeddings = evaluate_branch(
        temporal_model, loader, "temporal", device, torch, mixed_precision, include_embeddings=True
    )
    address = pair["address"]
    return np.concatenate([tn_embeddings[address], temporal_embeddings[address]])


def scoped_latest_timestamp(address, normal_data, internal_data, token_histories, transaction_scope):
    """Return latest timestamp from the exact transaction scope used for graphs.

    The tabular attack helper only knows normal/internal histories.  Once this
    DiffPool baseline includes token-transfer rows in the graph, append-only
    timestamp checks must also consider token events; otherwise a generated
    normal transaction could be placed before an existing ERC event.
    """

    rows = normalize_scoped_tn_rows(
        address,
        normal_data,
        internal_data,
        transaction_scope,
        token_histories or {},
    )
    return max((int(row.get("timestamp", 0) or 0) for row in rows), default=0)


def write_notes(output_dir, metadata, clean_frame):
    row = clean_frame.iloc[0].to_dict()
    lines = [
        "# Paper-style Temporal-TSGN + DiffPool representation + RF",
        "",
        "This detector is designed to be closer to the TSGN paper's representation-plus-RandomForest evaluation style than the end-to-end dual DiffPool classifier.",
        "",
        "Pipeline:",
        "",
        "1. Train one supervised DiffPool encoder on TN graphs from the training split.",
        "2. Train one supervised DiffPool encoder on Temporal-TSGN graphs from the training split.",
        "3. Freeze both encoders and extract graph embeddings.",
        "4. Concatenate TN and Temporal-TSGN embeddings.",
        "5. Fit StandardScaler, PCA, StandardScaler and RandomForest GridSearchCV on training embeddings only.",
        "6. Rebuild clean/adversarial test graphs and evaluate through the frozen pipeline.",
        "",
        "This is still an adapted, inductive behavior-attack baseline. It is not an exact reproduction of the original TSGN paper because the attack setting requires fixed splits, persistent checkpoints and repeated per-sample adversarial inference.",
        "",
        f"Transaction scope: `{metadata['transaction_scope']}`.",
        f"Node feature transform: `{metadata['node_feature_transform']}`.",
        f"Clean accuracy: {row['accuracy']:.4f}.",
        f"Clean macro-F1: {row['macro_f1']:.4f}.",
        f"RF best params: `{metadata['rf_pipeline']['rf_best_params']}`.",
    ]
    (output_dir / "paperstyle_diffpool_reproduction_notes.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def write_latex_tables(output_dir, clean_frame, summary_frame):
    clean = clean_frame.iloc[0]
    (output_dir / "latex_paperstyle_diffpool_clean_table.tex").write_text(
        "\\begin{tabular}{lrrrr}\\toprule\n"
        "Model & Accuracy & Macro-F1 & Phishing Recall & ROC-AUC \\\\\n"
        "\\midrule\n"
        f"Paper-style DiffPool+RF & {clean['accuracy']:.4f} & {clean['macro_f1']:.4f} & "
        f"{clean['phishing_recall']:.4f} & {clean['roc_auc']:.4f} \\\\\n"
        "\\bottomrule\n\\end{tabular}\n",
        encoding="utf-8",
    )
    if summary_frame.empty:
        return
    rows = [
        "\\begin{tabular}{llrrrr}\\toprule",
        "Operator & Budget & Eligible & Conditional ASR & Global ASR & Prob. Drop \\\\",
        "\\midrule",
    ]
    for _, row in summary_frame.sort_values(["operator", "budget"]).iterrows():
        rows.append(
            f"{row['operator']} & {int(row['budget'])} & {int(row['eligible_targets'])} & "
            f"{row['conditional_ASR']:.4f} & {row['global_ASR']:.4f} & "
            f"{row['avg_probability_drop']:.4f} \\\\"
        )
    rows.extend(["\\bottomrule", "\\end{tabular}"])
    (output_dir / "latex_paperstyle_diffpool_attack_summary_table.tex").write_text(
        "\n".join(rows) + "\n", encoding="utf-8"
    )


def write_asr_figure(output_dir, summary_frame):
    if summary_frame.empty:
        return
    fig, axis = plt.subplots(figsize=(7.5, 4.8))
    for operator, group in summary_frame.groupby("operator"):
        group = group.sort_values("budget")
        axis.plot(
            group["budget"],
            group["global_ASR"],
            marker="o",
            linewidth=1.8,
            label=operator,
        )
    axis.set_xlabel("Transaction budget")
    axis.set_ylabel("Global ASR")
    axis.set_title("Paper-style DiffPool+RF ASR vs budget")
    axis.grid(True, alpha=0.25)
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "figure_paperstyle_diffpool_global_asr_vs_budget.png", dpi=300)
    fig.savefig(output_dir / "figure_paperstyle_diffpool_global_asr_vs_budget.pdf")
    plt.close(fig)


def write_ml_comparison_outputs(comparison_dir, ml_attack_dir, diffpool_summary):
    ml_summary_path = ml_attack_dir / "attack_summary.csv"
    if not ml_summary_path.exists() or diffpool_summary.empty:
        return
    ml = pd.read_csv(ml_summary_path)
    rows = []
    for _, row in ml.iterrows():
        rows.append(
            {
                "model": str(row["model"]),
                "operator": str(row["operator"]),
                "strategy": str(row["strategy"]),
                "budget": int(row["budget"]),
                "test_phishing_targets": int(row["test_phishing_targets"]),
                "eligible_targets": int(row["eligible_targets"]),
                "successful_attacks": int(row["successful_attacks"]),
                "conditional_ASR": float(row["conditional_ASR"]),
                "global_ASR": float(row["global_ASR"]),
                "adversarial_phishing_recall": float(row["adv_phishing_recall"]),
                "avg_probability_drop": float(row["avg_prob_drop"]),
            }
        )
    for _, row in diffpool_summary.iterrows():
        rows.append(
            {
                "model": MODEL_ID,
                "operator": str(row["operator"]),
                "strategy": str(row["strategy"]),
                "budget": int(row["budget"]),
                "test_phishing_targets": int(row["test_phishing_targets"]),
                "eligible_targets": int(row["eligible_targets"]),
                "successful_attacks": int(row["successful_attacks"]),
                "conditional_ASR": float(row["conditional_ASR"]),
                "global_ASR": float(row["global_ASR"]),
                "adversarial_phishing_recall": float(row["adversarial_phishing_recall"]),
                "avg_probability_drop": float(row["avg_probability_drop"]),
            }
        )
    comparison = pd.DataFrame(rows)
    comparison.to_csv(
        comparison_dir / "ml_vs_paperstyle_diffpool_attack_summary.csv", index=False
    )

    selected = comparison[
        comparison["operator"].isin(["incoming", "outgoing", "diversification", "value", "combined"])
    ].copy()
    if not selected.empty:
        lines = [
            "\\begin{tabular}{llrrrr}",
            "\\toprule",
            "Model & Operator & Budget & Eligible & Conditional ASR & Global ASR \\\\",
            "\\midrule",
        ]
        table = selected.sort_values(["model", "operator", "budget"])
        for _, row in table.iterrows():
            if int(row["budget"]) not in {1, 5, 10, 20, 50, 100}:
                continue
            lines.append(
                f"{row['model']} & {row['operator']} & {int(row['budget'])} & "
                f"{int(row['eligible_targets'])} & {row['conditional_ASR']:.4f} & "
                f"{row['global_ASR']:.4f} \\\\"
            )
        lines.extend(["\\bottomrule", "\\end{tabular}"])
        (comparison_dir / "latex_ml_vs_paperstyle_diffpool_table.tex").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )

        fig, axis = plt.subplots(figsize=(8.5, 5.0))
        for (model, operator), group in selected.groupby(["model", "operator"]):
            if operator not in {"value", "outgoing", "diversification", "incoming", "combined"}:
                continue
            group = group.sort_values("budget")
            axis.plot(
                group["budget"],
                group["global_ASR"],
                marker="o",
                linewidth=1.6,
                label=f"{model}-{operator}",
            )
        axis.set_xlabel("Transaction budget")
        axis.set_ylabel("Global ASR")
        axis.set_title("ML vs Paper-style Temporal-TSGN DiffPool")
        axis.grid(True, alpha=0.25)
        axis.legend(frameon=False, fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(
            comparison_dir / "figure_ml_vs_paperstyle_diffpool_global_asr_vs_budget.png",
            dpi=300,
        )
        fig.savefig(
            comparison_dir / "figure_ml_vs_paperstyle_diffpool_global_asr_vs_budget.pdf"
        )
        plt.close(fig)


def main():
    args = parse_args()
    topology_aware = args.strategy == TOPOLOGY_AWARE_STRATEGY
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.comparison_output_dir.mkdir(parents=True, exist_ok=True)
    runtime = load_torch_runtime()
    torch = runtime["torch"]
    F = runtime["F"]
    DataLoader = runtime["DataLoader"]
    GraphPairDataset = make_dataset_class(runtime["Dataset"])
    DynamicSizeBatchSampler = make_batch_sampler_class(runtime["Sampler"])
    collate = make_collate(torch)
    set_seeds(args.seed, torch)
    device = resolve_device(torch)
    mixed_precision = (
        args.mixed_precision == "on"
        or (args.mixed_precision == "auto" and device.type == "cuda")
    )
    if mixed_precision and device.type != "cuda":
        warnings.warn("Mixed precision requested but CUDA is unavailable; using float32")
        mixed_precision = False
    code_dir, nx, module, _ = load_tsgn_modules(args.tsgn_dir)
    DualDiffPool = make_model_classes(
        torch, F, runtime["DenseSAGEConv"], runtime["dense_diff_pool"]
    )
    BranchClassifier = make_branch_classifier_class(torch, DualDiffPool)
    print(f"Released Temporal-TSGN code: {code_dir}")
    print(f"Detector: {DETECTOR_LABEL}")
    print(f"Device: {device}; mixed_precision={mixed_precision}")
    print(f"Transaction scope: {args.transaction_scope}")
    print(f"Node feature transform: {args.node_feature_transform}")

    addresses, labels, unused_columns = load_address_labels(args.input_csv)
    label_lookup = dict(zip(addresses, labels.astype(int)))
    train_addresses, test_addresses, split_source = resolve_split_addresses(
        addresses, labels, args.split_dir, args.split_dir, args.seed
    )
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
        raise AssertionError("Paper-style DiffPool and ML test splits differ")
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
            raise RuntimeError("Token downloads are incomplete; resume downloader before paper run")

    graph_train_addresses = graph_account_addresses(train_addresses)
    graph_test_addresses = graph_account_addresses(test_addresses)
    excluded_non_accounts = sorted(set(train_addresses) - set(graph_train_addresses))

    print("Scanning graph sizes for dense DiffPool feasibility...")
    size_lookup = raw_graph_size_estimates(
        sorted(set(graph_train_addresses) | set(graph_test_addresses)),
        normal_dir,
        internal_dir,
        token_directories,
        args.transaction_scope,
    )
    size_lookup.reset_index().to_csv(
        args.output_dir / "paperstyle_diffpool_graph_size_statistics.csv", index=False
    )
    size_summary = graph_size_summary(size_lookup, args.large_graph_threshold)
    feasible_train, train_exclusions = split_dense_feasible_addresses(
        graph_train_addresses, size_lookup, args.max_dense_nodes, "train"
    )
    feasible_test, test_exclusions = split_dense_feasible_addresses(
        graph_test_addresses, size_lookup, args.max_dense_nodes, "test"
    )
    dense_exclusions = pd.DataFrame(train_exclusions + test_exclusions)
    if not dense_exclusions.empty:
        dense_exclusions.to_csv(
            args.output_dir / "paperstyle_diffpool_dense_infeasible_addresses.csv",
            index=False,
        )
    dense_excluded_test_phishing = [
        str(row["address"]).lower()
        for row in test_exclusions
        if label_lookup.get(str(row["address"]).lower()) == 1
    ]
    print(
        f"Dense feasible train={len(feasible_train)}/{len(graph_train_addresses)}, "
        f"test={len(feasible_test)}/{len(graph_test_addresses)}, "
        f"excluded={len(dense_exclusions)}"
    )

    selected_pool = stratified_cap(sorted(feasible_train), label_lookup, args.max_train_samples, args.seed)
    if set(selected_pool) & set(test_addresses):
        raise AssertionError("Training pool leaked test addresses")
    selected_labels = np.asarray([label_lookup[address] for address in selected_pool], dtype=int)
    if len(set(selected_labels)) < 2:
        raise ValueError("Training pool has fewer than two classes")
    train_branch_addresses, validation_addresses = train_test_split(
        selected_pool,
        test_size=args.validation_size,
        random_state=args.seed,
        stratify=selected_labels,
    )
    train_branch_addresses = sorted(train_branch_addresses)
    validation_addresses = sorted(validation_addresses)
    debug_subset = args.max_train_samples is not None or args.max_targets is not None
    print(
        f"Saved train={len(train_addresses)}, encoder train={len(train_branch_addresses)}, "
        f"validation={len(validation_addresses)}, RF train={len(selected_pool)}, "
        f"saved test={len(test_addresses)}, dense-feasible test={len(feasible_test)}, "
        f"excluded non-account sinks={len(excluded_non_accounts)}"
    )

    store = GraphPairStore(
        args.output_dir / "graph_cache",
        normal_dir,
        internal_dir,
        token_directories,
        nx,
        module,
        args.transaction_scope,
        args.node_feature_transform,
    )
    train_loader, train_sampler = branch_loader(
        train_branch_addresses,
        label_lookup,
        store,
        args.batch_size,
        size_lookup,
        args.large_graph_threshold,
        True,
        args.seed,
        GraphPairDataset,
        DynamicSizeBatchSampler,
        DataLoader,
        collate,
    )
    validation_loader, _ = branch_loader(
        validation_addresses,
        label_lookup,
        store,
        args.batch_size,
        size_lookup,
        args.large_graph_threshold,
        False,
        args.seed,
        GraphPairDataset,
        DynamicSizeBatchSampler,
        DataLoader,
        collate,
    )
    rf_loader, _ = branch_loader(
        selected_pool,
        label_lookup,
        store,
        args.batch_size,
        size_lookup,
        args.large_graph_threshold,
        False,
        args.seed,
        GraphPairDataset,
        DynamicSizeBatchSampler,
        DataLoader,
        collate,
    )

    tn_model = BranchClassifier().to(device)
    temporal_model = BranchClassifier().to(device)
    print("Training TN DiffPool encoder...")
    tn_history, tn_checkpoint = train_branch_model(
        "tn",
        tn_model,
        train_loader,
        train_sampler,
        validation_loader,
        args,
        device,
        torch,
        F,
        mixed_precision,
        args.output_dir / "paperstyle_diffpool_tn_best_checkpoint.pt",
    )
    print("Training Temporal-TSGN DiffPool encoder...")
    temporal_history, temporal_checkpoint = train_branch_model(
        "temporal",
        temporal_model,
        train_loader,
        train_sampler,
        validation_loader,
        args,
        device,
        torch,
        F,
        mixed_precision,
        args.output_dir / "paperstyle_diffpool_temporal_best_checkpoint.pt",
    )
    pd.DataFrame(tn_history + temporal_history).to_csv(
        args.output_dir / "paperstyle_diffpool_training_history.csv", index=False
    )
    fingerprint_before = {
        "tn": model_fingerprint(tn_model, torch),
        "temporal": model_fingerprint(temporal_model, torch),
    }

    print("Extracting training DiffPool embeddings for RF...")
    _, train_tn_embeddings = evaluate_branch(
        tn_model, rf_loader, "tn", device, torch, mixed_precision, include_embeddings=True
    )
    _, train_temporal_embeddings = evaluate_branch(
        temporal_model, rf_loader, "temporal", device, torch, mixed_precision, include_embeddings=True
    )
    train_embeddings = concatenate_embeddings(selected_pool, train_tn_embeddings, train_temporal_embeddings)
    train_embedding_diagnostics = embedding_diagnostics("train", train_embeddings)
    train_labels = np.asarray([label_lookup[address] for address in selected_pool], dtype=int)
    rf_search, pca_dimension = build_rf_pipeline(train_embeddings, train_labels, args)
    joblib.dump(rf_search, args.output_dir / "paperstyle_diffpool_rf_pipeline.pkl")
    joblib.dump(rf_search.best_estimator_.named_steps["pca"], args.output_dir / "paperstyle_diffpool_pca.pkl")
    joblib.dump(rf_search.best_estimator_.named_steps["pre_pca_scaler"], args.output_dir / "paperstyle_diffpool_pre_pca_scaler.pkl")
    joblib.dump(rf_search.best_estimator_.named_steps["post_pca_scaler"], args.output_dir / "paperstyle_diffpool_scaler.pkl")
    joblib.dump(rf_search.best_estimator_.named_steps["post_pca_scaler"], args.output_dir / "paperstyle_diffpool_post_pca_scaler.pkl")
    joblib.dump(rf_search.best_estimator_.named_steps["classifier"], args.output_dir / "paperstyle_diffpool_random_forest.pkl")

    evaluated_test = choose_debug_test_addresses(feasible_test, label_lookup, args.max_targets, args.seed)
    test_loader, _ = branch_loader(
        evaluated_test,
        label_lookup,
        store,
        args.batch_size,
        size_lookup,
        args.large_graph_threshold,
        False,
        args.seed,
        GraphPairDataset,
        DynamicSizeBatchSampler,
        DataLoader,
        collate,
    )
    clean_tn_frame, clean_tn_embeddings = evaluate_branch(
        tn_model, test_loader, "tn", device, torch, mixed_precision, include_embeddings=True
    )
    clean_temporal_frame, clean_temporal_embeddings = evaluate_branch(
        temporal_model, test_loader, "temporal", device, torch, mixed_precision, include_embeddings=True
    )
    clean_embeddings = concatenate_embeddings(evaluated_test, clean_tn_embeddings, clean_temporal_embeddings)
    clean_embedding_diagnostics = embedding_diagnostics("clean_test", clean_embeddings)
    clean_labels = np.asarray([label_lookup[address] for address in evaluated_test], dtype=int)
    clean_predictions, clean_probabilities = predict_pipeline(rf_search, clean_embeddings)
    clean_predictions_frame = pd.DataFrame(
        {
            "address": evaluated_test,
            "true_label": clean_labels,
            "prediction": clean_predictions,
            "phishing_probability": clean_probabilities,
        }
    )
    clean_predictions_frame.to_csv(args.output_dir / "paperstyle_diffpool_clean_predictions.csv", index=False)
    clean_frame = pd.DataFrame(
        [clean_metrics(evaluated_test, clean_labels, clean_predictions, clean_probabilities, debug_subset)],
        columns=CLEAN_COLUMNS,
    )
    clean_frame.to_csv(args.output_dir / "paperstyle_diffpool_clean_performance.csv", index=False)
    _ = probability_diagnostics(clean_predictions_frame)
    clean_pred_lookup = dict(zip(evaluated_test, clean_predictions))
    clean_prob_lookup = dict(zip(evaluated_test, clean_probabilities))

    full_test_phishing = sorted(address for address in test_addresses if label_lookup[address] == 1)
    evaluated_phishing = [address for address in evaluated_test if label_lookup[address] == 1]
    eligible = [address for address in evaluated_phishing if clean_pred_lookup[address] == 1]
    print(
        f"Full test phishing={len(full_test_phishing)}; dense-feasible/evaluated phishing="
        f"{len(evaluated_phishing)}; eligible={len(eligible)}; "
        f"dense-excluded phishing={len(dense_excluded_test_phishing)}"
    )

    benign_train = sorted(address for address in feasible_train if label_lookup[address] == 0)
    sampler, benign_metadata = estimate_benign_behavior(
        benign_train, normal_dir, observation_timestamp
    )
    (args.output_dir / "paperstyle_diffpool_benign_behavior_statistics.json").write_text(
        json.dumps(benign_metadata, indent=2), encoding="utf-8"
    )

    generated_path = args.output_dir / "paperstyle_diffpool_generated_transactions.csv"
    with generated_path.open("w", encoding="utf-8", newline="") as generated_file:
        generated_writer = csv.DictWriter(generated_file, fieldnames=GENERATED_COLUMNS)
        generated_writer.writeheader()
        attack_rows = []
        for index, address in enumerate(eligible, start=1):
            normal_data, internal_data = load_history(address, normal_dir, internal_dir)
            token_histories = load_token_histories(address, token_directories) if token_directories else {}
            metadata = history_metadata(address, normal_data, internal_data)
            metadata = dict(metadata)
            metadata["latest_timestamp"] = max(
                float(metadata["latest_timestamp"]),
                float(
                    scoped_latest_timestamp(
                        address,
                        normal_data,
                        internal_data,
                        token_histories,
                        args.transaction_scope,
                    )
                ),
            )
            clean_pair = store.get(address)
            historical_nodes = set()
            if topology_aware:
                clean_rows = normalize_scoped_tn_rows(
                    address,
                    normal_data,
                    internal_data,
                    args.transaction_scope,
                    token_histories,
                )
                for row in clean_rows:
                    historical_nodes.add(str(row["from"]).lower())
                    historical_nodes.add(str(row["to"]).lower())
            for operator in args.operators:
                combined_allocation = args.combined_allocation if operator == "combined" else "not_applicable"
                for budget in args.budgets:
                    if topology_aware:
                        generated, _, _, unique_generated_aux = topology_aware_transactions(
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
                    timestamps = [int(tx["generated_timestamp"]) for tx in generated]
                    if not timestamps or any(
                        timestamp <= observation_timestamp or timestamp <= metadata["latest_timestamp"]
                        for timestamp in timestamps
                    ):
                        raise AssertionError("Generated transaction is not append-only")
                    if any(later <= earlier for earlier, later in zip(timestamps, timestamps[1:])):
                        raise AssertionError("Generated timestamps are not strictly increasing")
                    adversarial_normal = append_normal_transactions(normal_data, generated)
                    if adversarial_normal.get("result", [])[: len(normal_data.get("result", []))] != normal_data.get("result", []):
                        raise AssertionError("Historical transactions changed")
                    for transaction in generated:
                        value_wei = int(transaction["value"])
                        generated_writer.writerow(
                            {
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
                                "original_observation_timestamp": transaction["original_observation_timestamp"],
                                "latest_original_tx_timestamp": transaction["latest_original_tx_timestamp"],
                                "attack_start_timestamp": transaction["attack_start_timestamp"],
                                "sampled_delta_seconds": transaction["sampled_delta_seconds"],
                                "generated_timestamp": transaction["generated_timestamp"],
                                "applied_component": transaction["applied_component"],
                                "value_mode": transaction["value_mode"],
                            }
                        )
                    adversarial_pair = build_graph_pair(
                        address,
                        adversarial_normal,
                        internal_data,
                        token_histories,
                        nx,
                        module,
                        args.transaction_scope,
                        args.node_feature_transform,
                    )
                    adversarial_embedding = pair_to_embedding(
                        adversarial_pair,
                        tn_model,
                        temporal_model,
                        collate,
                        DataLoader,
                        device,
                        torch,
                        mixed_precision,
                    )
                    adv_prediction, adv_probability = predict_pipeline(rf_search, [adversarial_embedding])
                    costs = generated_costs(generated)
                    attack_rows.append(
                        {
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
                            "probability_drop": float(clean_prob_lookup[address] - adv_probability[0]),
                            "success": bool(int(adv_prediction[0]) == 0),
                            "actual_added_tx_count": len(generated),
                            "auxiliary_address_count": costs["auxiliary_address_count"],
                            "total_incoming_value_eth": costs["total_incoming_value"] / 1e18,
                            "total_outgoing_value_eth": costs["total_outgoing_value"] / 1e18,
                            "total_transferred_value_eth": costs["total_transferred_value"] / 1e18,
                            "attack_start_timestamp": generated[0]["attack_start_timestamp"],
                            "first_generated_timestamp": min(timestamps),
                            "last_generated_timestamp": max(timestamps),
                            "attack_time_span_seconds": max(timestamps) - min(timestamps),
                            "clean_tn_nodes": clean_pair["tn"]["number_of_nodes"],
                            "adv_tn_nodes": adversarial_pair["tn"]["number_of_nodes"],
                            "clean_temporal_tsgn_nodes": clean_pair["temporal"]["number_of_nodes"],
                            "adv_temporal_tsgn_nodes": adversarial_pair["temporal"]["number_of_nodes"],
                            "evaluation_success": True,
                        }
                    )
            if index % 25 == 0 or index == len(eligible):
                print(f"  attacked eligible targets: {index}/{len(eligible)}", flush=True)

    attack_frame = pd.DataFrame(attack_rows, columns=ATTACK_COLUMNS)
    attack_frame.to_csv(args.output_dir / "paperstyle_diffpool_attack_results.csv", index=False)
    summary_frame = summarize_attack_rows(
        attack_rows, full_test_phishing, evaluated_phishing, debug_subset
    )
    summary_frame.to_csv(args.output_dir / "paperstyle_diffpool_attack_summary.csv", index=False)

    fingerprint_after = {
        "tn": model_fingerprint(tn_model, torch),
        "temporal": model_fingerprint(temporal_model, torch),
    }
    if fingerprint_after != fingerprint_before:
        raise AssertionError("Frozen DiffPool encoders changed during clean/adversarial inference")

    metadata = {
        "model_id": MODEL_ID,
        "detector_label": DETECTOR_LABEL,
        "scientific_framing": "paper-style Temporal-TSGN DiffPool representation plus RF adapted for behavior attacks",
        "not_exact_original_tsgn": True,
        "transaction_scope": args.transaction_scope,
        "node_feature_transform": args.node_feature_transform,
        "training_uses_only_training_graphs": True,
        "test_used_for_model_selection": False,
        "adversarial_training": False,
        "uses_132_tabular_feature_values": False,
        "graph_cache_schema_version": GRAPH_CACHE_SCHEMA_VERSION,
        "normalization": NORMALIZATION_VERSION,
        "encoder_architecture": {
            "source": END_TO_END_DIFFPOOL_LABEL,
            "branches_trained_separately": ["tn", "temporal_tsgn"],
            "first_pool_clusters": FIRST_POOL_CLUSTERS,
            "second_pool_clusters": SECOND_POOL_CLUSTERS,
            "hidden_channels": HIDDEN_CHANNELS,
            "embedding_dimension_per_branch": EMBEDDING_DIMENSION,
        },
        "rf_pipeline": {
            "pca_dimension": int(pca_dimension),
            "pipeline_order": [
                "pre_pca_scaler",
                "pca",
                "post_pca_scaler",
                "random_forest",
            ],
            "rf_best_params": {
                "n_estimators": int(rf_search.best_params_["classifier__n_estimators"])
            },
            "rf_grid": [20, 50, 100, 200],
            "cv": 10,
            "random_state": 1,
            "class_weight": None,
        },
        "split": {
            "source": split_source,
            "saved_train_address_hash": address_hash(train_addresses),
            "saved_test_address_hash": address_hash(test_addresses),
            "selected_training_address_hash": address_hash(selected_pool),
        },
        "training": {
            "requested_epochs_per_encoder": args.epochs,
            "tn_best_epoch": int(tn_checkpoint["best_epoch"]),
            "tn_best_validation_phishing_f1": float(tn_checkpoint["best_validation_phishing_f1"]),
            "tn_best_validation_macro_f1_at_selected_epoch": float(tn_checkpoint["best_validation_macro_f1"]),
            "temporal_best_epoch": int(temporal_checkpoint["best_epoch"]),
            "temporal_best_validation_phishing_f1": float(temporal_checkpoint["best_validation_phishing_f1"]),
            "temporal_best_validation_macro_f1_at_selected_epoch": float(temporal_checkpoint["best_validation_macro_f1"]),
            "encoder_train_addresses": len(train_branch_addresses),
            "validation_addresses": len(validation_addresses),
            "rf_train_addresses": len(selected_pool),
        },
        "embedding_diagnostics": {
            "train": train_embedding_diagnostics,
            "clean_test": clean_embedding_diagnostics,
        },
        "dense_feasibility": {
            "max_dense_nodes": int(args.max_dense_nodes),
            "excluded_dense_infeasible_addresses": int(len(dense_exclusions)),
            "excluded_dense_infeasible_test_phishing": int(len(dense_excluded_test_phishing)),
        },
        "token_history_coverage": token_coverage,
        "observation_timestamp": observation_timestamp,
        "observation_timestamp_source": observation_source,
        "frozen_fingerprint_before_inference": fingerprint_before,
        "frozen_fingerprint_after_adversarial_inference": fingerprint_after,
        "versions": {
            "torch": torch.__version__,
            "torch_geometric": runtime["torch_geometric"].__version__,
        },
        "debug_subset": bool(debug_subset),
        "unused_tabular_feature_count": len(unused_columns),
    }
    (args.output_dir / "paperstyle_diffpool_model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    write_notes(args.output_dir, metadata, clean_frame)
    write_latex_tables(args.output_dir, clean_frame, summary_frame)
    write_asr_figure(args.output_dir, summary_frame)
    write_ml_comparison_outputs(
        args.comparison_output_dir, args.ml_attack_dir, summary_frame
    )

    print(
        f"Clean accuracy={clean_frame.iloc[0]['accuracy']:.4f}; "
        f"macro-F1={clean_frame.iloc[0]['macro_f1']:.4f}; "
        f"phishing-F1={clean_frame.iloc[0]['phishing_f1']:.4f}"
    )
    if not summary_frame.empty:
        print(
            summary_frame[
                ["operator", "budget", "global_ASR", "conditional_ASR", "eligible_targets"]
            ]
            .head(20)
            .to_string(index=False)
        )
    print("Frozen DiffPool encoder fingerprints remained unchanged after inference.")
    if debug_subset:
        print("WARNING: debug subset active; these are smoke-test results only")


if __name__ == "__main__":
    main()
