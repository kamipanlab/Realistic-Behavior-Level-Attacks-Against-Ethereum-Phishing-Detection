#!/usr/bin/env python3
# KamiPan Lab 2026
"""Run paper-style Temporal-TSGN representation baselines under behavior attacks.

This script is intentionally a thin, conservative entry point.  It does not
introduce a new detector implementation when an audited implementation already
exists in this repository.  Instead, it dispatches to the closest paper-style
branches:

* graph2vec: TN Graph2Vec + Temporal-TSGN Graph2Vec -> concat -> PCA ->
  StandardScaler -> RandomForest GridSearchCV -> frozen clean/adversarial
  inference.
* handcrafted: exact released classification.character() features from TN and
  Temporal-TSGN -> StandardScaler -> RandomForest GridSearchCV -> append-only
  attack evaluation.

The default is graph2vec because it is a true graph representation learning
branch and already supports an inductive, leakage-free adversarial protocol.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


GRAPH2VEC_FORWARD_ARGS = {
    "input_csv",
    "raw_tx_path",
    "tsgn_dir",
    "ml_attack_dir",
    "split_dir",
    "output_dir",
    "comparison_output_dir",
    "operators",
    "strategy",
    "budgets",
    "time_mode",
    "combined_allocation",
    "max_aux_addresses",
    "transaction_scope",
    "seed",
    "max_targets",
    "max_train_samples",
    "wl_height",
    "vector_size",
    "doc2vec_epochs",
    "doc2vec_workers",
    "doc2vec_min_count",
    "doc2vec_window",
    "doc2vec_alpha",
    "doc2vec_min_alpha",
    "doc2vec_sample",
    "inference_epochs",
    "inference_alpha",
    "inference_min_alpha",
    "observation_timestamp",
}


HANDCRAFTED_FORWARD_ARGS = {
    "input_csv",
    "raw_tx_path",
    "tsgn_dir",
    "ml_attack_dir",
    "split_dir",
    "output_dir",
    "comparison_output_dir",
    "operators",
    "strategy",
    "budgets",
    "time_mode",
    "combined_allocation",
    "max_aux_addresses",
    "seed",
    "max_targets",
    "max_train_samples",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--representation",
        choices=("graph2vec", "handcrafted"),
        default="graph2vec",
        help=(
            "Paper-style TSGN representation branch. graph2vec is the default "
            "true graph representation learning baseline; handcrafted uses the "
            "released ten graph statistics per graph."
        ),
    )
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
        choices=("benign_sampling", "topology_aware_benign_sampling"),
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
        choices=("normal", "normal_internal", "normal_internal_token"),
        default="normal_internal_token",
        help=(
            "Forwarded to the Graph2Vec branch. The handcrafted branch in this "
            "repository currently follows the released normal-transaction adapter."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_targets", type=int)
    parser.add_argument("--max_train_samples", type=int)
    parser.add_argument(
        "--allow_incomplete_token_data",
        action="store_true",
        help="Forwarded to Graph2Vec for capped smoke tests only.",
    )
    parser.add_argument("--wl_height", type=int, default=2)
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
    parser.add_argument("--observation_timestamp", type=int)
    parser.add_argument("--force_retrain", action="store_true")
    parser.add_argument("--force_recompute_features", action="store_true")
    parser.add_argument("--save_graph_inputs", action="store_true")
    return parser.parse_args()


def append_forward_argument(argv: list[str], name: str, value) -> None:
    if value is None:
        return
    option = "--" + name
    if isinstance(value, bool):
        if value:
            argv.append(option)
        return
    argv.extend([option, str(value)])


def write_dispatch_note(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    note = {
        "detector_family": "Paper-style Temporal-TSGN representation baseline",
        "representation": args.representation,
        "scientific_framing": (
            "The detector follows the paper-style representation-plus-RandomForest "
            "protocol where available, while adapting the evaluation protocol for "
            "fixed train/test splits and append-only adversarial inference."
        ),
        "not_claimed": [
            "exact reproduction of the original TSGN paper",
            "headline DiffPool TSGN result",
            "training on adversarial examples",
        ],
    }
    if args.representation == "graph2vec":
        note["pipeline"] = (
            "TN Graph2Vec and Temporal-TSGN Graph2Vec are trained only on "
            "training graphs; frozen embeddings are inferred for clean and "
            "adversarial test graphs; concatenated embeddings are passed through "
            "PCA, StandardScaler and RandomForest GridSearchCV."
        )
        note["transaction_scope"] = args.transaction_scope
    else:
        note["pipeline"] = (
            "Exact released handcrafted graph statistics are computed for TN and "
            "Temporal-TSGN and classified with the released RandomForest grid."
        )
        note["transaction_scope"] = "released normal-transaction adapter"
    (args.output_dir / "paperstyle_tsgn_dispatch_note.json").write_text(
        json.dumps(note, indent=2), encoding="utf-8"
    )


def run_graph2vec(args: argparse.Namespace) -> None:
    if args.representation == "graph2vec" and args.strategy not in (
        "benign_sampling",
        "topology_aware_benign_sampling",
    ):
        raise ValueError("Unsupported Graph2Vec strategy")
    argv = [str(SCRIPT_DIR / "run_graph2vec_behavior_attacks.py")]
    for name in sorted(GRAPH2VEC_FORWARD_ARGS):
        append_forward_argument(argv, name, getattr(args, name))
    append_forward_argument(argv, "allow_incomplete_token_data", args.allow_incomplete_token_data)
    sys.argv = argv
    from run_graph2vec_behavior_attacks import main as graph2vec_main

    graph2vec_main()


def run_handcrafted(args: argparse.Namespace) -> None:
    if args.strategy != "benign_sampling":
        raise ValueError(
            "The handcrafted released-branch adapter only supports benign_sampling"
        )
    argv = [str(SCRIPT_DIR / "run_tsgn_behavior_attacks.py")]
    for name in sorted(HANDCRAFTED_FORWARD_ARGS):
        append_forward_argument(argv, name, getattr(args, name))
    append_forward_argument(argv, "force_retrain", args.force_retrain)
    append_forward_argument(argv, "force_recompute_features", args.force_recompute_features)
    append_forward_argument(argv, "save_graph_inputs", args.save_graph_inputs)
    sys.argv = argv
    from run_tsgn_behavior_attacks import main as handcrafted_main

    handcrafted_main()


def main() -> None:
    args = parse_args()
    write_dispatch_note(args)
    if args.representation == "graph2vec":
        run_graph2vec(args)
    elif args.representation == "handcrafted":
        run_handcrafted(args)
    else:  # pragma: no cover - argparse prevents this.
        raise AssertionError(f"Unhandled representation: {args.representation}")


if __name__ == "__main__":
    main()
