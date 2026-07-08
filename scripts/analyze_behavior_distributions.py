#!/usr/bin/env python3
# KamiPan Lab 2026
# -*- coding: utf-8 -*-

"""
Analyze controllability-related behavior distributions for benign vs phishing addresses.

Input:
  dataset.csv:
      columns: address,label
  etherscan_txlists/
      Etherscan txlist JSON files named <address>.json or <address>*.json

Output:
  per_address_behavior_stats.csv
  label_distribution_summary.csv
  feature_quantile_summary.csv
  top_distribution_gaps.csv
  plots/*.png

Purpose:
  This helps answer:
    - Are phishing incoming behaviors lower or higher than benign?
    - Which important features are controllable vs hard to change?
    - Why some attacks only apply to a subset of phishing addresses?

Run:
  python analyze_behavior_distributions.py \
    --dataset_csv dataset.csv \
    --json_dir etherscan_txlists \
    --out_dir behavior_distribution_out \
    --workers 0
"""

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ZERO_ADDRESS = "0x0000000000000000000000000000000000000000"


def norm_addr(x):
    if x is None:
        return ""
    return str(x).strip().lower()


def safe_int(x, default=0):
    try:
        if x is None or x == "":
            return default
        return int(str(x))
    except Exception:
        return default


def find_json_for_address(json_dir: Path, address: str):
    address = norm_addr(address)
    p = json_dir / f"{address}.json"
    if p.exists():
        return p
    matches = list(json_dir.glob(f"{address}*.json"))
    return matches[0] if matches else None


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        return []
    result = obj.get("result", [])
    return result if isinstance(result, list) else []


def is_successful(tx):
    return str(tx.get("isError", "0")) == "0"


def is_plain_eth_transfer(tx):
    value = safe_int(tx.get("value", "0"))
    gas_used = safe_int(tx.get("gasUsed", "0"))
    return (
        is_successful(tx)
        and norm_addr(tx.get("input", "")) == "0x"
        and norm_addr(tx.get("methodId", "")) in ("0x", "")
        and value > 0
        and 21000 <= gas_used <= 23000
        and norm_addr(tx.get("from", "")) not in ("", ZERO_ADDRESS)
        and norm_addr(tx.get("to", "")) not in ("", ZERO_ADDRESS)
    )


def amount_eth(tx):
    return safe_int(tx.get("value", "0")) / 1e18


def times_of(txs):
    return sorted([safe_int(tx.get("timeStamp", "0")) for tx in txs if safe_int(tx.get("timeStamp", "0")) > 0])


def intervals(ts):
    ts = sorted(ts)
    return [b - a for a, b in zip(ts, ts[1:]) if b > a]


def mean_or0(xs):
    return float(np.mean(xs)) if len(xs) else 0.0


def median_or0(xs):
    return float(np.median(xs)) if len(xs) else 0.0


def min_or0(xs):
    return float(np.min(xs)) if len(xs) else 0.0


def max_or0(xs):
    return float(np.max(xs)) if len(xs) else 0.0


def sum_or0(xs):
    return float(np.sum(xs)) if len(xs) else 0.0


def div(a, b):
    return float(a) / float(b) if b else 0.0


def extract_stats_for_address(address, label, txs):
    address = norm_addr(address)

    related = []
    incoming = []
    outgoing = []

    normal_related = []
    normal_in = []
    normal_out = []

    for tx in txs:
        f = norm_addr(tx.get("from"))
        t = norm_addr(tx.get("to"))

        if f != address and t != address:
            continue

        related.append(tx)

        if is_plain_eth_transfer(tx):
            normal_related.append(tx)
            if t == address:
                normal_in.append(tx)
            if f == address:
                normal_out.append(tx)

        if t == address:
            incoming.append(tx)
        if f == address:
            outgoing.append(tx)

    all_ts = times_of(related)
    in_ts = times_of(normal_in)
    out_ts = times_of(normal_out)

    all_intervals = intervals(all_ts)
    in_intervals = intervals(in_ts)
    out_intervals = intervals(out_ts)

    active_duration_sec = max(all_ts) - min(all_ts) if len(all_ts) >= 2 else 0
    active_days = active_duration_sec / 86400 if active_duration_sec > 0 else 1.0
    active_hours = active_duration_sec / 3600 if active_duration_sec > 0 else 1.0

    in_values = [amount_eth(tx) for tx in normal_in if amount_eth(tx) > 0]
    out_values = [amount_eth(tx) for tx in normal_out if amount_eth(tx) > 0]
    all_values = [amount_eth(tx) for tx in normal_related if amount_eth(tx) > 0]

    unique_in = set(norm_addr(tx.get("from")) for tx in normal_in if norm_addr(tx.get("from")))
    unique_out = set(norm_addr(tx.get("to")) for tx in normal_out if norm_addr(tx.get("to")))

    row = {
        "address": address,
        "label": label,

        # count / structure
        "total_tx": len(related),
        "normal_tx": len(normal_related),
        "incoming_tx": len(normal_in),
        "outgoing_tx": len(normal_out),
        "unique_incoming_addresses": len(unique_in),
        "unique_outgoing_addresses": len(unique_out),

        "incoming_ratio": div(len(normal_in), len(normal_related)),
        "outgoing_ratio": div(len(normal_out), len(normal_related)),
        "unique_incoming_ratio": div(len(unique_in), len(normal_in)),
        "unique_outgoing_ratio": div(len(unique_out), len(normal_out)),

        # time
        "active_duration_sec": active_duration_sec,
        "active_duration_days": active_duration_sec / 86400 if active_duration_sec > 0 else 0.0,

        "tx_per_day": div(len(normal_related), active_days),
        "incoming_tx_per_day": div(len(normal_in), active_days),
        "outgoing_tx_per_day": div(len(normal_out), active_days),

        "tx_per_hour": div(len(normal_related), active_hours),
        "incoming_tx_per_hour": div(len(normal_in), active_hours),
        "outgoing_tx_per_hour": div(len(normal_out), active_hours),

        "avg_incoming_interval_sec": mean_or0(in_intervals),
        "avg_outgoing_interval_sec": mean_or0(out_intervals),
        "avg_all_interval_sec": mean_or0(all_intervals),

        "median_incoming_interval_sec": median_or0(in_intervals),
        "median_outgoing_interval_sec": median_or0(out_intervals),

        "shortest_interval_sec": min_or0(all_intervals),
        "longest_interval_sec": max_or0(all_intervals),
        "shortest_incoming_interval_sec": min_or0(in_intervals),
        "longest_incoming_interval_sec": max_or0(in_intervals),
        "shortest_outgoing_interval_sec": min_or0(out_intervals),
        "longest_outgoing_interval_sec": max_or0(out_intervals),

        # value
        "total_received_eth": sum_or0(in_values),
        "total_sent_eth": sum_or0(out_values),
        "total_transferred_eth": sum_or0(all_values),

        "avg_received_eth": mean_or0(in_values),
        "avg_sent_eth": mean_or0(out_values),
        "avg_transferred_eth": mean_or0(all_values),

        "min_received_eth": min_or0(in_values),
        "min_sent_eth": min_or0(out_values),
        "max_received_eth": max_or0(in_values),
        "max_sent_eth": max_or0(out_values),

        "amount_in_per_day": div(sum_or0(in_values), active_days),
        "amount_out_per_day": div(sum_or0(out_values), active_days),

        "received_sent_ratio": div(sum_or0(in_values), sum_or0(out_values)),
        "sent_received_ratio": div(sum_or0(out_values), sum_or0(in_values)),
    }

    # log versions for skewed features
    for k in [
        "total_tx", "normal_tx", "incoming_tx", "outgoing_tx",
        "unique_incoming_addresses", "unique_outgoing_addresses",
        "active_duration_sec", "active_duration_days",
        "tx_per_day", "incoming_tx_per_day", "outgoing_tx_per_day",
        "avg_incoming_interval_sec", "avg_outgoing_interval_sec",
        "shortest_interval_sec", "longest_interval_sec",
        "total_received_eth", "total_sent_eth",
        "avg_received_eth", "avg_sent_eth",
        "max_received_eth", "max_sent_eth",
        "amount_in_per_day", "amount_out_per_day"
    ]:
        row["log1p_" + k] = math.log1p(max(0.0, row[k]))

    return row


def worker_task(args):
    address, label, json_dir = args
    json_dir = Path(json_dir)
    p = find_json_for_address(json_dir, address)

    if p is None:
        return None, {
            "address": address,
            "label": label,
            "reason": "json_missing",
            "json_path": "",
        }

    try:
        txs = load_json(p)
    except Exception as e:
        return None, {
            "address": address,
            "label": label,
            "reason": "json_load_error",
            "json_path": str(p),
            "detail": repr(e),
        }

    if len(txs) == 0:
        return None, {
            "address": address,
            "label": label,
            "reason": "empty_result",
            "json_path": str(p),
        }

    row = extract_stats_for_address(address, label, txs)
    row["json_path"] = str(p)
    return row, None


def quantile_summary(stats_df, features):
    rows = []
    for feat in features:
        for label in ["benign", "phishing"]:
            s = pd.to_numeric(stats_df.loc[stats_df["label"] == label, feat], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if len(s) == 0:
                continue
            rows.append({
                "feature": feat,
                "label": label,
                "count": len(s),
                "mean": s.mean(),
                "std": s.std(),
                "min": s.min(),
                "p10": s.quantile(0.10),
                "p25": s.quantile(0.25),
                "median": s.quantile(0.50),
                "p75": s.quantile(0.75),
                "p90": s.quantile(0.90),
                "p95": s.quantile(0.95),
                "max": s.max(),
            })
    return pd.DataFrame(rows)


def distribution_gaps(summary_df):
    rows = []
    for feat in summary_df["feature"].unique():
        b = summary_df[(summary_df["feature"] == feat) & (summary_df["label"] == "benign")]
        p = summary_df[(summary_df["feature"] == feat) & (summary_df["label"] == "phishing")]
        if len(b) == 0 or len(p) == 0:
            continue
        b = b.iloc[0]
        p = p.iloc[0]

        rows.append({
            "feature": feat,
            "benign_median": b["median"],
            "phishing_median": p["median"],
            "median_diff_phishing_minus_benign": p["median"] - b["median"],
            "median_ratio_phishing_over_benign": div(p["median"], b["median"]),
            "benign_p75": b["p75"],
            "phishing_p75": p["p75"],
            "benign_p90": b["p90"],
            "phishing_p90": p["p90"],
        })
    out = pd.DataFrame(rows)
    if len(out):
        out["abs_log_median_ratio"] = np.log1p(np.abs(out["median_ratio_phishing_over_benign"].replace([np.inf, -np.inf], np.nan).fillna(0)))
        out = out.sort_values("abs_log_median_ratio", ascending=False)
    return out


def plot_features(stats_df, features, out_dir):
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    for feat in features:
        plt.figure(figsize=(8, 5))

        b = pd.to_numeric(stats_df.loc[stats_df["label"] == "benign", feat], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        p = pd.to_numeric(stats_df.loc[stats_df["label"] == "phishing", feat], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()

        # Use log1p for plotting raw skewed features.
        b_plot = np.log1p(np.maximum(b.values, 0))
        p_plot = np.log1p(np.maximum(p.values, 0))

        plt.hist(b_plot, bins=60, alpha=0.5, label="benign")
        plt.hist(p_plot, bins=60, alpha=0.5, label="phishing")
        plt.xlabel("log1p(" + feat + ")")
        plt.ylabel("count")
        plt.title(feat)
        plt.legend()
        plt.tight_layout()

        safe_name = feat.replace("/", "_").replace(" ", "_")
        plt.savefig(plot_dir / f"{safe_name}.png", dpi=180)
        plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_csv", required=True)
    parser.add_argument("--json_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--workers", type=int, default=0, help="0 = all CPU cores")
    parser.add_argument("--progress_every", type=int, default=500)
    args = parser.parse_args()

    dataset_csv = Path(args.dataset_csv)
    json_dir = Path(args.json_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(dataset_csv)
    if "address" not in df.columns or "label" not in df.columns:
        raise ValueError("dataset_csv must contain address,label")

    df = df.copy()
    df["address"] = df["address"].map(norm_addr)
    df["label"] = df["label"].astype(str).str.lower().str.strip()

    tasks = [(row["address"], row["label"], str(json_dir)) for _, row in df.iterrows()]

    workers = args.workers
    if workers == 0:
        workers = os.cpu_count() or 1
    workers = max(1, workers)

    print("=== Behavior distribution analysis ===")
    print(f"dataset rows: {len(df)}")
    print(f"workers: {workers}")

    rows = []
    skipped = []

    if workers == 1:
        for i, task in enumerate(tasks, start=1):
            row, skip = worker_task(task)
            if row is not None:
                rows.append(row)
            if skip is not None:
                skipped.append(skip)
            if args.progress_every > 0 and i % args.progress_every == 0:
                print(f"processed {i}/{len(tasks)}")
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(worker_task, task) for task in tasks]
            for i, fut in enumerate(as_completed(futures), start=1):
                try:
                    row, skip = fut.result()
                    if row is not None:
                        rows.append(row)
                    if skip is not None:
                        skipped.append(skip)
                except Exception as e:
                    skipped.append({"address": "", "label": "", "reason": "worker_exception", "detail": repr(e)})

                if args.progress_every > 0 and i % args.progress_every == 0:
                    print(f"processed {i}/{len(tasks)}")

    stats_df = pd.DataFrame(rows)
    skipped_df = pd.DataFrame(skipped)

    stats_path = out_dir / "per_address_behavior_stats.csv"
    skipped_path = out_dir / "skipped_behavior_stats.csv"

    stats_df.to_csv(stats_path, index=False)
    skipped_df.to_csv(skipped_path, index=False)

    # Main features to inspect, aligned with your top importance features.
    focus_features = [
        "incoming_tx",
        "unique_incoming_addresses",
        "unique_incoming_ratio",
        "incoming_tx_per_day",
        "incoming_tx_per_hour",
        "avg_incoming_interval_sec",
        "median_incoming_interval_sec",
        "active_duration_days",
        "tx_per_day",
        "shortest_interval_sec",
        "longest_interval_sec",
        "outgoing_tx",
        "unique_outgoing_addresses",
        "outgoing_tx_per_day",
        "avg_outgoing_interval_sec",
        "total_received_eth",
        "total_sent_eth",
        "avg_received_eth",
        "avg_sent_eth",
        "min_received_eth",
        "min_sent_eth",
        "max_received_eth",
        "max_sent_eth",
        "amount_in_per_day",
        "amount_out_per_day",
    ]

    available_focus = [f for f in focus_features if f in stats_df.columns]

    summary_df = quantile_summary(stats_df, available_focus)
    summary_df.to_csv(out_dir / "feature_quantile_summary.csv", index=False)

    gap_df = distribution_gaps(summary_df)
    gap_df.to_csv(out_dir / "top_distribution_gaps.csv", index=False)

    label_summary = stats_df["label"].value_counts().reset_index()
    label_summary.columns = ["label", "count"]
    label_summary.to_csv(out_dir / "label_distribution_summary.csv", index=False)

    plot_features(stats_df, available_focus, out_dir)

    print("=== Done ===")
    print(f"valid rows: {len(stats_df)}")
    print(f"skipped rows: {len(skipped_df)}")
    print("")
    print("label counts:")
    print(stats_df["label"].value_counts().to_string())
    print("")
    print("Top distribution gaps:")
    if len(gap_df):
        print(gap_df.head(20).to_string(index=False))
    print("")
    print(f"stats: {stats_path}")
    print(f"summary: {out_dir / 'feature_quantile_summary.csv'}")
    print(f"gaps: {out_dir / 'top_distribution_gaps.csv'}")
    print(f"plots: {out_dir / 'plots'}")


if __name__ == "__main__":
    main()
