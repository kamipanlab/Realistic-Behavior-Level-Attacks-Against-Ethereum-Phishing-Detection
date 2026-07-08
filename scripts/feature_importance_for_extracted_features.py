#!/usr/bin/env python3
# KamiPan Lab 2026
# -*- coding: utf-8 -*-

"""
Feature importance for the CSV produced by extract_features.py.

Your extract_features.py writes rows like:
    address, label/category, feature1, feature2, ...

It may or may not contain a header row.
This script supports both cases.

It trains XGBoost and LightGBM on the original extracted feature CSV and outputs:
  - clean_results.csv
  - xgboost_feature_importance.csv
  - lightgbm_feature_importance.csv
  - average_feature_importance.csv
  - top_features.txt

Usage:
  python feature_importance_for_extracted_features.py \
    --feature_csv dataset_result.csv \
    --out_dir importance_out \
    --test_size 0.25 \
    --seed 42

If your CSV has no header:
  python feature_importance_for_extracted_features.py \
    --feature_csv dataset_result.csv \
    --out_dir importance_out \
    --no_header
"""

import argparse
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


def norm_addr(x):
    return str(x).strip().lower()


def normalize_label(x):
    s = str(x).strip().lower()
    if s in ("benign", "0"):
        return "benign"
    if s in ("phishing", "1", "malicious"):
        return "phishing"
    # duplicated header row or dirty row
    if s in ("category", "label", "", "nan", "none"):
        return None
    return None


def load_feature_csv(path, no_header=False):
    path = Path(path)

    if no_header:
        df = pd.read_csv(path, header=None)
        ncols = df.shape[1]
        if ncols < 3:
            raise ValueError("Feature CSV must have at least address,label,one_feature")
        df.columns = ["address", "category"] + [f"f{i}" for i in range(1, ncols - 1)]
    else:
        df = pd.read_csv(path)

        # If header was not recognized and columns look like actual data, fallback.
        cols_lower = [str(c).strip().lower() for c in df.columns]
        if "address" not in cols_lower and not any(c in cols_lower for c in ["category", "label"]):
            df = pd.read_csv(path, header=None)
            ncols = df.shape[1]
            df.columns = ["address", "category"] + [f"f{i}" for i in range(1, ncols - 1)]
        else:
            # normalize possible column names
            rename = {}
            for c in df.columns:
                lc = str(c).strip().lower()
                if lc == "address":
                    rename[c] = "address"
                elif lc in ("category", "label"):
                    rename[c] = "category"
            df = df.rename(columns=rename)

            if "address" not in df.columns or "category" not in df.columns:
                raise ValueError("CSV must contain address and category/label columns, or use --no_header")

    df = df.copy()
    df["address"] = df["address"].map(norm_addr)
    df["category"] = df["category"].map(normalize_label)

    # remove duplicated header rows / dirty rows
    df = df[df["category"].isin(["benign", "phishing"])].copy()
    df = df[~df["address"].isin(["address", "", "nan", "none"])].copy()

    df = df.drop_duplicates(subset=["address"], keep="first").reset_index(drop=True)

    return df


def get_feature_cols(df):
    return [c for c in df.columns if c not in ("address", "category", "label")]


def clean_numeric(df, feature_cols):
    out = df.copy()
    for c in feature_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out[feature_cols] = out[feature_cols].replace([np.inf, -np.inf], np.nan)
    return out


def preprocess(train_df, test_df, feature_cols):
    train = clean_numeric(train_df, feature_cols)
    test = clean_numeric(test_df, feature_cols)

    medians = train[feature_cols].median(numeric_only=True).fillna(0)

    X_train = train[feature_cols].fillna(medians).astype(float)
    X_test = test[feature_cols].fillna(medians).astype(float)

    return X_train, X_test, medians


def y(df):
    return df["category"].map({"benign": 0, "phishing": 1}).astype(int).values


def make_models(seed):
    return {
        "XGBoost": XGBClassifier(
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
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        ),
    }


def metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0
    )
    mp, mr, mf1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    return {
        "accuracy": acc,
        "phishing_precision": p,
        "phishing_recall": r,
        "phishing_f1": f1,
        "macro_precision": mp,
        "macro_recall": mr,
        "macro_f1": mf1,
    }


def save_importance(model_name, model, feature_cols, out_dir):
    raw = np.asarray(model.feature_importances_, dtype=float)

    if raw.sum() > 0:
        norm = raw / raw.sum()
    else:
        norm = raw

    imp = pd.DataFrame({
        "feature": feature_cols,
        "importance_raw": raw,
        "importance_norm": norm,
    }).sort_values("importance_raw", ascending=False)

    path = out_dir / f"{model_name.lower()}_feature_importance.csv"
    imp.to_csv(path, index=False)
    return imp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature_csv", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--test_size", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_header", action="store_true", help="Use this if extract_features.py output has no header")
    parser.add_argument("--top_k", type=int, default=30)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_feature_csv(args.feature_csv, no_header=args.no_header)
    feature_cols = get_feature_cols(df)

    if len(feature_cols) == 0:
        raise ValueError(
            "No feature columns found. Your file may be only address,label; "
            "use the result CSV generated by extract_features.py."
        )

    print("=== Data ===")
    print(f"rows: {len(df)}")
    print(df["category"].value_counts().to_string())
    print(f"features: {len(feature_cols)}")

    train_df, test_df = train_test_split(
        df,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=df["category"]
    )

    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    X_train, X_test, _ = preprocess(train_df, test_df, feature_cols)
    y_train = y(train_df)
    y_test = y(test_df)

    results = []
    all_importances = []

    for model_name, model in make_models(args.seed).items():
        print(f"\n=== Training {model_name} ===")
        model.fit(X_train, y_train)
        pred = model.predict(X_test)

        m = {"model": model_name, "train_size": len(train_df), "test_size": len(test_df), "num_features": len(feature_cols)}
        m.update(metrics(y_test, pred))
        results.append(m)

        print(classification_report(y_test, pred, target_names=["benign", "phishing"], zero_division=0))
        print("Confusion matrix:")
        print(confusion_matrix(y_test, pred))

        imp = save_importance(model_name, model, feature_cols, out_dir)
        imp = imp.rename(columns={
            "importance_raw": f"{model_name}_importance_raw",
            "importance_norm": f"{model_name}_importance_norm",
        })
        all_importances.append(imp[["feature", f"{model_name}_importance_raw", f"{model_name}_importance_norm"]])

    results_df = pd.DataFrame(results)
    results_df.to_csv(out_dir / "clean_results.csv", index=False)

    avg = all_importances[0]
    for other in all_importances[1:]:
        avg = avg.merge(other, on="feature", how="outer")

    norm_cols = [c for c in avg.columns if c.endswith("_importance_norm")]
    raw_cols = [c for c in avg.columns if c.endswith("_importance_raw")]

    avg[norm_cols + raw_cols] = avg[norm_cols + raw_cols].fillna(0)
    avg["average_importance_norm"] = avg[norm_cols].mean(axis=1)
    avg["average_importance_rank"] = avg["average_importance_norm"].rank(ascending=False, method="min").astype(int)
    avg = avg.sort_values("average_importance_norm", ascending=False)

    avg.to_csv(out_dir / "average_feature_importance.csv", index=False)

    top = avg.head(args.top_k)

    with open(out_dir / "top_features.txt", "w", encoding="utf-8") as f:
        f.write("Top features by average normalized importance\\n")
        f.write("=" * 60 + "\\n")
        for i, row in top.iterrows():
            f.write(f"{int(row['average_importance_rank']):02d}. {row['feature']}\\t{row['average_importance_norm']:.6f}\\n")

    print("\n=== Clean results ===")
    print(results_df.to_string(index=False))

    print(f"\n=== Top {args.top_k} features ===")
    print(top[["average_importance_rank", "feature", "average_importance_norm"]].to_string(index=False))

    print(f"\nSaved to: {out_dir}")


if __name__ == "__main__":
    main()
