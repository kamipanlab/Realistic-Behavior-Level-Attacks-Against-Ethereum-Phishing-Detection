#!/usr/bin/env python3
# KamiPan Lab 2026
# -*- coding: utf-8 -*-

"""
SHAP analysis for extracted Ethereum address features.

Input:
  dataset_result.csv or any *_result.csv produced by extract_features.py

Output:
  clean_results.csv
  shap_global_xgboost.csv
  shap_global_lightgbm.csv
  shap_by_label_xgboost.csv
  shap_by_label_lightgbm.csv
  shap_direction_xgboost.csv
  shap_direction_lightgbm.csv
  plots/

Install if needed:
  pip install shap matplotlib xgboost lightgbm scikit-learn pandas numpy

Usage:
  python shap_analysis_for_extracted_features.py \
    --feature_csv dataset_result.csv \
    --out_dir shap_out \
    --test_size 0.25 \
    --seed 42

If your feature CSV has no header:
  python shap_analysis_for_extracted_features.py \
    --feature_csv dataset_result.csv \
    --out_dir shap_out \
    --no_header
"""

import argparse
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

import shap


def norm_addr(x):
    return str(x).strip().lower()


def normalize_label(x):
    s = str(x).strip().lower()
    if s in ("benign", "0"):
        return "benign"
    if s in ("phishing", "1", "malicious"):
        return "phishing"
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
        cols_lower = [str(c).strip().lower() for c in df.columns]

        # Fallback for no-header CSV.
        if "address" not in cols_lower and not any(c in cols_lower for c in ["category", "label"]):
            df = pd.read_csv(path, header=None)
            ncols = df.shape[1]
            df.columns = ["address", "category"] + [f"f{i}" for i in range(1, ncols - 1)]
        else:
            rename = {}
            used_label = False
            for c in df.columns:
                lc = str(c).strip().lower()
                if lc == "address":
                    rename[c] = "address"
                elif lc in ("category", "label") and not used_label:
                    rename[c] = "category"
                    used_label = True
            df = df.rename(columns=rename)

            if "address" not in df.columns or "category" not in df.columns:
                raise ValueError("CSV must contain address and category/label columns, or use --no_header")

    df = df.copy()
    df["address"] = df["address"].map(norm_addr)
    df["category"] = df["category"].map(normalize_label)

    # Remove duplicated header / dirty rows.
    df = df[df["category"].isin(["benign", "phishing"])].copy()
    df = df[~df["address"].isin(["address", "", "nan", "none"])].copy()

    df = df.drop_duplicates(subset=["address"], keep="first").reset_index(drop=True)
    return df


def feature_cols(df):
    return [c for c in df.columns if c not in ("address", "category", "label")]


def clean_numeric(df, cols):
    out = df.copy()
    for c in cols:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out[cols] = out[cols].replace([np.inf, -np.inf], np.nan)
    return out


def fit_transform(train_df, test_df, cols):
    train = clean_numeric(train_df, cols)
    test = clean_numeric(test_df, cols)

    medians = train[cols].median(numeric_only=True).fillna(0)
    X_train = train[cols].fillna(medians).astype(float)
    X_test = test[cols].fillna(medians).astype(float)

    return X_train, X_test, medians


def y(df):
    return df["category"].map({"benign": 0, "phishing": 1}).astype(int).values


def make_models(seed):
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
        ),
        "lightgbm": LGBMClassifier(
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
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", pos_label=1, zero_division=0)
    mp, mr, mf1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {
        "accuracy": acc,
        "phishing_precision": p,
        "phishing_recall": r,
        "phishing_f1": f1,
        "macro_precision": mp,
        "macro_recall": mr,
        "macro_f1": mf1,
    }


def get_shap_values(model, X):
    """
    Returns SHAP values for positive class/phishing as numpy array [n_samples, n_features].
    Handles different SHAP return formats.
    """
    explainer = shap.TreeExplainer(model)
    vals = explainer.shap_values(X)

    # Old SHAP for binary classification can return list [class0, class1].
    if isinstance(vals, list):
        if len(vals) == 2:
            vals = vals[1]
        else:
            vals = vals[0]

    # New SHAP can return Explanation object.
    if hasattr(vals, "values"):
        vals = vals.values

    vals = np.asarray(vals)

    # Some versions return shape [n, features, classes].
    if vals.ndim == 3:
        vals = vals[:, :, 1]

    return vals


def save_shap_outputs(model_name, model, X_test, test_df, y_test, out_dir, top_k=30):
    print(f"Computing SHAP for {model_name}...")

    shap_values = get_shap_values(model, X_test)
    cols = list(X_test.columns)

    abs_mean = np.abs(shap_values).mean(axis=0)
    mean_signed = shap_values.mean(axis=0)

    global_df = pd.DataFrame({
        "feature": cols,
        "mean_abs_shap": abs_mean,
        "mean_signed_shap": mean_signed,
    }).sort_values("mean_abs_shap", ascending=False)

    global_df["rank"] = np.arange(1, len(global_df) + 1)
    global_df.to_csv(out_dir / f"shap_global_{model_name}.csv", index=False)

    # SHAP by true label.
    label_rows = []
    labels = test_df["category"].values
    for label in ["benign", "phishing"]:
        mask = labels == label
        if mask.sum() == 0:
            continue
        label_abs = np.abs(shap_values[mask]).mean(axis=0)
        label_signed = shap_values[mask].mean(axis=0)
        for feat, a, s in zip(cols, label_abs, label_signed):
            label_rows.append({
                "label": label,
                "feature": feat,
                "mean_abs_shap": a,
                "mean_signed_shap": s,
            })
    by_label_df = pd.DataFrame(label_rows).sort_values(["label", "mean_abs_shap"], ascending=[True, False])
    by_label_df.to_csv(out_dir / f"shap_by_label_{model_name}.csv", index=False)

    # Direction analysis:
    # Correlation between feature value and SHAP value.
    # Positive correlation means higher feature value tends to push toward phishing.
    direction_rows = []
    X_np = X_test.values
    for j, feat in enumerate(cols):
        x = X_np[:, j]
        sv = shap_values[:, j]
        if np.std(x) <= 1e-12 or np.std(sv) <= 1e-12:
            corr = 0.0
        else:
            corr = float(np.corrcoef(x, sv)[0, 1])

        direction_rows.append({
            "feature": feat,
            "mean_abs_shap": abs_mean[j],
            "mean_signed_shap": mean_signed[j],
            "feature_shap_corr": corr,
            "higher_value_pushes": "phishing" if corr > 0 else ("benign" if corr < 0 else "neutral"),
        })

    direction_df = pd.DataFrame(direction_rows).sort_values("mean_abs_shap", ascending=False)
    direction_df.to_csv(out_dir / f"shap_direction_{model_name}.csv", index=False)

    plot_dir = out_dir / "plots"
    plot_dir.mkdir(exist_ok=True)

    # Bar plot
    plt.figure()
    shap.summary_plot(shap_values, X_test, plot_type="bar", max_display=top_k, show=False)
    plt.tight_layout()
    plt.savefig(plot_dir / f"shap_bar_{model_name}.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Beeswarm summary plot
    plt.figure()
    shap.summary_plot(shap_values, X_test, max_display=top_k, show=False)
    plt.tight_layout()
    plt.savefig(plot_dir / f"shap_summary_{model_name}.png", dpi=200, bbox_inches="tight")
    plt.close()

    return global_df, by_label_df, direction_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature_csv", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--test_size", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_header", action="store_true")
    parser.add_argument("--top_k", type=int, default=30)
    parser.add_argument("--sample_for_shap", type=int, default=0,
                        help="If >0, randomly sample this many test rows for SHAP to speed up")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_feature_csv(args.feature_csv, no_header=args.no_header)
    cols = feature_cols(df)

    if len(cols) == 0:
        raise ValueError("No feature columns found. Use the feature CSV generated by extract_features.py.")

    print("=== Data ===")
    print(f"rows: {len(df)}")
    print(df["category"].value_counts().to_string())
    print(f"features: {len(cols)}")

    train_df, test_df = train_test_split(
        df,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=df["category"]
    )

    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    X_train, X_test, medians = fit_transform(train_df, test_df, cols)
    y_train = y(train_df)
    y_test = y(test_df)

    if args.sample_for_shap and args.sample_for_shap > 0 and args.sample_for_shap < len(X_test):
        sample_idx = X_test.sample(n=args.sample_for_shap, random_state=args.seed).index
        X_shap = X_test.loc[sample_idx].copy()
        test_shap_df = test_df.loc[sample_idx].copy()
        y_shap = y_test[list(sample_idx)]
    else:
        X_shap = X_test
        test_shap_df = test_df
        y_shap = y_test

    print(f"SHAP rows: {len(X_shap)}")

    results = []
    combined_top = []

    for model_name, model in make_models(args.seed).items():
        print(f"\n=== Training {model_name} ===")
        model.fit(X_train, y_train)

        pred = model.predict(X_test)
        m = {
            "model": model_name,
            "train_size": len(train_df),
            "test_size": len(test_df),
            "num_features": len(cols),
        }
        m.update(metrics(y_test, pred))
        results.append(m)

        print(classification_report(y_test, pred, target_names=["benign", "phishing"], zero_division=0))
        print("Confusion matrix:")
        print(confusion_matrix(y_test, pred))

        global_df, by_label_df, direction_df = save_shap_outputs(
            model_name=model_name,
            model=model,
            X_test=X_shap,
            test_df=test_shap_df,
            y_test=y_shap,
            out_dir=out_dir,
            top_k=args.top_k,
        )

        top = direction_df.head(args.top_k).copy()
        top["model"] = model_name
        combined_top.append(top)

    results_df = pd.DataFrame(results)
    results_df.to_csv(out_dir / "clean_results.csv", index=False)

    if combined_top:
        combined_df = pd.concat(combined_top, ignore_index=True)
        combined_df.to_csv(out_dir / "shap_top_combined.csv", index=False)

    print("\n=== Clean results ===")
    print(results_df.to_string(index=False))

    print("\n=== Top combined SHAP features ===")
    if combined_top:
        print(pd.concat(combined_top, ignore_index=True)[
            ["model", "feature", "mean_abs_shap", "feature_shap_corr", "higher_value_pushes"]
        ].head(args.top_k * 2).to_string(index=False))

    print(f"\nSaved to: {out_dir}")


if __name__ == "__main__":
    main()
