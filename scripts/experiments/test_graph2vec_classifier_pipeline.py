#!/usr/bin/env python3
# KamiPan Lab 2026
"""Regression check that Graph2Vec preprocessing stays inside CV folds."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_graph2vec_behavior_attacks import build_classifier, predict_pipeline  # noqa: E402


def main():
    rng = np.random.default_rng(42)
    embeddings = rng.normal(size=(40, 8))
    labels = np.asarray([0, 1] * 20, dtype=int)
    args = SimpleNamespace(vector_size=4, max_train_samples=40, seed=42)

    search, dimension = build_classifier(embeddings, labels, args)
    assert dimension == 4
    assert isinstance(search, GridSearchCV)
    assert isinstance(search.estimator, Pipeline)
    assert list(search.estimator.named_steps) == ["pca", "scaler", "classifier"]
    assert set(search.param_grid) == {"classifier__n_estimators"}
    assert search.best_estimator_.named_steps["pca"].n_components == 4

    predictions, probabilities = predict_pipeline(search, embeddings[:5])
    assert predictions.shape == probabilities.shape == (5,)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()

    # A debug corpus of 40 samples leaves 36 samples in each 10-fold CV
    # training partition. PCA must respect that fold-local limit.
    large_args = SimpleNamespace(vector_size=100, max_train_samples=40, seed=42)
    wide_embeddings = rng.normal(size=(40, 128))
    reduced_search, reduced_dimension = build_classifier(
        wide_embeddings, labels, large_args
    )
    assert reduced_dimension == 36
    assert reduced_search.best_estimator_.named_steps["pca"].n_components == 36
    print("Graph2Vec leakage-free classifier pipeline regression check passed")


if __name__ == "__main__":
    main()
