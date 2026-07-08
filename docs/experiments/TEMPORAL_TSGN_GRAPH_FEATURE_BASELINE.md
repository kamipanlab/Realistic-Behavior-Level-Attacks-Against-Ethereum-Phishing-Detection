# Adapted Handcrafted Temporal-TSGN attack baseline

`run_tsgn_behavior_attacks.py` reproduces the paper's Handcrafted TN +
Temporal-TSGN branch with the released graph mapping, exact handcrafted
features, PCA dimension, and Random Forest grid. It is adapted to the fixed
clean Section 5.1 split and per-sample attack inference. It is not the
best-performing DiffPool branch reported in Table V.

The fallback still preserves the behavior-attack semantics:

- benign distributions come only from clean benign training accounts;
- transactions are appended after the observation and historical timestamps;
- historical records are never edited, deleted, or reordered;
- attacked TN and Temporal-TSGN graphs are rebuilt before inference;
- the 132 ML feature vector is never supplied to this graph-feature baseline;
- adversarial graphs are never used for training.

Install the graph-mapping dependency declared by the upstream repository:

```bash
python3 -m pip install 'networkx>=2.8,<3'
```

## Smoke test (debug only)

```bash
python3 experiments/run_tsgn_behavior_attacks.py \
  --input_csv dataset_result_132.csv \
  --raw_tx_path . \
  --tsgn_dir ./TSGN \
  --ml_attack_dir experiments/results/behavior_attacks_main \
  --split_dir experiments/results/clean_baselines_132 \
  --output_dir experiments/results/temporal_tsgn_graph_feature_attacks_smoke \
  --comparison_output_dir experiments/results/ml_vs_temporal_tsgn_graph_feature_baseline_smoke \
  --operators value,outgoing \
  --strategy benign_sampling \
  --budgets 5,10 \
  --time_mode append_after_observation \
  --max_targets 20 \
  --max_train_samples 200 \
  --seed 42
```

Outputs produced with either debug cap are marked as debug output and must not
be presented as original TSGN or paper-scale results.

## Full adapted-branch experiment

```bash
python3 experiments/run_tsgn_behavior_attacks.py \
  --input_csv dataset_result_132.csv \
  --raw_tx_path . \
  --tsgn_dir ./TSGN \
  --ml_attack_dir experiments/results/behavior_attacks_main \
  --split_dir experiments/results/clean_baselines_132 \
  --output_dir experiments/results/temporal_tsgn_graph_feature_attacks \
  --comparison_output_dir experiments/results/ml_vs_temporal_tsgn_graph_feature_baseline \
  --operators incoming,outgoing,diversification,value,combined \
  --strategy benign_sampling \
  --budgets 1,2,5,10,20,50,100 \
  --time_mode append_after_observation \
  --seed 42
```

All graph statistics are computed by the released
`classification.character()` function. No scalable approximation is used.
The new versioned cache prefix prevents reuse of features produced by the
former approximate implementation.

See `scientific_equivalence_report.md` and `reproduction_notes.md` at the
repository root before describing this baseline in the paper.
