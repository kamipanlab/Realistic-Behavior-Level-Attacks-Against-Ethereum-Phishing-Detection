# Temporal-TSGN graph-baseline preflight audit

This audit was produced before the next full Graph2Vec/DiffPool run.

## Key fixes

- DiffPool no longer enables early stopping by default. The released
  `TSGN/TSGN-master/Diffpool/Diffpool.py` trains with
  `for epoch in range(1, args.epochs + 1)`, so the default behavior is now to
  run the full requested `--epochs` count while still saving the best
  validation checkpoint. Early stopping is available only when a positive
  `--patience` is explicitly supplied.
- DiffPool metadata and reproduction notes now correctly report
  `normal_internal_token` as including internal ETH transactions and token
  transfer records.

## Paper/released-code equivalence check

| Component | Released/paper evidence | Current implementation | Status |
|---|---|---|---|
| DiffPool epoch loop | Released `Diffpool.py` default `--epochs 100`; loop runs through requested epochs and does not early-stop. | Default `--patience 0`, so training runs all requested epochs; best checkpoint is selected by validation macro-F1, not test. | Evaluation-safe adaptation; closer to released training loop. |
| TN graph construction | `Module.read_Tgraph(... multiple=False)` creates a `networkx.DiGraph`; repeated directed edges overwrite earlier edge attributes. | `build_tn_graph()` uses `nx.DiGraph` and preserves released overwrite semantics. | Equivalent for graph construction. |
| Temporal-TSGN | `Module.TTSGN()` builds a line graph and removes time-reversed edges; `SGN.py` then adds self-loops for isolated transaction nodes. | `build_temporal_tsgn()` calls `Module.TTSGN(... conversion=False)` and restores isolated-node self-loops before relabelling. | Equivalent for released star-form Temporal-TSGN mapping. |
| Graph2Vec WL extraction | Released `Graph2vec.py` uses degree labels, WL recursion, DBOW Doc2Vec with vector size 1024, window 0, min_count 5, epochs 1000. | Graph2Vec script uses the same WL/Doc2Vec family and defaults; it is inductive, fitting Doc2Vec only on training graphs and using frozen `infer_vector()` for test/adversarial graphs. | Deliberate leakage-prevention adaptation. |
| Classifier after Graph2Vec | Released `classification.py` uses `StandardScaler` and RandomForest GridSearch over `n_estimators=[20,50,100,200]`, `cv=10`, `random_state=1`. | Pipeline uses PCA, StandardScaler, and RandomForest GridSearch over the same RF grid. PCA/scaler are inside CV to avoid fold leakage. | Evaluation-safe adaptation. |
| Transaction scope | Paper describes a homogeneous transaction network containing ETH and token transfers; released raw token preprocessing code is not provided. | Default scope is `normal_internal_token`: normal ETH, internal ETH, ERC20, ERC721, and ERC1155 histories normalized to `from,to,value,timestamp`. | Closest auditable reimplementation; raw token-normalization policy must be disclosed. |

## Current local token-data gate

The current local token download is not complete. The scripts intentionally fail
for formal `normal_internal_token` runs unless token files are complete. Use
`--allow_incomplete_token_data` only with both `--max_train_samples` and
`--max_targets` for smoke tests.

## Smoke checks completed

- `python3 -m py_compile` passed for:
  - `experiments/run_tsgn_behavior_attacks.py`
  - `experiments/run_graph2vec_behavior_attacks.py`
  - `experiments/run_diffpool_behavior_attacks.py`
  - `download_etherscan_token_transfers.py`
- Graph2Vec token-scope smoke succeeded with frozen Doc2Vec fingerprints.
- DiffPool token-scope smoke succeeded with `early_stopping_enabled=False`,
  checkpoint frozen after clean/adversarial inference, and no graph truncation.

## Remaining disclosures

- The graph baselines should be described as inductive Temporal-TSGN graph
  representation baselines, not exact reproductions of the original headline
  TSGN result.
- Dynamic DiffPool padding preserves large graphs without truncation but is not
  bitwise identical to the released fixed 3000-node padding implementation.
- Token transfer normalization is a documented reimplementation policy because
  the released repository does not publish the original raw token preprocessing
  code.
