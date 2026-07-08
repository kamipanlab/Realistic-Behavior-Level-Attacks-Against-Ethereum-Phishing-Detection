# TSGN Reproduction Notes

## Reproduced branch

`experiments/run_tsgn_behavior_attacks.py` now implements the paper's
**Handcrafted TN + Temporal-TSGN** branch:

1. Preserve raw normal-transaction row order.
2. Convert Wei to Ether.
3. Construct a directed star-form TN using `nx.DiGraph`.
4. Subtract the minimum timestamp, matching `Module.read_Tgraph()`.
5. Call the released `Module.TTSGN()`.
6. Add the isolated-node self-loops from `SGN.py`.
7. Call the released `classification.character()` exactly on TN and
   Temporal-TSGN.
8. Concatenate the two 10-dimensional vectors.
9. Apply 10-dimensional PCA as specified in paper Section IV-C.
10. Apply `classification.py`'s StandardScaler and Random Forest grid search.

No approximate graph statistics or feature-space attacks remain.

## Why star-form is selected

The paper does not require one detector to consume both star-form and net-form
graphs. EtherG1-EtherG3 are star-form datasets, while EtherG4-EtherG6 are
separate net-form datasets used to study neighbor-neighbor interactions.

The attack experiment's raw Etherscan files are target-centric: every retained
transaction is incident to the target address. They therefore support exact
star-form construction. Complete net-form construction would require the
historical transactions among every pair of first-order neighbors. Those
records are not present for the current targets. Fabricating or partially
recovering those edges would not be an exact reproduction.

## Transaction scope

The released `Ethereum*_TN` files do not contain a normal/internal type flag.
All inspected rows use `callType=call`, and transaction hashes are unique within
each ego graph. The paper describes sender-receiver transaction records rather
than combining external and internal trace streams. Accordingly, this adapter
uses normal transactions only and does not silently merge internal traces.

## Unavailable released components

Exact reproduction of the paper's headline DiffPool + Temporal-TSGN result is
not possible from the released artifacts without implementing a new adapter.
The following artifacts/interfaces are absent:

- No trained DiffPool `state_dict` or model checkpoint.
- No saved Random Forest, scaler or PCA checkpoint.
- No script that concatenates TN and TSGN embeddings and applies PCA.
- No `baseline-classification.py` despite that filename appearing in README.
- No address-based per-sample inference entry point.
- No current-target net-form histories containing complete neighbor-neighbor
  transactions.

`Diffpool/Diffpool.py` is a monolithic training program with a hardcoded
700-graph processed dataset, `max_nodes=3000`, an unseeded shuffle, and no model
checkpoint. It saves selected 64-dimensional embeddings, not the trained neural
network needed to embed an attacked graph. Replacing this with an independently
designed model and calling it the original detector would be scientifically
incorrect.

## Paper/repository inconsistencies

- Paper: handcrafted feature 4 is “percentage of leaf nodes.” Released code:
  `nx.degree_histogram(G)[0]`, which counts degree-zero nodes.
- Paper: evaluation reports F1. Released `classification.py`: RF grid search and
  returned test metric use accuracy.
- Paper: concatenate TN/TSGN representations and apply PCA. Released repository:
  the fusion/PCA implementation is missing.

The adapter follows executable released code wherever it exists and follows the
paper only for the missing fusion/PCA stage. These choices are recorded in model
metadata.

## Necessary evaluation adaptations

- One fixed stratified split replaces 300 random 90/10 repetitions.
- PCA and StandardScaler are fitted only on the clean training split.
- The fitted preprocessing and RF are checkpointed.
- A per-sample probability interface supports clean-correct target selection.
- Synthetic transactions are append-only and all graph features are recomputed.
- ASR, adversarial phishing recall and probability drop supplement clean metrics.

These modifications change the evaluation protocol, not the selected
Handcrafted Temporal-TSGN detector algorithm.

## Runtime and cache note

The exact implementation uses a new versioned model/cache prefix:
`adapted_handcrafted_temporal_tsgn_exact_v1`. Old approximate feature caches are
therefore not reused. The released requirements specify NetworkX 2.8.5 and
scikit-learn 1.0.2. The equivalence and end-to-end smoke tests were rerun with
NetworkX 2.8.5. The local classifier runtime is scikit-learn 1.6.1; the invoked
algorithms and RF defaults are semantically matched, but final archival
reproduction should use scikit-learn 1.0.2 in a Python 3.9 environment.

## Validation performed

Toy equivalence checks confirm:

- repeated directed edges use last-row overwrite semantics;
- timestamps are shifted by the minimum timestamp;
- isolated Temporal-TSGN nodes receive the original self-loop weight;
- the final 20 graph features equal direct calls to the released
  `classification.character()` for TN and Temporal-TSGN;
- the script compiles successfully.

An end-to-end debug run also completed successfully with 40 clean training
graphs, one clean-correct phishing target, one append-only incoming transaction,
feature recomputation, checkpointed inference, and ASR output. It selected
`n_estimators=100` from the released grid and recorded zero approximate feature
computations. This run is a smoke test, not a paper result.

```bash
PYTHONPATH=/tmp/tsgn_networkx python3 experiments/run_tsgn_behavior_attacks.py \
  --input_csv dataset_result_132.csv \
  --raw_tx_path . \
  --tsgn_dir TSGN/TSGN-master \
  --ml_attack_dir experiments/results/behavior_attacks_main \
  --split_dir experiments/results/clean_baselines_132 \
  --output_dir /tmp/tsgn_equivalence_smoke \
  --operators incoming \
  --budgets 1 \
  --max_targets 1 \
  --max_train_samples 40 \
  --force_retrain \
  --force_recompute_features
```

Final full experiments must be rerun with `--force_retrain` because the
algorithm and cache prefix changed.
