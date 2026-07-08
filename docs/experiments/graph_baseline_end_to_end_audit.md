# Graph baseline end-to-end bug audit

Audit date: 2026-06-24

Scope:

- `run_graph2vec_behavior_attacks.py`
- `run_diffpool_behavior_attacks.py`
- clean training/inference, append-only attack generation, topology-aware inference,
  metrics, persistence, comparison outputs, and cache/checkpoint invariants

## Confirmed and fixed bugs

### Graph2Vec

1. PCA and StandardScaler were outside the RandomForest GridSearchCV folds. They
   are now inside the searched Pipeline, preventing training-CV preprocessing
   leakage.
2. Debug PCA dimension used the full training size and could exceed a fold's
   training size. It is now bounded by the smallest ten-fold training partition.
3. CV failures could be silently converted to NaN scores. Fold-local
   preprocessing is cached, PCA is scheduled serially, and `error_score="raise"`
   now fails loudly.
4. Gensim 4.3.x `infer_vector` uses Python's process-salted built-in hash. The
   script now restarts once with `PYTHONHASHSEED=<experiment seed>` before any
   Doc2Vec work. Separate main and topology-aware processes now produce bitwise
   identical clean probabilities under identical detector settings.
5. Generated Wei values were converted through float before CSV logging. They
   are now logged as exact integers.
6. Main and topology-aware result files can no longer share one output directory.
7. Clean per-address predictions are now persisted for target-set auditing.
8. The clean LaTeX performance row emitted only one row-ending backslash. It
   now emits a valid `\\` row terminator.
9. A topology-aware run can no longer compare against a stale main run. Main
   metadata, clean predictions, detector fingerprints, split hashes, RF
   settings, labels, and probabilities are checked before results are mixed.
10. Doc2Vec negative-sampling, hierarchical-softmax, DBOW-word, and
    down-sampling settings are now explicit in code and metadata.

### DiffPool

1. Default padded-node BatchNorm running moments were dominated by heterogeneous
   dynamic graph batches, causing saturated logits and unstable validation
   metrics. Normalization now sees valid nodes only.
2. Two attempted valid-node implementations exposed MPS-specific performance
   traps. Manual exact moments created excessive small kernels, while boolean
   selection (`flat[mask]`) spent about 84% of sampled main-thread time in
   `nonzero_mps` synchronization. Masked layers now use dense mask arithmetic;
   unmasked pooled layers retain fused PyTorch BatchNorm.
3. Clean graph cache keys contained only the address. Keys now include a graph
   schema version plus raw normal-transaction file size and modification time.
4. Topology-aware inference previously checked only the saved outer split. It
   now also verifies the reconstructed model-training and validation address
   hashes against the frozen checkpoint metadata.
5. Clean probability saturation diagnostics are saved and printed.
6. Empty graph batches previously incremented BatchNorm counters;
   they now leave the running moments untouched. Singleton batches now retain
   a gradient path through frozen running moments instead of collapsing to the
   affine bias.
7. Topology-aware inference now verifies the checkpoint payload version and
   fingerprint against main-run metadata, then checks its recomputed clean
   labels and probabilities against the main run.
8. A zero-eligible-target topology smoke run previously failed while writing
   its report. Empty summaries and legends are now handled explicitly.

## Verification performed

- Both production scripts compile successfully.
- Graph2Vec leakage-free Pipeline regression test passes in the pinned
  Gensim/NumPy environment.
- DiffPool valid-node masked-arithmetic normalization regression test passes.
- Graph2Vec main and topology-aware CLI smoke tests complete and write all
  expected artifacts.
- Across separate Graph2Vec processes, clean predictions and probabilities are
  now exactly identical with the same seed.
- Shared benign-sampling attacks were compared across Graph2Vec and DiffPool on
  806 common targets and 187,913 generated rows: timestamps, sampled deltas,
  Wei values, directions, value modes, and applied components all matched.
- DiffPool main CLI smoke test completes with finite, non-saturated clean
  probabilities.
- DiffPool topology-aware CLI smoke test reuses a frozen checkpoint, verifies
  matching split hashes, changes topology/embedding/probability, and leaves the
  checkpoint fingerprint unchanged.
- A 300-address DiffPool audit run completed all training and attack stages;
  97.5% of its clean probabilities were strictly non-saturated. Its frozen
  topology run reproduced clean labels exactly and clean probabilities within
  `1.11e-16`; all attacked embeddings and probabilities changed.
- DiffPool batch-size 1 and batch-size 4 frozen predictions were previously
  checked after the normalization fix: maximum probability difference was
  `2.98e-8` with zero label differences.

## Remaining scientific/engineering limitations (not hidden bugs)

- Both detectors are inductive adaptations, not exact reproductions of the
  paper's original transductive/repeated-split experiments.
- Both graph baselines use normal transactions only, as specified. In the
  current corpus, 903 phishing addresses have empty normal-transaction TNs;
  this limits attainable clean performance relative to the paper's filtered
  graph datasets.
- Graph2Vec training embeddings use learned training document vectors, while
  clean/adversarial test embeddings use frozen inductive inference. This is the
  documented inductive Graph2Vec adaptation.
- DiffPool uses dense adjacency and therefore retains quadratic memory cost for
  very large graphs even with dynamic padding and no truncation.
- Full paper-scale experiments have not been rerun after these final fixes; old
  Graph2Vec and DiffPool result CSVs must not be mixed with the corrected runs.
