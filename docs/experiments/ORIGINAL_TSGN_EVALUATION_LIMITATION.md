# Why the original TSGN model cannot be evaluated directly

The bundled `TSGN/TSGN-master` repository does not contain a single saved
"TSGN model." TSGN is a transaction-network-to-graph mapping that is combined
with separate downstream representation and classification methods.

Direct adversarial inference is unavailable for the following concrete
reasons:

1. No trained classification checkpoint (`.pt`, `.pth`, `.ckpt`, `.pkl`, or
   equivalent) is included.
2. `Diffpool/Diffpool.py` trains at import/runtime, uses hard-coded 700-graph
   processing and parity-derived labels, and saves graph embeddings rather
   than model weights.
3. `U2GNN/train_UGformerV2.py` does not save a `state_dict`; it evaluates the
   test fold every epoch and uses test accuracy while selecting embeddings.
   Reusing that procedure would violate the held-out-test requirement.
4. `Graph2vec.py` trains a new transductive Doc2Vec representation over all
   supplied graphs and saves only embeddings, not a reusable classifier.
5. The DeepKernel path requires additional canonical-map/graphlet artifacts
   that are absent and likewise has no saved phishing classifier.
6. `classification.py` repeatedly creates random splits, tunes a
   RandomForest, and returns only aggregate accuracy. It does not persist the
   fitted classifier or per-address probabilities.
7. The required PyTorch/PyTorch-Geometric/Gensim runtime is not installed in
   the current project environment.

Creating new checkpointing, replacing the split logic, retraining a GNN, and
defining a new per-graph inference API would be a new implementation, not
evaluation of an original trained checkpoint. The attack script therefore
reproduces the executable **Handcrafted TN + Temporal-TSGN** paper branch and
labels it **Adapted Handcrafted Temporal-TSGN**. It must not be presented as
the paper's headline DiffPool + Temporal-TSGN result. See
`scientific_equivalence_report.md` for the component-level audit.
