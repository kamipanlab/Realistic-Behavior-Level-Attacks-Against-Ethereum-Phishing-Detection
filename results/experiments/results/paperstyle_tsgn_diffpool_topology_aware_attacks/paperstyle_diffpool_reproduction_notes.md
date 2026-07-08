# Paper-style Temporal-TSGN + DiffPool representation + RF

This detector is designed to be closer to the TSGN paper's representation-plus-RandomForest evaluation style than the end-to-end dual DiffPool classifier.

Pipeline:

1. Train one supervised DiffPool encoder on TN graphs from the training split.
2. Train one supervised DiffPool encoder on Temporal-TSGN graphs from the training split.
3. Freeze both encoders and extract graph embeddings.
4. Concatenate TN and Temporal-TSGN embeddings.
5. Fit StandardScaler, PCA, StandardScaler and RandomForest GridSearchCV on training embeddings only.
6. Rebuild clean/adversarial test graphs and evaluate through the frozen pipeline.

This is still an adapted, inductive behavior-attack baseline. It is not an exact reproduction of the original TSGN paper because the attack setting requires fixed splits, persistent checkpoints and repeated per-sample adversarial inference.

Transaction scope: `normal_internal_token`.
Node feature transform: `log1p`.
Clean accuracy: 0.8188.
Clean macro-F1: 0.8164.
RF best params: `{'n_estimators': 200}`.
