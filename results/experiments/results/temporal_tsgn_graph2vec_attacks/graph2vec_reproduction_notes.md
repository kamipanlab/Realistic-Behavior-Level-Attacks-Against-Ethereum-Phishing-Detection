# Inductive Temporal-TSGN + Graph2Vec Reproduction Notes

This experiment instantiates the Temporal-TSGN framework with the Graph2Vec whole-graph representation branch. It is a true graph representation learning baseline.

The original TSGN Graph2Vec experiment is transductive. This implementation is an inductive adaptation: only clean training graphs fit the two Doc2Vec models; both models are frozen; and clean/adversarial test graphs use the same deterministic inference operation. This prevents train-test leakage and permits repeated inference for the same attacked account.

Use the name **Inductive Temporal-TSGN + Graph2Vec baseline**.

Do not describe this as an exact reproduction of original TSGN or as the headline DiffPool TSGN result.

## Representation and detector

- Paper-selected WL height: 3 (released Graph2vec.py default: 2).
- Separate TN and Temporal-TSGN Doc2Vec models: yes.
- Vector size per model: 1024.
- Fusion: concatenate TN and Temporal-TSGN, then PCA to 1024 dimensions.
- Classifier: StandardScaler plus the released RandomForest GridSearchCV configuration.
- The 132 behavioral feature values are never loaded or supplied to this detector.

## Leakage controls

- Training-only fitting: True.
- Inductive clean-test inference: True.
- Inductive adversarial inference: True.
- Frozen-model fingerprints are checked after clean and adversarial inference.
- Benign attack distributions use benign accounts from the training split only.

## Clean smoke/full performance

- Accuracy: 0.6940.
- Macro-F1: 0.6907.
- Phishing F1: 0.6584.
- Debug subset: False.

## Interpretation

Global ASR is the primary cross-model metric. Conditional ASR uses model-specific clean-correct targets and must be qualified. Probability drops are meaningful within a detector but should not be compared directly across differently calibrated models.

## Remaining limitations

- Inductive Doc2Vec inference differs from the paper's transductive document-vector lookup.
- Empty transaction graphs yield empty WL documents and inference is driven by the frozen Doc2Vec prior.
- The paper specifies WL height 3 while the released script defaults to 2; this implementation follows the paper.
- Debug runs with --max_train_samples reduce PCA below the 1024-dimensional paper target when mathematically necessary and are not paper results.
- Graph2Vec is stochastic internally; workers=1 and deterministic per-document inference seeds are used for reproducibility.
