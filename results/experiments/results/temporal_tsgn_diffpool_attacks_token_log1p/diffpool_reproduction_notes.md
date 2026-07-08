# Inductive star-form Temporal-TSGN + DiffPool adaptation

This is not an exact reproduction of the original TSGN DiffPool result. It is an inductive star-form Temporal-TSGN + DiffPool adaptation trained from scratch on the current address-split dataset.

## Detector

- Input transaction scope: `normal_internal_token`; the default unifies external/normal ETH transfers, internal ETH-transfer records, and downloaded ERC20/ERC721/ERC1155 token-transfer records.
- Input graph: target-centred star-form TN plus its released-code Temporal-TSGN.
- The all-zero sink address is excluded from detector fitting because it is neither an EOA nor a contract account; the saved split is otherwise unchanged.
- No 132-dimensional behavioral feature value is loaded by the detector.
- Two released-style dense DiffPool branches are used, one for TN and one for Temporal-TSGN; their graph embeddings are concatenated for binary classification.
- Pooling cluster counts: 750 then 188.
- Node features: weighted in-degree and weighted out-degree, with `log1p` feature transform. `raw` preserves the released TTSGN DiffPool branch for ETH-only scopes; `log1p` is used for ERC-inclusive runs to keep heterogeneous token magnitudes finite without removing ERC topology.
- Masks are applied to DenseSAGE and BatchNorm. Padded nodes are excluded through dense mask arithmetic, avoiding the MPS synchronization caused by boolean indexing; running statistics are reset at the start of every epoch.

## Inductive and leakage controls

- DiffPool fitting uses only the saved training addresses.
- A stratified validation subset is taken only from the training split.
- The best checkpoint is selected by validation macro-F1; test predictions never select a checkpoint. By default the model trains for the full requested epoch count, matching the released Diffpool.py loop, unless a positive --patience is explicitly supplied.
- Clean and adversarial test graphs use the same frozen checkpoint and per-sample probability inference.
- Benign attack distributions use only benign training accounts.

## Dynamic padding and graph preservation

The released fixed 3000-node input padding is replaced with per-batch dynamic padding. No evaluated graph is truncated or rewritten. The 750/188 DiffPool cluster counts remain fixed model parameters and do not impose an input-node limit. Graphs above the large-graph batching threshold automatically use batch size one.
The corpus contains 21 TN graphs above 3000 nodes; maximum TN nodes=167870.
Dense DiffPool feasibility limit: max_dense_nodes=10000. Excluded dense-infeasible graphs=9; dense-infeasible test phishing graphs=1. These graphs are excluded rather than truncated because dense adjacency tensors would require prohibitive memory.

## Clean performance

- Accuracy: 0.5999
- Macro-F1: 0.5922
- Phishing F1: 0.6484
- ROC-AUC: 0.5948
- Debug subset: False

## Remaining limitations

- This is a dual-branch inductive adaptation; the released repository does not provide the paper's complete TN+Temporal-TSGN DiffPool fusion code.
- Valid-node masked-arithmetic BatchNorm excludes padded nodes without MPS boolean-index synchronization. Unmasked pooled layers retain PyTorch's fused BatchNorm. This is not bitwise equivalent to the released fixed-padding implementation.
- Dense DiffPool has quadratic adjacency memory even with dynamic padding; preserving very large graphs can require substantial CPU/GPU memory.
- Simple DiGraph construction collapses repeated directed transactions, matching released Temporal-TSGN behavior but reducing count sensitivity.
- Token-transfer histories are mapped into the same from/to/value/timestamp graph schema. The released repository does not publish the raw token-normalization code, so ERC20 decimal conversion and ERC721/ERC1155 unit handling are documented reimplementation policy rather than a verifiable released-code detail.
- Accounts without either normal or internal records remain empty graphs; this is a dataset-coverage limitation absent from the paper's curated graph datasets.
- Model-specific conditional ASR must not be interpreted as a common-target comparison.
