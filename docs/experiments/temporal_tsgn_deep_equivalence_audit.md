# Deep equivalence audit: Temporal-TSGN Graph2Vec and DiffPool baselines

This audit compares three sources:

1. The TSGN paper in `TSGN/TSGN_paper.pdf`.
2. The released implementation in `TSGN/TSGN-master`.
3. The current behavior-attack implementations:
   - `experiments/run_graph2vec_behavior_attacks.py`
   - `experiments/run_diffpool_behavior_attacks.py`

The audit question is whether the current implementation is scientifically
equivalent to the original paper/released implementation, except for the
minimum changes required by append-only behavior-level attack evaluation.

## Bottom line

The current **Graph2Vec** baseline is a scientifically justified **inductive
Temporal-TSGN + Graph2Vec adaptation**, not a bitwise reproduction of the
original transductive Graph2Vec experiment.

The current **DiffPool** baseline is an **inductive star-form Temporal-TSGN +
DiffPool adaptation**, not an exact reproduction of the paper's headline
DiffPool result. Several differences are unavoidable for fixed train/test
splits, frozen adversarial inference, large-graph preservation, and append-only
attack evaluation.

Therefore, the scientifically safe wording is:

- `Inductive Temporal-TSGN + Graph2Vec baseline`
- `Inductive star-form Temporal-TSGN + DiffPool adaptation`

Do **not** write:

- `exact reproduction of original TSGN`
- `exact reproduction of the headline DiffPool TSGN result`

## Evidence from the paper

| Claim | Paper evidence |
|---|---|
| Transaction network is homogeneous and includes ETH plus tokens. | Paper page 4 states that the model abstracts both ETH and other token transactions into one unified transaction network; ERC20 batch transfers are represented as recipient nodes and individual-transfer edges. |
| Transaction edge schema includes source, destination, amount, timestamp. | Paper page 4 defines edges as `(vsrc, vdst, w, l)`, where `w` is transferred cryptocurrency amount or 0 for contract invocation and `l` is timestamp. |
| Star-form and net-form datasets both exist. | Paper page 7 describes balanced star-form datasets EtherG1-3 and net-form datasets EtherG4-6 with 1-hop neighbor-neighbor edges. |
| Graph-level task. | Paper page 7 states that TSGNs produce graph-level representations for target accounts rather than node-level representations. |
| Graph2Vec setup. | Paper page 9 states Graph2Vec WL height is 3, embedding dimension is 1024, learning rate is 0.025, and epochs are 1000. |
| DiffPool setup. | Paper page 10 states DiffPool uses in-degree/out-degree as node features for TN and edge-weight-based feature initialization for TSGNs; other parameters use defaults. |
| Fusion and PCA. | Paper page 10 states TN feature vectors are concatenated with TSGN feature vectors, then reduced by PCA to the original TN feature dimension. |
| Evaluation protocol. | Paper page 10 states 9 folds train, 1 fold test, repeated 300 times using Random Forest and F1-score. |

## Evidence from released code

| Component | Released code evidence | Meaning |
|---|---|---|
| TN/TTSGN raw graph reader | `Module.py:53-72` reads CSV columns `from,to,value,timestamp`, subtracts minimum timestamp, and uses `nx.DiGraph()` when `multiple=False`. | Repeated directed edges collapse; later rows overwrite earlier edge attributes. |
| Temporal-TSGN mapping | `Module.py:115-140` builds line graph, removes edges that violate timestamp order, maps weights with `log10((w1+w2)/2)`, and relabels nodes. | Current TTSGN must reproduce this line-graph temporal filtering. |
| Isolated self-loops | `SGN.py:61-88` calls `Module.TTSGN(... conversion=False)`, adds self-loops for isolated transaction nodes, then relabels. | Self-loops are part of the released SGN generation script, even though `Module.TTSGN()` alone does not add them. |
| Graph2Vec defaults | `Graph2vec.py:33-52` sets dimensions 1024, epochs 1000, min_count 5, WL iterations default 2, learning rate 0.025, sample 0.0001. | Paper uses WL height 3, while released default is 2. |
| Graph2Vec WL labels | `Graph2vec.py:112-127` uses unweighted node degree labels and WL hashing. | Current WL tokens should use degree labels. |
| Graph2Vec Doc2Vec | `Graph2vec.py:130-134` uses Doc2Vec with `window=0`, `dm=0`, `sample`, `workers`, `epochs`, `alpha`. | DBOW Doc2Vec branch. |
| Released classifier | `classification.py:50-54` uses GridSearchCV over RF `n_estimators=[20,50,100,200]`, `cv=10`, `random_state=1`. | Current RF classifier should preserve this grid. |
| Released scaler | `classification.py:66-75` fits `StandardScaler` on training data before RF. | Current classifier must not include address/label or test leakage. |
| DiffPool epochs | `Diffpool.py:37-38` default `--epochs=100`; `Diffpool.py:338-348` loops through requested epochs and does not early-stop. | Default early stopping would not match the released implementation. |
| DiffPool padding | `Diffpool.py:20,128-186` uses fixed `max_nodes=3000` and `ToDense(max_nodes)`. | Exact released code cannot preserve graphs above 3000 nodes. |
| DiffPool architecture | `Diffpool.py:198-275` uses DenseSAGEConv, three GNN blocks, two dense diff-pool stages, `Linear(192,64)`, `Linear(64,2)`, `log_softmax`. | Current branch architecture should preserve these dimensions as much as possible. |
| DiffPool split | `Diffpool.py:185-195` shuffles dataset and slices 10% test, 10% validation, 80% train. | Current fixed split is an evaluation-protocol adaptation. |
| DiffPool node features | `Diffpool.py:89-95` uses one weight feature for `TSGN`, otherwise weighted in-degree/out-degree. Therefore the released `TTSGN` branch uses weighted in/out degree. | This partially conflicts with the paper text saying TSGN feature matrix is initialized by edge weights. |

## Current Graph2Vec equivalence table

| Component | Paper / released implementation | Current implementation | Equivalent? | Difference type |
|---|---|---|---|---|
| Graph family | Paper evaluates TN + TSGN variants including Temporal-TSGN. | Builds TN and Temporal-TSGN for each address. | Yes for selected branch. | None |
| Star vs net form | Paper has both star-form and net-form datasets. | Uses target-centered star-form graphs only. | Partial. | Dataset/protocol |
| Normal/internal/token scope | Paper uses homogeneous ETH + token network. Released raw preprocessing is not published. | Default `normal_internal_token`: normal ETH + internal ETH + ERC20/ERC721/ERC1155. | Partial, closest auditable match. | Algorithmic preprocessing policy |
| Token normalization | Paper says `w` is transferred cryptocurrency amount. Released token conversion absent. | ERC20 uses `value / 10^tokenDecimal`, ERC721 uses 1, ERC1155 uses `tokenValue`. | Cannot fully verify. | Unknown / documented reimplementation |
| TN graph construction | Released reader uses `nx.DiGraph`; repeated edges collapse. | Uses `nx.DiGraph` in `build_tn_graph()`. | Yes. | None |
| Timestamp normalization | Released reader subtracts minimum timestamp. | Subtracts minimum timestamp. | Yes. | None |
| Temporal-TSGN | Released `Module.TTSGN()` + `SGN.py` self-loops. | Calls `Module.TTSGN(... conversion=False)` and adds isolated self-loops. | Yes. | None |
| WL labels | Degree labels. | Degree labels. | Yes. | None |
| WL height | Paper says 3; released default is 2. | Default is 3. | Matches paper, not released default. | Paper/release inconsistency |
| Directed handling | Released Graph2Vec default is undirected. | Converts graph to undirected before WL. | Yes. | None |
| Doc2Vec mode | DBOW (`dm=0`). | DBOW (`dm=0`). | Yes. | None |
| Vector size | 1024. | 1024 default. | Yes. | None |
| Epochs | 1000. | 1000 default. | Yes. | None |
| Learning rate | 0.025. | 0.025 default. | Yes. | None |
| min_count | 5. | 5 default. | Yes. | None |
| workers | Released default 4. | Default 1 for deterministic runs. | No, but scientifically minor. | Engineering/reproducibility |
| Training corpus | Released script trains on all graphs supplied to it; paper protocol is transductive-style graph embedding. | Trains Doc2Vec only on training graphs. | No. | Evaluation protocol / leakage prevention |
| Test/adversarial embedding | Original script has no frozen per-sample adversarial inference. | Uses frozen `infer_vector()` with identical settings. | No. | Evaluation protocol |
| PCA fusion | Paper says concatenate TN + TSGN and PCA to TN dimension. | Concatenates TN + Temporal-TSGN and PCA to 1024 in full run. | Yes. | None |
| RF classifier | Released RF grid over `n_estimators=[20,50,100,200]`, `cv=10`, `random_state=1`. | Same grid and random_state. | Yes. | None |
| Scaler/PCA fitting | Released classifier scales training data; paper does not discuss CV leakage. | PCA and scaler are inside GridSearchCV. | Not bitwise same, scientifically safer. | Evaluation protocol |

Graph2Vec conclusion: scientifically acceptable as an **inductive
Temporal-TSGN + Graph2Vec baseline**, but not an exact reproduction of the
original transductive Graph2Vec experiment.

## Current DiffPool equivalence table

| Component | Paper / released implementation | Current implementation | Equivalent? | Difference type |
|---|---|---|---|---|
| Graph family | Paper evaluates TN + Temporal-TSGN among other variants. | Uses TN branch + Temporal-TSGN branch. | Yes for selected branch. | None |
| Star vs net form | Paper evaluates star-form and net-form datasets. | Star-form target-centered graphs only. | Partial. | Dataset/protocol |
| Normal/internal/token scope | Paper homogeneous ETH + token network; released raw preprocessing not published. | Default `normal_internal_token`. | Partial, closest auditable match. | Algorithmic preprocessing policy |
| TN construction | Released `nx.DiGraph`, repeated edges collapse. | Same. | Yes. | None |
| Temporal-TSGN construction | Released `Module.TTSGN()` plus `SGN.py` self-loops. | Same mapping and self-loop restoration. | Yes. | None |
| Node features | Paper text says TN uses in/out degree; TSGNs use edge weights. Released `Diffpool.py` uses weighted in/out degree for TTSGN because `args.type != 'TSGN'`. | Uses weighted in/out degree for both TN and Temporal-TSGN. | Matches released TTSGN code, not paper wording. | Paper/release inconsistency |
| Architecture per branch | Released Net: DenseSAGEConv blocks, two dense diff-pool stages, 64 hidden, 750 then 188 clusters, 64-d embedding, 2-class output. | Each branch uses same dimensions. | Partial/mostly. | Engineering adaptation |
| TN + TTSGN fusion | Paper says concatenate representations and PCA/RF. Released `Diffpool.py` trains one graph type at a time and does not provide full TN+TTSGN fusion code. | Uses two DiffPool branches, concatenates learned embeddings, then linear fusion/classifier. | No exact released equivalent exists. | Algorithmic adaptation |
| Loss | Released uses `log_softmax` + `F.nll_loss`; ignores link/entropy aux losses. | Uses logits + `F.cross_entropy`; `aux_loss_weight=0` default. | Mathematically equivalent for classification loss. | None |
| Optimizer | Adam lr=0.001. | Adam lr=0.001 default. | Yes. | None |
| Epochs | Released default 100, no early stopping. | Default 100, `--patience 0` so no early stopping; best validation checkpoint still saved. | Training loop now matches epoch count; checkpointing is protocol adaptation. | Evaluation protocol |
| Model selection | Released evaluates validation every epoch, saves embeddings when val improves, also computes test F1 inside loop. | Saves best validation checkpoint; test never selects model. | Scientifically safer, not bitwise released. | Evaluation protocol |
| Split | Released random shuffle then 10% test, 10% val, 80% train. | Fixed ML train/test split; validation subset from train only. | No. | Evaluation protocol |
| Padding | Released fixed 3000-node dense padding and cannot preserve graphs above 3000 nodes. | Dynamic per-batch padding; no graph truncation or dropping. | No. | Engineering/scientific preservation |
| BatchNorm | Released BatchNorm sees padded zeros under fixed padding. | Masked BatchNorm excludes padded nodes in first-stage dense graph blocks. | No. | Algorithmic engineering adaptation |
| Checkpoint persistence | Released has no reusable checkpoint for adversarial inference. | Saves and freezes checkpoint. | No. | Evaluation protocol |
| Per-sample probability | Released prints F1 only. | Provides softmax probabilities per clean/adversarial graph. | No. | Evaluation protocol |
| Attack inference | Not present in original. | Rebuilds attacked graphs and runs frozen inference. | No. | Attack evaluation protocol |

DiffPool conclusion: scientifically usable only as an **inductive star-form
Temporal-TSGN + DiffPool adaptation**. It is not exact original TSGN DiffPool.

## Raw-history ordering check

The released `Module.read_Tgraph()` iterates CSV rows in file order and uses a
simple `DiGraph`, so repeated directed edges keep the attributes from the last
row. Current raw Etherscan histories are downloaded in ascending order. A sample
check over 200 files per source found no timestamp inversions in:

- `normal_transactions`
- `internal_transactions`
- `erc20_token_transactions`
- `erc721_token_transactions`
- `erc1155_token_transactions`

Thus timestamp-based merging is consistent with the observed local file order.
If future files are not sorted, repeated-edge overwrite semantics could change.

## Token-data completeness gate

Formal `normal_internal_token` runs must have complete token JSON files. The
scripts fail loudly when token coverage is incomplete. `--allow_incomplete_token_data`
is restricted to capped debug smoke tests with both `--max_train_samples` and
`--max_targets`.

## Reviewer-safe wording

Recommended:

> We instantiate the Temporal-TSGN framework under an inductive behavior-attack
> evaluation protocol. For graph representation learning, we evaluate an
> Inductive Temporal-TSGN + Graph2Vec baseline and an Inductive star-form
> Temporal-TSGN + DiffPool adaptation. The detector is trained only on clean
> training graphs and frozen for clean/adversarial test inference.

Avoid:

> We exactly reproduce the original TSGN detector.

Avoid:

> Our DiffPool result is the same as the headline TSGN DiffPool result.

## Final judgement

Q: Is the current implementation exactly equivalent to the original paper and
released implementation?

A: No.

Q: Is the current implementation scientifically defensible for behavior-level
attack comparison?

A: Yes, if described as inductive adaptations and if all remaining differences
above are disclosed.

Q: Is there a remaining code bug that explains early stopping at epoch 10-20?

A: The previous default `--patience 15` could cause that. It has been changed to
default `--patience 0`, so the default full run now executes all requested
epochs while still saving the best validation checkpoint.
