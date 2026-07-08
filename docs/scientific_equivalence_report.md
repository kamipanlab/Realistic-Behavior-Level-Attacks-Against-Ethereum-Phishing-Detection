# Scientific Equivalence Report

## Scope and conclusion

This audit compares `experiments/run_tsgn_behavior_attacks.py` with the IEEE
paper and released repository commit `244ebe4ca3942085fb4adbcf494326a2a4e13c47`.

The updated script is algorithmically equivalent to the **released
Handcrafted TN + Temporal-TSGN branch on a star-form transaction ego network**.
It is not equivalent to the paper's best-performing branch. Table III and
Table V identify that branch as **DiffPool with Temporal-TSGN** (average F1
95.76%). Consequently, the unqualified statement “we reproduced the original
TSGN detector” is not justified by the available artifacts. The defensible
name is **Adapted Handcrafted Temporal-TSGN**.

## Component audit

| Component | Original | Current | Equivalent? | Difference Type |
|---|---|---|---|---|
| Ego-graph form | The paper separately evaluates star-form datasets EtherG1-EtherG3 and net-form datasets EtherG4-EtherG6. Both are dataset variants, not two graphs jointly consumed by one detector. | Uses target-centric normal histories, which reproduce the paper's star-form definition. | Yes, for the explicitly selected star-form branch | Evaluation Protocol |
| Net-form construction | Includes edges between first-order neighbors for EtherG4-EtherG6. | Cannot construct complete net-form graphs because the current raw histories contain only transactions incident to each target. | No, if claiming the net-form branch | Algorithmic |
| Transaction scope | The paper says transaction records with sender, receiver, timestamp and amount. Released `Ethereum*_TN` rows have one unique transaction hash per record, `callType=call`, and no internal-trace type field. | Uses Etherscan normal transactions only. Internal transactions are not merged. | Yes, based on the released data schema | Engineering Only |
| Input value unit | Released TN CSV values are denominated in Ether. | Converts raw Etherscan Wei values to Ether before graph construction. | Yes | Engineering Only |
| Input row order | `Module.read_Tgraph()` iterates CSV rows without sorting. | Preserves source JSON row order and appends generated rows at the end. | Yes | Engineering Only |
| Repeated directed edges | `Module.read_Tgraph(multiple=False)` uses `nx.DiGraph`; later rows overwrite earlier `(from,to)` edges. | Uses the same `DiGraph` insertion/overwrite semantics. | Yes | Engineering Only |
| Timestamp origin | Subtracts the minimum timestamp before inserting edges. | Performs the same subtraction. | Yes | Engineering Only |
| Temporal-TSGN mapping | `Module.TTSGN`: directed line graph, remove transitions whose source edge occurs after the destination edge, and assign `log10((w1+w2)/2)` transition weights. | Imports and calls the released `Module.TTSGN` directly. | Yes | Engineering Only |
| Isolated Temporal-TSGN nodes | `SGN.py` adds a self-loop with weight zero for a zero-value TN edge, otherwise `log10(original_edge_weight)`, then relabels nodes. | Restores the same self-loop and relabelling procedure. | Yes | Engineering Only |
| Handcrafted feature function | Released `classification.character()` computes ten exact graph statistics. | Calls that released function directly for every TN and Temporal-TSGN graph. | Yes | Engineering Only |
| Large-graph features | Released code always computes exact clustering, spectrum, betweenness, closeness and neighbor degree. | All sampling and sparse approximations were removed. | Yes | Engineering Only |
| Handcrafted feature definition conflict | Paper calls feature 4 “percentage of leaf nodes”; released code computes `nx.degree_histogram(G)[0]`, the number of degree-zero nodes. | Follows the executable released implementation exactly. | Paper and code are inconsistent | Algorithmic |
| Feature fusion | Paper Section IV-C concatenates the TN representation with the corresponding TSGN representation. The released repository contains no fusion script. | Concatenates 10 TN and 10 Temporal-TSGN features. | Yes according to the paper; not byte-verifiable against released code | Engineering Only |
| PCA dimension | Paper reduces the concatenated representation to the dimension of the original TN representation. | Reduces 20 handcrafted dimensions to the 10-dimensional TN size. | Yes | Engineering Only |
| PCA placement | Paper specifies concatenation followed by PCA. `classification.py` subsequently scales its classification input. | Uses concatenation -> PCA -> StandardScaler -> RF. | Yes according to the combined paper/code description | Engineering Only |
| PCA implementation availability | No PCA or TN/TSGN fusion function is present in the released repository. | Uses scikit-learn PCA fitted on the clean training split. | Exact released-code reproduction is unverifiable | Algorithmic |
| Feature normalization | `classification.perform_classification()` fits `StandardScaler` on training features and transforms train/test features. | Fits `StandardScaler` after PCA on the clean training split. | Yes | Evaluation Protocol |
| Missing-value imputation | No imputer exists in the released pipeline. | The former imputer was removed; non-finite graph features stop the experiment. | Yes | Engineering Only |
| Classifier | `RandomForestClassifier(random_state=1)`. | Same. | Yes | Engineering Only |
| RF grid search | `GridSearchCV`, `cv=10`, `n_jobs=-1`, `return_train_score=True`. | Same. | Yes | Engineering Only |
| RF parameter space | `n_estimators={20,50,100,200}`; all remaining RF parameters are sklearn defaults. | Same. | Yes | Engineering Only |
| RF selection score | Released `GridSearchCV` uses estimator default accuracy. | Same. | Yes | Engineering Only |
| Paper classification metric | Paper reports mean F1 over 300 repetitions. | Attack experiment reports clean predictions plus ASR-related metrics. | No | Evaluation Protocol |
| Released classification metric | `classification.py` returns accuracy despite the paper reporting F1. | Does not reinterpret the released RF search as F1 optimization. | Paper and code are inconsistent | Evaluation Protocol |
| Graph representation branch | Paper evaluates Handcrafted, Graph2Vec, DeepKernel, DiffPool and U2GNN. Table V's main Temporal-TSGN result (95.76%) is the DiffPool row from Table III. | Implements the Handcrafted branch. | No, relative to the main Table V branch | Algorithmic |
| Train/test split | Paper uses random 90/10 splits repeated 300 times. | Uses the fixed, stratified 75/25 split shared with the ML attacks. | No | Evaluation Protocol |
| Checkpoint persistence | Released scripts do not persist a final reusable detector. | Persists PCA, scaler, RF grid search and metadata. | No | Evaluation Protocol |
| Per-sample inference | Released pipeline has no reusable per-sample inference API. | Provides deterministic `predict` and phishing `predict_proba`. | No | Evaluation Protocol |
| Attack generation | Not present. | Appends feasible post-observation normal transactions and rebuilds the graph. | No | Evaluation Protocol |
| Attack metrics | Not present. | Reports eligible targets, conditional/global ASR, adversarial recall and probability drop. | No | Evaluation Protocol |

## Algorithmic-difference status

For the **Handcrafted star-form branch**, executable differences identified in
the previous implementation have been removed. Two provenance limitations
remain and cannot be removed from the supplied artifacts:

1. The released repository omits the PCA/fusion script described by Section
   IV-C, so the exact fitted PCA procedure cannot be verified against code.
2. The paper's “percentage of leaf nodes” conflicts with the released
   `classification.character()` implementation, which computes isolated-node
   count. The adapter follows the released function rather than inventing a
   correction.

For the **main DiffPool + Temporal-TSGN result**, there remains an algorithmic
branch difference. The current script must not be described as reproducing the
95.76% Table V detector.

## Scientific claim decision

The proposed sentence

> We reproduced the original TSGN detector and only modified the evaluation
> protocol required for behavior-level adversarial evaluation.

is **not scientifically justified without qualification**. A justified version
is:

> We reproduced the released Handcrafted Temporal-TSGN branch on star-form ego
> networks and adapted only its data split, checkpointing, per-sample inference,
> and behavior-attack evaluation protocol.

