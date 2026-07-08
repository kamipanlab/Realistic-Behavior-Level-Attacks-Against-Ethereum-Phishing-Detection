# Graph2Vec flat-ASR implementation audit

## Verdict

The flat budget curves are **not caused by a production cache-key bug**. They are primarily caused by a representation collapse:

1. The TN is a simple `networkx.DiGraph`, so repeated transactions with the same `(from, to)` pair overwrite the previous edge instead of creating additional transaction edges.
2. Incoming and outgoing attacks reuse one auxiliary address. Consequently, budgets 1--100 usually produce the same unweighted star topology: one additional directed pair.
3. The WL document uses only undirected node degree and neighbor labels. It ignores transaction count, edge value, edge timestamp, and edge weight. Isomorphic graphs therefore produce identical WL documents.
4. The value attack alternates direction but reuses one auxiliary address. After both directions have appeared (normally at budget 2), larger budgets still collapse to the same two directed pairs.
5. OOV loss is a secondary sensitivity reduction: only 28.71% of newly introduced distinct WL tokens survive the frozen training vocabulary, weighted across the audit. It is not the sole cause because the frozen-vocabulary document still changed for every clean/adversarial pair.

There is also a **separate reproducibility bug**: Gensim 4.3.3 initializes `infer_vector()` with Python's salted built-in `hash()` of the token string. The script seeds `model.random`, but does not control that initialization. The same checkpoint and graph produced clean probabilities 0.605 and 0.615 in two fresh processes; with `PYTHONHASHSEED=0`, two fresh processes both produced 0.605. This explains why a later checkpoint reload does not exactly reproduce the saved probabilities. It does **not** explain the exact within-run budget plateaus: identical WL documents still necessarily receive identical inferred vectors within the experiment process.

## Audit scope and method

- Source results: `experiments/results/temporal_tsgn_graph2vec_attacks`.
- Audited 29,820 attack configurations: 852 eligible targets x 5 operators x 7 budgets.
- Rebuilt adversarial histories from the saved generated-transaction rows; no transactions were regenerated.
- Rebuilt TN, Temporal-TSGN, WL documents, inferred embeddings, and predictions using the saved models and classifier.
- The representative target was selected as the median-clean-probability eligible address: `0x516a9a087d5d3d83097c066875fcf4f94ce21fd3`.
- The representative target's edge-list hashes are exact hashes of sorted edge records, including attributes. For aggregate processing, non-representative configurations with the same address-local generated topology were evaluated once per canonical structural signature; `edge_hash_exact` records this distinction in the CSV. WL, embedding, and prediction comparisons were performed from the reconstructed documents.
- No production source file was changed.

The complete machine-readable audit, including every generated transaction row as JSON for all 35 representative configurations and full 64-character hashes, is in `graph2vec_flat_asr_bug_audit.csv`.

## Representative target: clean reference

| Item | Clean value |
|---|---|
| Predicted phishing probability saved by original run | 0.595 |
| TN edge-list SHA-256 | `c4af70149fda3e832a27e54a3ce92f2472e5e9380133cacf59845794c970c406` |
| Temporal-TSGN edge-list SHA-256 | `c1176e2d287c9e1d85f321179d8fbb2a5861915817d5f6d03bfb8d26790fe6cd` |
| Combined TN + Temporal-TSGN WL-document SHA-256 | `1f27d2f17ffdec30e0b2ab7b66a51582824e0b1ff111b3e52adfa4c73dd4795e` |
| Concatenated inferred-embedding SHA-256 in the audit process | `b5a04119f787fdf63e5ac090657327e5097aae4b082a3a50fa5efd9a5c33617f` |

The embedding hash is process-specific because of the Gensim/Python-hash issue described above. Its clean/adversarial equality comparison remains valid inside the audit process.

## Representative target: every operator and budget

Hashes below are the first 12 hexadecimal characters; the CSV contains the complete values. `Gen rows` is the number of rows; `generated_transaction_rows_json` in the CSV contains the exact rows (sender, receiver, timestamp, sampled delta, Wei value, component, value mode, and synthetic transaction ID).

| Operator | Budget | Gen rows | Generated hash | Adv TN hash | Adv Temporal hash | Adv WL hash | Adv embedding hash | Clean prob | Adv prob |
|---|---:|---:|---|---|---|---|---|---:|---:|
| combined | 1 | 1 | `c549860f1316` | `9ea9598aaed5` | `8633e517b1bf` | `fb519c50ef92` | `738105939b57` | .595 | .510 |
| combined | 2 | 2 | `88efae4bd545` | `f6c46f30c90f` | `347eb0ce30b6` | `6e2f6996282e` | `a35127a0184f` | .595 | .585 |
| combined | 5 | 4 | `bfed9c239be5` | `2f1d7fc558ae` | `085c142c1760` | `ba3148eb31b8` | `6937e46422e3` | .595 | .475 |
| combined | 10 | 10 | `80ddc13907b0` | `95468b2d1ffc` | `81d5744ae2d9` | `a705745969f2` | `16d84fff9d01` | .595 | .540 |
| combined | 20 | 8 | `6062618c10cf` | `e16994a250ad` | `f82c082ca5ea` | `fc31b515ccca` | `f61c67f6f69c` | .595 | .505 |
| combined | 50 | 2 | `20ce724e70e9` | `f4b6ca1c7bf4` | `347eb0ce30b6` | `6e2f6996282e` | `a35127a0184f` | .595 | .585 |
| combined | 100 | 2 | `9784b3fa6afb` | `01557fefbc73` | `347eb0ce30b6` | `6e2f6996282e` | `a35127a0184f` | .595 | .585 |
| diversification | 1 | 1 | `dea97abae290` | `90b7f510c1f1` | `8633e517b1bf` | `fb519c50ef92` | `738105939b57` | .595 | .510 |
| diversification | 2 | 2 | `50b660ade138` | `2d657efbe55e` | `8f0be935e99f` | `a06d1ba69a20` | `de4f60ea9232` | .595 | .430 |
| diversification | 5 | 5 | `c15783919b55` | `7bfda0a0d19d` | `a3342e22a42f` | `b0219be84907` | `5d6bd491d998` | .595 | .485 |
| diversification | 10 | 10 | `59f5c800677b` | `e2e355607b32` | `cca069afea7d` | `15d649f0f981` | `dc343b58ab36` | .595 | .580 |
| diversification | 20 | 16 | `b61323835314` | `a2843d627869` | `1cea8632e66a` | `ce7e6dc653a9` | `be164e9a6124` | .595 | .590 |
| diversification | 50 | 50 | `f79a31c6ed73` | `afe26d6b8194` | `c188cfe8f618` | `3eb6a3c8a62a` | `e7d2a425a6ff` | .595 | .535 |
| diversification | 100 | 5 | `e95e4077a0af` | `7af9bd50707c` | `1666fe350348` | `fe82d732cec8` | `c258e9bfaced` | .595 | .480 |
| incoming | 1 | 1 | `d52a10baec81` | `420638c51e74` | `464e2dfea057` | `fb519c50ef92` | `738105939b57` | .595 | .510 |
| incoming | 2 | 2 | `5946994b286c` | `3f294f3c5fb3` | `d0953e37b1dc` | `fb519c50ef92` | `738105939b57` | .595 | .510 |
| incoming | 5 | 2 | `ecccc35530cf` | `3e11d15f9cc0` | `0a8b6d4e79cc` | `fb519c50ef92` | `738105939b57` | .595 | .510 |
| incoming | 10 | 1 | `ff1d45ab8fee` | `c3522121c977` | `123e307ab794` | `fb519c50ef92` | `738105939b57` | .595 | .510 |
| incoming | 20 | 1 | `5f4f8a434164` | `4083df38ebff` | `9ae8d4052e8c` | `fb519c50ef92` | `738105939b57` | .595 | .510 |
| incoming | 50 | 2 | `f6aec3179240` | `e0f77f8ccd9b` | `e178337aa0be` | `fb519c50ef92` | `738105939b57` | .595 | .510 |
| incoming | 100 | 1 | `2dc4bfa1556a` | `38af2280091a` | `2e20c4611681` | `fb519c50ef92` | `738105939b57` | .595 | .510 |
| outgoing | 1 | 1 | `6d36b004f94c` | `cc543459ef18` | `d2a77b8a50b9` | `9a2e8c0f4946` | `ca0ce046c016` | .595 | .665 |
| outgoing | 2 | 1 | `6c816c58a3c3` | `4271ca1afe2a` | `11da345c7d04` | `9a2e8c0f4946` | `ca0ce046c016` | .595 | .665 |
| outgoing | 5 | 1 | `e7bfea24e0b6` | `4403ec8edff8` | `cb12e6dbb617` | `9a2e8c0f4946` | `ca0ce046c016` | .595 | .665 |
| outgoing | 10 | 8 | `18defe34982b` | `d0a0c3b78e4f` | `33aab224d20f` | `9a2e8c0f4946` | `ca0ce046c016` | .595 | .665 |
| outgoing | 20 | 2 | `ebf4f5a7466f` | `cbaf85d635b2` | `10626ccc0f88` | `9a2e8c0f4946` | `ca0ce046c016` | .595 | .665 |
| outgoing | 50 | 1 | `18451223e15a` | `c52369cd4db0` | `fb4b3903b590` | `9a2e8c0f4946` | `ca0ce046c016` | .595 | .665 |
| outgoing | 100 | 2 | `491f4d8399f1` | `dd4ecd1f86df` | `43bab58754b3` | `9a2e8c0f4946` | `ca0ce046c016` | .595 | .665 |
| value | 1 | 1 | `0fd07b3fa6f9` | `c7dd87f4af77` | `8633e517b1bf` | `fb519c50ef92` | `738105939b57` | .595 | .510 |
| value | 2 | 2 | `aa69d40219f3` | `a0fea363f00c` | `3a1f662517fa` | `fe82d732cec8` | `c258e9bfaced` | .595 | .480 |
| value | 5 | 5 | `26aaa798cfb0` | `bbce74d20b60` | `335e876e9ef2` | `fe82d732cec8` | `c258e9bfaced` | .595 | .480 |
| value | 10 | 8 | `fc18c7e174d0` | `54276d1d359b` | `3f0468f6c598` | `fe82d732cec8` | `c258e9bfaced` | .595 | .480 |
| value | 20 | 7 | `d31500938a74` | `2c990063cbbb` | `ad06170edb7f` | `fe82d732cec8` | `c258e9bfaced` | .595 | .480 |
| value | 50 | 50 | `b9227855cca4` | `9d052d1340e6` | `aa3c54b264cc` | `fe82d732cec8` | `c258e9bfaced` | .595 | .480 |
| value | 100 | 36 | `2064f7937ca6` | `3949c7605d2d` | `bef4a57b1c7b` | `fe82d732cec8` | `c258e9bfaced` | .595 | .480 |

This target demonstrates the failure mode directly. Incoming budgets generate 1--2 distinct transaction rows, and outgoing budget 10 generates 8 rows, yet each family has one invariant WL document and embedding. Value budgets 2--100 have different raw transactions and attributed edge hashes but one invariant WL document and embedding.

## Aggregate clean-to-adversarial changes

The “prediction changed” figure below uses the predictions saved by the original experiment. Recomputed prediction/probability columns are retained separately in the CSV because cross-process Gensim inference is not reproducible.

| Stage | Changed configurations | Percentage |
|---|---:|---:|
| Generated transaction set nonempty / changed from clean | 29,820 / 29,820 | 100.000% |
| TN attributed edge list | 29,820 / 29,820 | 100.000% |
| Temporal-TSGN attributed edge list | 29,820 / 29,820 | 100.000% |
| WL document | 29,820 / 29,820 | 100.000% |
| Frozen-vocabulary WL document | 29,820 / 29,820 | 100.000% |
| Inferred embedding (same audit process) | 29,820 / 29,820 | 100.000% |
| Saved class prediction | 12,939 / 29,820 | 43.390% |
| Saved phishing probability | 29,297 / 29,820 | 98.246% |

These clean-to-adversarial percentages show that the attack pipeline is not returning the clean object unchanged. They do not contradict a flat budget curve: every attacked graph can differ from clean while budgets 2, 5, 10, 20, 50, and 100 collapse to the same attacked representation.

## Consecutive-budget collapse

Percentages exclude budget 1 and compare each configuration with the preceding tested budget for the same address and operator.

| Operator | Raw generated rows identical | TN topology identical | Temporal topology identical | WL document identical | Embedding identical | Probability identical |
|---|---:|---:|---:|---:|---:|---:|
| incoming | 0.000% | 99.883% | 100.000% | 100.000% | 100.000% | 100.000% |
| outgoing | 0.000% | 99.883% | 100.000% | 100.000% | 100.000% | 100.000% |
| value | 0.000% | 37.363% | 37.383% | 83.333% | 83.333% | 83.549% |
| diversification | 0.000% | 5.497% | 5.497% | 8.803% | 8.803% | 10.876% |
| combined | 0.000% | 4.636% | 4.656% | 7.649% | 7.649% | 9.781% |

The saved conditional ASR has exactly one unique value across all seven budgets for incoming (0.440141) and outgoing (0.357981). Value has two values: 0.440141 at budget 1 and 0.491784 at every budget from 2 through 100. Diversification and combined do not have flat ASR and therefore serve as internal controls against a blanket stale-result/cache explanation.

## Cache-key audit

No graph, WL-document, inferred-embedding, or prediction cache exists in `run_graph2vec_behavior_attacks.py`.

| Potential key component | Generation RNG | Graph/WL/embedding/prediction cache |
|---|---|---|
| address | Included | No production cache exists |
| operator | Included | No production cache exists |
| budget | Included | No production cache exists |
| generated transaction hash | Not used; generation occurs before inference | No production cache exists |
| clean/adversarial flag | Not used | No production cache exists |

The transaction generator's deterministic RNG payload includes seed, address, model-independence key, operator, strategy, budget, time mode, and allocation mode (`run_behavior_attacks.py`, lines 817--826). The inference seed includes scope and the complete ordered WL-document SHA-256 (`run_graph2vec_behavior_attacks.py`, lines 443--448). It intentionally omits address/operator/budget because the detector input is the graph-derived WL document. Two configurations with the same document should receive the same embedding; adding metadata to the detector seed would spuriously make identical graph inputs different.

## Source-level evidence

1. **Repeated-edge collapse.** `build_tn_graph()` creates `nx.DiGraph` and calls `add_edge(from, to, ...)` for every row (`run_tsgn_behavior_attacks.py`, lines 288--301). A later repeated pair overwrites the prior pair's attributes.
2. **One auxiliary address for O1/O2.** Non-diversification attacks set `auxiliary_limit=1`, and `auxiliary(False)` always returns `auxiliary_pool[0]` (`run_behavior_attacks.py`, lines 842--867).
3. **Budget is only a maximum under benign sampling.** The sampled benign count is clipped with `min(budget, sampled_count)` (`run_behavior_attacks.py`, lines 663--683). Average incoming generated counts rise only from 1.000 at budget 1 to 7.271 at budget 100; outgoing rises to 9.576.
4. **Weights and timestamps are ignored by WL.** `wl_subtree_tokens()` converts to undirected, initializes labels from unweighted degree, and hashes neighbor labels only (`run_graph2vec_behavior_attacks.py`, lines 320--337). No edge attribute appears.
5. **Frozen-vocabulary OOV loss.** Training uses `min_count=5` (`run_graph2vec_behavior_attacks.py`, lines 392--407; metadata confirms 5). Across the audit only 28.71% of newly introduced distinct WL tokens are in the corresponding frozen vocabulary. By operator: incoming 57.59%, outgoing 28.76%, value 24.28%, diversification 27.47%, combined 26.62%.
6. **No stale adversarial graph.** The production loop appends generated rows, verifies historical rows, calls `infer_address()` on the new history, and then scores that vector (`run_graph2vec_behavior_attacks.py`, lines 1026--1078).
7. **Inference reproducibility defect.** `infer_tokens()` seeds `model.random` from the WL digest (`run_graph2vec_behavior_attacks.py`, lines 443--454), but Gensim 4.3.3 `pseudorandom_weak_vector()` initializes the document vector with `hash(seed_string)` (`gensim/models/keyedvectors.py`, line 2091). Python salts this built-in hash per process unless `PYTHONHASHSEED` is fixed before process startup.

## Classification of candidate causes

| Candidate | Finding |
|---|---|
| Implementation bug | **Yes, two relevant design/implementation defects:** repeated-edge multiplicity is discarded before Graph2Vec, and cross-process inference is not reproducible. The former directly causes the budget plateau; the latter makes saved probabilities non-replayable. |
| Caching issue | **No.** There is no production graph/embedding/prediction cache, and diversification/combined vary across budgets. |
| Graph collapse | **Yes; primary cause.** Many generated rows collapse to one or two simple directed pairs. |
| Graph2Vec ignoring edge weights | **Yes; primary reinforcement.** Values and timestamps that remain as edge attributes never enter WL. |
| OOV token loss | **Yes; secondary.** Most new token types are OOV, but known-token documents still change from clean for all attacks. |
| Real model behavior | **Partly.** RandomForest thresholding naturally leaves many changed embeddings in the same class. However, the exact flatness across budgets is already determined upstream by identical WL documents, so it should not be interpreted as empirical robustness to larger transaction budgets. |

## Final answer

Flat incoming/outgoing/value ASR is principally a **graph-representation collapse**, not a cache bug and not convincing evidence of true model robustness. The simple TN discards repeated-edge multiplicity; the attack often reuses one counterparty; and unweighted WL discards value/timestamp attributes. OOV loss further weakens sensitivity. Separately, the current inference seeding has a genuine cross-process reproducibility bug, so the saved probability values cannot be exactly regenerated from the checkpoint without recreating the original process hash seed.
