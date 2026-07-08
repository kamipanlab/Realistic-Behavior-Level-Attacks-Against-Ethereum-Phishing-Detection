# Final scientific audit: topology-aware supplementary Graph2Vec attack

## Audit basis

This audit used only completed experiment artifacts. No attack was regenerated, no model was retrained, and no production code was modified.

- Full topology-aware result: 28,595 rows = 817 clean-correct phishing targets × 5 operators × 7 budgets.
- Every operator-budget group contains exactly 817 targets.
- All 28,595 rows have `evaluation_success=True` and `topology_aware_auxiliary=True`.
- The generated-transaction file contains 190,331 appended transactions.
- Clean detector performance in this run: accuracy 0.6871, phishing recall 0.6304, phishing F1 0.6438, ROC-AUC 0.7456.

## Q1. Did topology change as budget increased?

Yes, but the amount of growth depends strongly on the operator and saturates because budget is a maximum and auxiliary counts are benign-sampled.

| Operator | Budget | Aux | New TN nodes | New TN edges | New T-TSGN nodes | New T-TSGN edges | WL changes | OOV frac. | Cond. ASR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| combined | 1 | 1.000 | 1.262 | 1.000 | 1.000 | 1.000 | 263.023 | 0.123 | 0.420 |
| combined | 2 | 2.000 | 2.262 | 2.000 | 2.000 | 52.088 | 564.162 | 0.169 | 0.373 |
| combined | 5 | 3.075 | 3.337 | 3.290 | 3.290 | 42.492 | 580.901 | 0.195 | 0.430 |
| combined | 10 | 3.692 | 3.953 | 4.493 | 4.493 | 74.583 | 583.435 | 0.240 | 0.435 |
| combined | 20 | 3.763 | 4.024 | 5.106 | 5.106 | 84.661 | 583.464 | 0.256 | 0.446 |
| combined | 50 | 4.026 | 4.288 | 5.709 | 5.709 | 89.417 | 590.541 | 0.259 | 0.401 |
| combined | 100 | 3.940 | 4.202 | 5.634 | 5.634 | 111.181 | 587.437 | 0.256 | 0.422 |
| diversification | 1 | 1.000 | 1.262 | 1.000 | 1.000 | 1.000 | 263.023 | 0.123 | 0.420 |
| diversification | 2 | 2.000 | 2.262 | 2.000 | 2.000 | 23.824 | 572.144 | 0.172 | 0.447 |
| diversification | 5 | 3.108 | 3.370 | 3.286 | 3.286 | 36.983 | 576.020 | 0.194 | 0.452 |
| diversification | 10 | 3.769 | 4.031 | 4.293 | 4.293 | 56.245 | 588.842 | 0.225 | 0.419 |
| diversification | 20 | 3.841 | 4.103 | 4.547 | 4.547 | 57.834 | 587.826 | 0.222 | 0.433 |
| diversification | 50 | 4.094 | 4.356 | 4.968 | 4.968 | 65.318 | 591.763 | 0.225 | 0.424 |
| diversification | 100 | 4.209 | 4.471 | 5.094 | 5.094 | 67.517 | 593.155 | 0.225 | 0.414 |
| incoming | 1 | 1.000 | 1.262 | 1.000 | 1.000 | 1.000 | 263.023 | 0.123 | 0.420 |
| incoming | 2 | 1.547 | 1.809 | 1.547 | 1.547 | 1.547 | 267.400 | 0.121 | 0.442 |
| incoming | 5 | 1.785 | 2.047 | 1.785 | 1.785 | 1.785 | 269.300 | 0.122 | 0.435 |
| incoming | 10 | 1.800 | 2.062 | 1.800 | 1.800 | 1.800 | 269.427 | 0.120 | 0.432 |
| incoming | 20 | 1.870 | 2.132 | 1.870 | 1.870 | 1.870 | 269.985 | 0.121 | 0.415 |
| incoming | 50 | 1.919 | 2.181 | 1.919 | 1.919 | 1.919 | 270.377 | 0.121 | 0.430 |
| incoming | 100 | 1.935 | 2.197 | 1.935 | 1.935 | 1.935 | 270.504 | 0.121 | 0.425 |
| outgoing | 1 | 1.000 | 1.262 | 1.000 | 1.000 | 23.087 | 564.813 | 0.147 | 0.370 |
| outgoing | 2 | 1.716 | 1.978 | 1.716 | 1.716 | 44.341 | 561.518 | 0.166 | 0.376 |
| outgoing | 5 | 2.235 | 2.497 | 2.235 | 2.235 | 63.733 | 574.771 | 0.170 | 0.375 |
| outgoing | 10 | 2.381 | 2.643 | 2.381 | 2.381 | 58.545 | 570.722 | 0.168 | 0.357 |
| outgoing | 20 | 2.529 | 2.791 | 2.529 | 2.529 | 56.312 | 572.979 | 0.172 | 0.364 |
| outgoing | 50 | 2.651 | 2.913 | 2.651 | 2.651 | 56.250 | 575.422 | 0.178 | 0.351 |
| outgoing | 100 | 2.613 | 2.875 | 2.613 | 2.613 | 82.155 | 572.781 | 0.172 | 0.365 |
| value | 1 | 1.000 | 1.262 | 1.000 | 1.000 | 1.000 | 263.023 | 0.123 | 0.420 |
| value | 2 | 2.000 | 2.262 | 2.000 | 2.000 | 23.824 | 572.144 | 0.172 | 0.447 |
| value | 5 | 2.994 | 3.256 | 3.182 | 3.182 | 36.033 | 574.441 | 0.191 | 0.463 |
| value | 10 | 3.725 | 3.987 | 4.241 | 4.241 | 58.683 | 587.963 | 0.223 | 0.405 |
| value | 20 | 4.016 | 4.278 | 4.778 | 4.778 | 60.436 | 592.093 | 0.224 | 0.422 |
| value | 50 | 4.087 | 4.349 | 4.978 | 4.978 | 71.175 | 589.853 | 0.222 | 0.408 |
| value | 100 | 4.093 | 4.355 | 5.005 | 5.005 | 62.398 | 592.901 | 0.226 | 0.425 |

Clean-to-adversarial visibility checks across all samples:

- New TN nodes > 0: 100%.
- New TN edges > 0: 100%.
- New Temporal-TSGN nodes > 0: 100%.
- New Temporal-TSGN edges > 0: 99.745%.
- WL token change count > 0: 100%.
- More than one unique auxiliary address: 73.051% of all configurations.

At budget 100, average unique auxiliaries are 1.94 incoming, 2.61 outgoing, 4.21 diversification, 4.09 value, and 3.94 combined. Thus the original always-one-auxiliary topology collapse was removed, especially for diversification/value/combined. Growth nevertheless saturates: average actual transactions at budget 100 are only 7.33–18.06 and average auxiliaries only 1.94–4.21.

The requested plots are in `graph2vec_topology_figures.pdf/png`. All x-axes use the actual maximum budgets on a logarithmic scale.

## Q2. Is ASR still approximately flat?

Yes. No operator has a statistically significant positive ASR–budget trend.

| Operator | Pearson r | Pearson p | Spearman rho | Spearman p | Slope per budget tx | Regression p | Significant positive? |
|---|---:|---:|---:|---:|---:|---:|---|
| combined | 0.052 | 0.912 | 0.250 | 0.589 | 0.000034 | 0.912 | no |
| diversification | -0.559 | 0.193 | -0.429 | 0.337 | -0.000225 | 0.193 | no |
| incoming | -0.228 | 0.623 | -0.286 | 0.535 | -0.000057 | 0.623 | no |
| outgoing | -0.407 | 0.364 | -0.643 | 0.119 | -0.000099 | 0.364 | no |
| value | -0.286 | 0.535 | -0.179 | 0.702 | -0.000163 | 0.535 | no |

Only combined has a positive fitted slope, and it is essentially zero with p=0.912. The other four slopes are negative. The seven budget-level observations per operator provide limited statistical power, so “no evidence of increase” is the correct conclusion; “proof of no effect” is too strong.

## Q3. Is topology growth correlated with attack success?

Pooled across all 28,595 attacked samples:

| Predictor | Outcome | Pearson r | Spearman rho |
|---|---|---:|---:|
| Unique auxiliary addresses | success | -0.042 | -0.009 |
| Unique auxiliary addresses | probability drop | -0.002 | 0.032 |
| Unique auxiliary addresses | adversarial phishing probability | 0.032 | -0.029 |
| New TN nodes | success | 0.072 | 0.253 |
| New TN nodes | probability drop | 0.166 | 0.334 |
| New TN nodes | adversarial phishing probability | -0.094 | -0.317 |
| New TN edges | success | -0.044 | -0.005 |
| New TN edges | probability drop | -0.001 | 0.037 |
| New TN edges | adversarial phishing probability | 0.029 | -0.037 |
| New Temporal nodes | success | -0.044 | -0.005 |
| New Temporal nodes | probability drop | -0.001 | 0.037 |
| New Temporal nodes | adversarial phishing probability | 0.029 | -0.037 |
| New Temporal edges | success | -0.083 | -0.330 |
| New Temporal edges | probability drop | -0.106 | -0.334 |
| New Temporal edges | adversarial phishing probability | 0.066 | 0.311 |
| WL token changes | success | -0.113 | -0.595 |
| WL token changes | probability drop | -0.146 | -0.651 |
| WL token changes | adversarial phishing probability | 0.089 | 0.570 |
| OOV fraction | success | -0.347 | -0.387 |
| OOV fraction | probability drop | -0.472 | -0.471 |
| OOV fraction | adversarial phishing probability | 0.250 | 0.293 |

The direct resource variables—unique auxiliaries, TN edges, and Temporal nodes—have near-zero pooled correlations with success and probability drop. Larger OOV fraction is moderately associated with *lower* success and lower probability drop. Larger WL-change counts are also negatively associated with success.

These pooled correlations are descriptive, not causal. Every target contributes 35 observations, and clean graph size/account susceptibility confound the pooled relationships. After demeaning within each address and operator, success correlations are small: unique auxiliaries Pearson/Spearman = -0.083/-0.038; TN edges = -0.094/-0.037; Temporal edges = 0.007/0.003; WL changes = 0.013/-0.122; OOV fraction = -0.011/-0.024. This controlled descriptive check likewise provides no positive topology-growth/success relationship.

All coefficients and p-values, including pooled, per-operator, within-address, and within-address/operator variants, are saved in `graph2vec_topology_correlations.csv`. Several pooled p-values underflow to zero because n=28,595; effect size and repeated-measures dependence matter more than nominal significance.

## Q4. Did Graph2Vec observe the new topology?

The completed artifacts establish the following:

| Check | Result |
|---|---:|
| Adversarial graph/WL recomputation executed | 28,595/28,595 (100%) |
| WL document changed | 28,595/28,595 (100%) |
| Inferred embedding changed | Not directly identifiable from saved results |
| Phishing probability changed | 28,106/28,595 (98.290%) |
| Predicted label changed | 11,828/28,595 (41.364%) |

The execution path rebuilds TN and Temporal-TSGN WL tokens, calls frozen `infer_vector()` separately for TN and Temporal-TSGN, concatenates the vectors, and scores that vector for every attack row. The metadata records identical Doc2Vec fingerprints before inference, after clean inference, and after all adversarial inference; thus inference did not update the frozen models.

However, embeddings or embedding hashes were not saved. Therefore the exact fraction of changed embeddings cannot be scientifically reported from the completed experiment alone. A 100% WL-input change and 98.29% probability change are strong indirect evidence, but they are not a substitute for an embedding-hash comparison. This audit deliberately did not rerun inference to fill that evidentiary gap.

## Q5. Is remaining robustness more likely Graph2Vec behavior than generator failure?

### Graph collapse

The original single-auxiliary collapse is not a sufficient explanation for the supplementary result. At budget 100, TN edge growth averages 1.94–5.63 and Temporal-TSGN node growth averages 1.94–5.63. Every sample changes TN edges and WL tokens. Nevertheless, topology growth is bounded and plateaus at benign-sampled auxiliary counts; the experiment does not test arbitrary growth to 100 unique nodes.

### Cache

No cache explanation is supported. Every completed row was evaluated successfully, the code rebuilds adversarial graph tokens and calls inference inside the configuration loop, 98.29% of probabilities differ from clean, and operator/budget probabilities are not stale copies.

### Repeated-edge overwrite

Repeated `DiGraph` edges are still overwritten when multiple transactions reuse an auxiliary. At budget 100, actual generated transactions average 7.33–18.06 while unique auxiliaries average 1.94–4.21. Thus multiplicity is still partly lost. It cannot explain the whole result because distinct TN edge/node and WL-document growth is directly measured, but it remains a sensitivity ceiling.

### Frozen Doc2Vec and OOV behavior

Frozen Doc2Vec is behaving as designed for leakage-free inductive evaluation; it is not an attack-generator bug. It is, however, a plausible model-level mechanism for robustness. Average adversarial OOV fraction reaches approximately 0.12–0.26, and OOV fraction correlates negatively with success (Pearson -0.347, Spearman -0.387) and probability drop (-0.472/-0.471). New topology that maps to OOV WL tokens cannot be fully exploited by the frozen representation.

### Implementation bug

The result files show no evidence that a stale graph, cache, unchanged probability, or failed evaluation caused the flat trend. They cannot prove the absence of all implementation defects. Two limitations remain relevant:

1. Embedding hashes were not logged, so the embedding-change fraction is unverifiable.
2. The main and topology-aware runs have 852 versus 817 clean-correct phishing targets. Their saved fitted TN/Temporal Doc2Vec fingerprints and learned PCA/scaler/RF arrays are identical, but clean inductive inference occurred in separate processes. Because Gensim initialization depends on Python's process hash unless `PYTHONHASHSEED` is controlled, direct main-versus-supplementary ASR differences are not a perfectly controlled paired comparison.

On the 807 addresses eligible in both Graph2Vec runs, average topology-aware minus main ASR is +0.016 incoming, -0.006 outgoing, -0.013 diversification, -0.033 value, and -0.002 combined. Thus topology-aware attacks do not show a systematic ASR increase even after aligning targets, but process-level inference remains a disclosure requirement.

## Reviewer-style conclusion

The core scientific observation is supported: the supplementary attack created measurable new nodes, edges, Temporal-TSGN structure, and WL-token changes, yet no operator exhibited a significant positive relationship between budget and conditional ASR. The data rule out the original always-one-auxiliary graph collapse as the *sole* explanation for the flat Graph2Vec budget curves.

The proposed claim is nevertheless **not fully supported as written**:

> “The topology-aware supplementary attack substantially increases graph-topology changes, yet Graph2Vec robustness remains largely unchanged. Therefore the limited ASR growth is unlikely to be an artifact of the original attack generator.”

“Substantially” is accurate for diversification, value, and combined topology, but less so for incoming/outgoing WL visibility. The final causal sentence is too strong because auxiliary growth itself saturates, repeated-edge multiplicity remains compressed, embeddings were not logged, and clean inference was performed in separate processes for the main and supplementary experiments.

A reviewer-safe claim is:

> “The topology-aware supplementary attack increased observed TN and Temporal-TSGN topology and changed WL documents for every evaluated sample. Across the tested benign-sampled topology range, none of the five operators showed a significant positive ASR–budget trend. This indicates that the original single-auxiliary graph collapse is not the sole explanation for the limited Graph2Vec ASR growth, while frozen-vocabulary OOV behavior and bounded topology growth remain important limitations.”

This wording is quantitatively supported by the completed experiment without claiming intrinsic Graph2Vec robustness beyond the tested attack range.
