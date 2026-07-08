# Topology-aware supplementary attack

The topology-aware attack is a supplementary sensitivity experiment. It is not the main threat model. The main attack reuses limited auxiliary accounts to reflect realistic attacker resource constraints, while the topology-aware variant deliberately increases the number of auxiliary counterparties to test whether graph representation models become vulnerable when topology changes are introduced.

- Transaction budget remains the maximum number of generated transactions.
- Counts, directions, timestamps, values, and intervals use the main benign-sampling generator and training-benign distributions only.
- Only auxiliary-address allocation is deliberately diversified.
- Every auxiliary address is deterministic under the seed and absent from the clean target graph.
- All transactions remain append-only after the observation timestamp.
- TN and Temporal-TSGN graphs and WL documents are rebuilt before frozen Doc2Vec inference.
- No adversarial graph updates Doc2Vec vocabulary or weights; no 132-feature vector is used.
- Main comparison source: /Users/kamipan/Desktop/galateawang-tsgn-master-https-github-com/outputs/experiments/results/temporal_tsgn_graph2vec_attacks/graph2vec_attack_summary.csv.
