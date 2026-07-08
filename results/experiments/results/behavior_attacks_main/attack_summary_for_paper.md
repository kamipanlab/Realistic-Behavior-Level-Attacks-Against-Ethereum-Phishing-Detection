# Section 5.3 Behavior-Level Evasion Attack Summary

All adversarial vectors were obtained by appending synthetic normal transactions and rerunning the existing 132-feature extractor.
The attacker cannot rewrite historical blockchain records. Therefore, all generated transactions are appended after the original observation timestamp. The inter-arrival times of generated transactions are sampled from benign training accounts.
Timestamp mode for this run: `append_after_observation`.
O4 value adjustment is implemented through those generated transactions, so it can also change transaction-count, ratio, and temporal features as side effects; no final feature value is set directly.

- `budget` (and its explicit alias `requested_budget`) is the maximum allowed number of generated transactions.
- Under `benign_sampling`, the sampled benign behavior may use fewer transactions than the maximum budget; `actual_added_tx_count` records the number actually generated.
Combined attacks are evaluated under equal allocation and guided allocation. Equal allocation is used as a simple baseline, while guided allocation assigns more budget to operators that affect more important or more effective behavioral dimensions.
- `--force_full_budget` was not enabled.

`conditional_ASR` uses correctly classified phishing targets as its denominator, whereas `global_ASR` uses all phishing accounts in the held-out test set. The backward-compatible `ASR` column equals `conditional_ASR`.
Because the eligible subset contains only true phishing accounts, `adv_accuracy` is retained only for compatibility and is numerically equal to `adv_phishing_recall`, not overall test accuracy.

- **Strongest operator:** O2 outgoing (mean conditional ASR=0.485).
- **Cheapest operator by transferred value:** O3 diversification (mean value=7.94243e-18 ETH).
- **Best ASR/transaction-cost tradeoff:** lightgbm / outgoing / not_applicable / budget 1 (conditional ASR=0.395, avg added tx=1.00).

## ASR change with budget

- xgboost / incoming / not_applicable: 0.154 at budget 1 → 0.302 at budget 100.
- xgboost / outgoing / not_applicable: 0.316 at budget 1 → 0.520 at budget 100.
- xgboost / diversification / not_applicable: 0.086 at budget 1 → 0.428 at budget 100.
- xgboost / value / not_applicable: 0.086 at budget 1 → 0.569 at budget 100.
- xgboost / combined / effectiveness_guided: 0.086 at budget 1 → 0.530 at budget 100.
- lightgbm / incoming / not_applicable: 0.210 at budget 1 → 0.367 at budget 100.
- lightgbm / outgoing / not_applicable: 0.395 at budget 1 → 0.538 at budget 100.
- lightgbm / diversification / not_applicable: 0.163 at budget 1 → 0.500 at budget 100.
- lightgbm / value / not_applicable: 0.163 at budget 1 → 0.619 at budget 100.
- lightgbm / combined / effectiveness_guided: 0.163 at budget 1 → 0.567 at budget 100.

## Strategy comparison

Only `benign_sampling` is present in this run; SHAP-guided improvement over fixed and benign_sampling cannot be inferred without running and combining the other strategies.

No historical transaction was deleted or rewritten, and no final feature value was directly edited.
