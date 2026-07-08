# Section 5.2 SHAP feature-importance summary

Primary reporting split: **test**.

## Top features for xgboost

- 1. `average_number_of_incoming_transactions_per_day_normal` (normal; Temporal activity): 0.0589
- 2. `time_since_first_until_last_transaction_all` (all; Temporal activity): 0.0517
- 3. `average_number_of_incoming_transactions_per_day_all` (all; Temporal activity): 0.0478
- 4. `average_time_between_incoming_transactions_all` (all; Temporal activity): 0.0359
- 5. `maximum_amount_ever_received_all` (all; Financial amount): 0.0344
- 6. `proportion_of_amount_sent_by_normal_transactions_out_of_all_amount_transferred` (cross_type_ratio; Amount-type ratio): 0.0335
- 7. `proportion_of_unique_incoming_addresses_out_of_all_incoming_transactions_normal` (normal; Address interaction): 0.0324
- 8. `minimum_amount_ever_received_normal` (normal; Financial amount): 0.0284
- 9. `proportion_of_unique_incoming_addresses_out_of_all_incoming_transactions_all` (all; Address interaction): 0.0239
- 10. `total_number_of_incoming_transactions_all` (all; Transaction activity and direction): 0.0231

## Top features for lightgbm

- 1. `average_number_of_incoming_transactions_per_day_normal` (normal; Temporal activity): 0.0685
- 2. `average_number_of_incoming_transactions_per_day_all` (all; Temporal activity): 0.0494
- 3. `time_since_first_until_last_transaction_all` (all; Temporal activity): 0.0435
- 4. `maximum_amount_ever_received_all` (all; Financial amount): 0.0406
- 5. `proportion_of_unique_incoming_addresses_out_of_all_incoming_transactions_normal` (normal; Address interaction): 0.0351
- 6. `average_time_between_incoming_transactions_normal` (normal; Temporal activity): 0.0321
- 7. `total_number_of_incoming_transactions_normal` (normal; Transaction activity and direction): 0.0304
- 8. `average_time_between_incoming_transactions_all` (all; Temporal activity): 0.0298
- 9. `time_since_first_until_last_transaction_normal` (normal; Temporal activity): 0.0286
- 10. `proportion_of_amount_sent_by_normal_transactions_out_of_all_amount_transferred` (cross_type_ratio; Amount-type ratio): 0.0253

## Shared important features

The models share 7 of their top-10 features: `average_number_of_incoming_transactions_per_day_all`, `average_number_of_incoming_transactions_per_day_normal`, `average_time_between_incoming_transactions_all`, `maximum_amount_ever_received_all`, `proportion_of_amount_sent_by_normal_transactions_out_of_all_amount_transferred`, `proportion_of_unique_incoming_addresses_out_of_all_incoming_transactions_normal`, `time_since_first_until_last_transaction_all`

## Most important scope groups

- xgboost: all=0.4533, normal=0.4458, cross_type_ratio=0.0709, internal=0.0300
- lightgbm: normal=0.4796, all=0.4365, cross_type_ratio=0.0561, internal=0.0278

## Most important semantic categories

- xgboost: Temporal activity=0.4185, Financial amount=0.2620, Transaction activity and direction=0.1246, Address interaction=0.1240, Amount-type ratio=0.0492, Transaction-type ratio=0.0217
- lightgbm: Temporal activity=0.4156, Financial amount=0.2811, Transaction activity and direction=0.1371, Address interaction=0.1101, Amount-type ratio=0.0359, Transaction-type ratio=0.0202

## Cross-model agreement

Spearman rank correlation is 0.9570; top-10 overlap is 7/10. The models rely on **strongly similar** behavioral evidence.
