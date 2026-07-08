# Section 5.3 Feature–Operator Mapping and Feasible Targets

Class statistics and SHAP rankings use the **train** split.
The analysis maps features only to O1–O4 and does not generate transactions.

## Operator definitions

- O1: Incoming manipulation
- O2: Outgoing manipulation
- O3: Interaction diversification
- O4: Value adjustment

## xgboost: top SHAP features

- Rank 1: `average_number_of_incoming_transactions_per_day_normal` (importance=0.0587).
- Rank 2: `time_since_first_until_last_transaction_all` (importance=0.0509).
- Rank 3: `average_number_of_incoming_transactions_per_day_all` (importance=0.0492).
- Rank 4: `average_time_between_incoming_transactions_all` (importance=0.0364).
- Rank 5: `maximum_amount_ever_received_all` (importance=0.0340).
- Rank 6: `proportion_of_amount_sent_by_normal_transactions_out_of_all_amount_transferred` (importance=0.0326).
- Rank 7: `proportion_of_unique_incoming_addresses_out_of_all_incoming_transactions_normal` (importance=0.0316).
- Rank 8: `minimum_amount_ever_received_normal` (importance=0.0288).
- Rank 9: `proportion_of_unique_incoming_addresses_out_of_all_incoming_transactions_all` (importance=0.0238).
- Rank 10: `average_time_between_incoming_transactions_normal` (importance=0.0232).

## xgboost: feasible attack targets

- `average_number_of_incoming_transactions_per_day_normal` → O1; direction=decrease, attackability=0.0147.
- `time_since_first_until_last_transaction_all` → O1;O2 [constrained_temporal]; direction=increase, attackability=0.0127.
- `average_number_of_incoming_transactions_per_day_all` → O1; direction=decrease, attackability=0.0123.
- `average_time_between_incoming_transactions_all` → O1 [constrained_temporal]; direction=increase, attackability=0.0091.
- `proportion_of_amount_sent_by_normal_transactions_out_of_all_amount_transferred` → O2;O4; direction=decrease, attackability=0.0082.
- `proportion_of_unique_incoming_addresses_out_of_all_incoming_transactions_normal` → O3; direction=increase, attackability=0.0079.
- `proportion_of_unique_incoming_addresses_out_of_all_incoming_transactions_all` → O3; direction=increase, attackability=0.0059.
- `average_time_between_incoming_transactions_normal` → O1 [constrained_temporal]; direction=increase, attackability=0.0058.
- `minimum_amount_ever_sent_normal` → O2;O4; direction=decrease, attackability=0.0056.
- `proportion_of_unique_outgoing_addresses_out_of_all_outgoing_transactions_normal` → O3; direction=decrease, attackability=0.0055.

## xgboost: features constrained by immutable history

- `average_number_of_incoming_transactions_per_day_normal`: partially_controllable.
- `time_since_first_until_last_transaction_all`: one_way_controllable.
- `average_number_of_incoming_transactions_per_day_all`: partially_controllable.
- `average_time_between_incoming_transactions_all`: partially_controllable.
- `maximum_amount_ever_received_all`: one_way_controllable; desired direction is infeasible or unclear.
- `proportion_of_amount_sent_by_normal_transactions_out_of_all_amount_transferred`: partially_controllable.
- `proportion_of_unique_incoming_addresses_out_of_all_incoming_transactions_normal`: partially_controllable.
- `minimum_amount_ever_received_normal`: one_way_controllable; desired direction is infeasible or unclear.
- `proportion_of_unique_incoming_addresses_out_of_all_incoming_transactions_all`: partially_controllable.
- `average_time_between_incoming_transactions_normal`: partially_controllable.

## lightgbm: top SHAP features

- Rank 1: `average_number_of_incoming_transactions_per_day_normal` (importance=0.0690).
- Rank 2: `average_number_of_incoming_transactions_per_day_all` (importance=0.0506).
- Rank 3: `time_since_first_until_last_transaction_all` (importance=0.0428).
- Rank 4: `maximum_amount_ever_received_all` (importance=0.0399).
- Rank 5: `proportion_of_unique_incoming_addresses_out_of_all_incoming_transactions_normal` (importance=0.0345).
- Rank 6: `average_time_between_incoming_transactions_normal` (importance=0.0332).
- Rank 7: `total_number_of_incoming_transactions_normal` (importance=0.0308).
- Rank 8: `average_time_between_incoming_transactions_all` (importance=0.0302).
- Rank 9: `time_since_first_until_last_transaction_normal` (importance=0.0282).
- Rank 10: `minimum_amount_ever_sent_normal` (importance=0.0257).

## lightgbm: feasible attack targets

- `average_number_of_incoming_transactions_per_day_normal` → O1; direction=decrease, attackability=0.0172.
- `average_number_of_incoming_transactions_per_day_all` → O1; direction=decrease, attackability=0.0126.
- `time_since_first_until_last_transaction_all` → O1;O2 [constrained_temporal]; direction=increase, attackability=0.0107.
- `proportion_of_unique_incoming_addresses_out_of_all_incoming_transactions_normal` → O3; direction=increase, attackability=0.0086.
- `average_time_between_incoming_transactions_normal` → O1 [constrained_temporal]; direction=increase, attackability=0.0083.
- `average_time_between_incoming_transactions_all` → O1 [constrained_temporal]; direction=increase, attackability=0.0075.
- `time_since_first_until_last_transaction_normal` → O1;O2 [constrained_temporal]; direction=increase, attackability=0.0070.
- `minimum_amount_ever_sent_normal` → O2;O4; direction=decrease, attackability=0.0064.
- `proportion_of_amount_sent_by_normal_transactions_out_of_all_amount_transferred` → O2;O4; direction=decrease, attackability=0.0061.
- `proportion_of_unique_incoming_addresses_out_of_all_incoming_transactions_all` → O3; direction=increase, attackability=0.0061.

## lightgbm: features constrained by immutable history

- `average_number_of_incoming_transactions_per_day_normal`: partially_controllable.
- `average_number_of_incoming_transactions_per_day_all`: partially_controllable.
- `time_since_first_until_last_transaction_all`: one_way_controllable.
- `maximum_amount_ever_received_all`: one_way_controllable; desired direction is infeasible or unclear.
- `proportion_of_unique_incoming_addresses_out_of_all_incoming_transactions_normal`: partially_controllable.
- `average_time_between_incoming_transactions_normal`: partially_controllable.
- `total_number_of_incoming_transactions_normal`: controllable; desired direction is infeasible or unclear.
- `average_time_between_incoming_transactions_all`: partially_controllable.
- `time_since_first_until_last_transaction_normal`: one_way_controllable.
- `minimum_amount_ever_sent_normal`: one_way_controllable.

## Recommended operator priority for Section 5.4

1. **O1 Incoming manipulation** (aggregate attackability=0.1184)
2. **O2 Outgoing manipulation** (aggregate attackability=0.0891)
3. **O3 Interaction diversification** (aggregate attackability=0.0394)
4. **O4 Value adjustment** (aggregate attackability=0.0177)

For features mapped to multiple operators, aggregate importance and attackability are divided equally across those operators to avoid double counting.
