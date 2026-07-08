#!/usr/bin/env python3
# KamiPan Lab 2026
"""Extract 132 Ethereum account features from complete transaction histories."""

import argparse
import csv
import json
import math
import time
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_CSV = BASE_DIR / "dataset.csv"
DEFAULT_OUTPUT_CSV = BASE_DIR / "dataset_result.csv"
NORMAL_TRANSACTIONS_DIR = BASE_DIR / "normal_transactions"
INTERNAL_TRANSACTIONS_DIR = BASE_DIR / "internal_transactions"
MISSING_FEATURE_VALUE = -1
SCOPE_NAMES = ("normal", "internal", "all")


# These 36 features are calculated independently for normal transactions,
# internal transactions, and the combined normal + internal record history.
BASE_FEATURE_COLUMNS_36 = [
    # Temporal activity features (seconds are the base time unit).
    "average_time_between_incoming_transactions",
    "average_time_between_outgoing_transactions",
    "time_since_first_until_last_transaction",
    "longest_interval_between_two_transactions",
    "shortest_interval_between_two_transactions",
    "average_number_of_transactions_per_day",
    "average_number_of_transactions_per_hour",
    "average_number_of_incoming_transactions_per_day",
    "average_number_of_outgoing_transactions_per_day",
    "average_number_of_incoming_transactions_per_hour",
    "average_number_of_outgoing_transactions_per_hour",

    # Transaction activity and direction features.
    "total_number_of_transactions",
    "total_number_of_incoming_transactions",
    "total_number_of_outgoing_transactions",
    "number_of_reverted_transactions",
    "proportion_of_all_incoming_transactions_out_of_all_transactions",
    "proportion_of_all_outgoing_transactions_out_of_all_transactions",

    # Address interaction features.
    "number_of_unique_incoming_addresses",
    "number_of_unique_outgoing_addresses",
    "proportion_of_unique_incoming_addresses_out_of_all_incoming_transactions",
    "proportion_of_unique_outgoing_addresses_out_of_all_outgoing_transactions",

    # Financial amount features (all amount values and rates use Wei).
    "minimum_amount_ever_received",
    "maximum_amount_ever_received",
    "average_amount_received_for_each_transaction",
    "minimum_amount_ever_sent",
    "maximum_amount_ever_sent",
    "average_amount_sent_for_each_transaction",
    "total_amount_ever_received",
    "total_amount_ever_sent",
    "average_amount_transferred_per_day",
    "average_amount_transferred_per_hour",
    "average_incoming_amount_per_day",
    "average_outgoing_amount_per_day",
    "average_incoming_amount_per_hour",
    "average_outgoing_amount_per_hour",
    "total_amount_transferred_by_outgoing_and_incoming_transactions",
]


# These 24 cross-type ratios are calculated once from normal, internal, and all
# records. They are not repeated for each scope.
RATIO_FEATURE_COLUMNS_24 = [
    # Transaction-type ratios.
    "proportion_of_normal_incoming_transactions_out_of_all_normal_transactions",
    "proportion_of_normal_outgoing_transactions_out_of_all_normal_transactions",
    "proportion_of_normal_transactions_out_of_all_transactions",
    "proportion_of_normal_incoming_transactions_out_of_all_incoming_transactions",
    "proportion_of_normal_incoming_transactions_out_of_all_transactions",
    "proportion_of_normal_outgoing_transactions_out_of_all_outgoing_transactions",
    "proportion_of_normal_outgoing_transactions_out_of_all_transactions",
    "proportion_of_internal_transactions_out_of_all_transactions",
    "proportion_of_internal_incoming_transactions_out_of_all_internal_transactions",
    "proportion_of_internal_outgoing_transactions_out_of_all_internal_transactions",
    "proportion_of_internal_incoming_transactions_out_of_all_incoming_transactions",
    "proportion_of_internal_incoming_transactions_out_of_all_transactions",
    "proportion_of_internal_outgoing_transactions_out_of_all_outgoing_transactions",
    "proportion_of_internal_outgoing_transactions_out_of_all_transactions",

    # Amount-type ratios (unitless; source amounts are in Wei).
    "proportion_of_amount_transferred_by_normal_transactions_out_of_all_amount_transferred",
    "proportion_of_amount_sent_by_normal_transactions_out_of_all_sent_amount",
    "proportion_of_amount_sent_by_normal_transactions_out_of_all_amount_transferred",
    "proportion_of_amount_received_by_normal_transactions_out_of_all_received_amount",
    "proportion_of_amount_received_by_normal_transactions_out_of_all_amount_transferred",
    "proportion_of_amount_transferred_by_internal_transactions_out_of_all_transferred_amount",
    "proportion_of_amount_sent_by_internal_transactions_out_of_all_sent_amount",
    "proportion_of_amount_sent_by_internal_transactions_out_of_all_amount_transferred",
    "proportion_of_amount_received_by_internal_transactions_out_of_all_received_amount",
    "proportion_of_amount_received_by_internal_transactions_out_of_all_transferred_amount",
]


FEATURE_COLUMNS_132 = [
    f"{feature}_{scope}"
    for scope in SCOPE_NAMES
    for feature in BASE_FEATURE_COLUMNS_36
] + RATIO_FEATURE_COLUMNS_24

NORMAL_DEPENDENT_RATIOS = {
    feature for feature in RATIO_FEATURE_COLUMNS_24 if "normal" in feature
}
INTERNAL_DEPENDENT_RATIOS = {
    feature for feature in RATIO_FEATURE_COLUMNS_24 if "internal" in feature
}

if len(BASE_FEATURE_COLUMNS_36) != 36 or len(set(BASE_FEATURE_COLUMNS_36)) != 36:
    raise RuntimeError("BASE_FEATURE_COLUMNS_36 must contain 36 unique names")
if len(RATIO_FEATURE_COLUMNS_24) != 24 or len(set(RATIO_FEATURE_COLUMNS_24)) != 24:
    raise RuntimeError("RATIO_FEATURE_COLUMNS_24 must contain 24 unique names")
if len(FEATURE_COLUMNS_132) != 132 or len(set(FEATURE_COLUMNS_132)) != 132:
    raise RuntimeError("FEATURE_COLUMNS_132 must contain 132 unique names")


def read_transactions_from_file(address, transactions_dir):
    """Read a single response or a paginated Etherscan response."""
    transactions_dir = Path(transactions_dir)
    file_path = transactions_dir / f"{address.lower()}.json"
    if not file_path.exists():
        file_path = transactions_dir / f"{address}.json"
    if not file_path.exists():
        print(f"Missing transaction file: {file_path}")
        return {"result": []}

    with file_path.open("r", encoding="utf-8") as jsonfile:
        transaction_data = json.load(jsonfile)

    if isinstance(transaction_data, dict) and isinstance(transaction_data.get("result"), list):
        return {"result": transaction_data["result"]}
    if isinstance(transaction_data, dict) and isinstance(transaction_data.get("pages"), list):
        results = []
        for page in transaction_data["pages"]:
            if isinstance(page, dict) and isinstance(page.get("result"), list):
                results.extend(page["result"])
        return {"result": results}
    return {"result": []}


def safe_divide(numerator, denominator):
    """Return zero for a real zero denominator, never NaN or infinity."""
    if denominator == 0:
        return 0.0
    try:
        result = float(numerator) / float(denominator)
    except (TypeError, ValueError, OverflowError, ZeroDivisionError):
        return 0.0
    return result if math.isfinite(result) else 0.0


def _transaction_rows(transaction_data):
    if isinstance(transaction_data, list):
        return transaction_data
    if isinstance(transaction_data, dict) and isinstance(transaction_data.get("result"), list):
        return transaction_data["result"]
    return []


def _normalize_address(value):
    return str(value or "").strip().lower()


def _timestamp_seconds(transaction):
    for key in ("timeStamp", "timestamp", "time_stamp", "block_timestamp"):
        value = transaction.get(key)
        if value not in (None, ""):
            break
    else:
        return None

    try:
        timestamp = float(value)
        return timestamp if math.isfinite(timestamp) else None
    except (TypeError, ValueError):
        try:
            timestamp = datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
            return timestamp if math.isfinite(timestamp) else None
        except (TypeError, ValueError, OverflowError):
            return None


def _amount_in_wei(transaction):
    """Read raw Wei fields or convert explicitly named Ether fields to Wei."""
    for key in ("value_eth", "amount_eth", "ether_value"):
        value = transaction.get(key)
        if value not in (None, ""):
            try:
                return Decimal(str(value)) * Decimal(10**18)
            except (InvalidOperation, TypeError, ValueError):
                return Decimal(0)

    raw_value = 0
    for key in ("value", "value_wei", "amount_wei"):
        value = transaction.get(key)
        if value not in (None, ""):
            raw_value = value
            break
    try:
        raw_text = str(raw_value).strip()
        return Decimal(int(raw_text, 16)) if raw_text.lower().startswith("0x") else Decimal(raw_text)
    except (InvalidOperation, TypeError, ValueError, OverflowError):
        return Decimal(0)


def _is_reverted(transaction):
    truthy_error = {"1", "true", "yes", "error", "failed", "failure", "reverted"}
    failed_status = {"0", "0x0", "false", "error", "failed", "failure", "reverted"}
    for key in ("isError", "is_error"):
        if key in transaction and str(transaction[key]).strip().lower() in truthy_error:
            return True
    for key in ("txreceipt_status", "txReceiptStatus", "receipt_status", "status"):
        if key in transaction and str(transaction[key]).strip().lower() in failed_status:
            return True
    error_code = str(transaction.get("errCode", transaction.get("error_code", ""))).strip().lower()
    return error_code not in ("", "0", "none", "null")


def _prepare_transactions(address, transaction_data):
    """Normalize every relevant record; no time filtering or hash merging."""
    target = _normalize_address(address)
    prepared = []
    for transaction in _transaction_rows(transaction_data):
        if not isinstance(transaction, dict):
            continue
        sender = _normalize_address(transaction.get("from"))
        receiver = _normalize_address(transaction.get("to"))
        if not receiver:
            receiver = _normalize_address(transaction.get("contractAddress"))

        incoming = bool(target) and receiver == target
        outgoing = bool(target) and sender == target
        if not incoming and not outgoing:
            continue

        prepared.append(
            {
                "timestamp": _timestamp_seconds(transaction),
                "amount": _amount_in_wei(transaction),
                "incoming": incoming,
                "outgoing": outgoing,
                "sender": sender,
                "receiver": receiver,
                "reverted": _is_reverted(transaction),
            }
        )
    return prepared


def _average_interval(timestamps):
    timestamps = sorted(timestamp for timestamp in timestamps if timestamp is not None)
    if len(timestamps) < 2:
        return 0.0
    intervals = [later - earlier for earlier, later in zip(timestamps, timestamps[1:])]
    return safe_divide(sum(intervals), len(intervals))


def _amount_stats(amounts):
    if not amounts:
        zero = Decimal(0)
        return zero, zero, 0.0, zero
    total = sum(amounts, Decimal(0))
    return min(amounts), max(amounts), safe_divide(total, len(amounts)), total


def _extract_scope_features(transactions, account_age_seconds):
    """Calculate the 36 base features for one transaction scope."""
    if not transactions:
        return {feature: MISSING_FEATURE_VALUE for feature in BASE_FEATURE_COLUMNS_36}

    incoming = [transaction for transaction in transactions if transaction["incoming"]]
    outgoing = [transaction for transaction in transactions if transaction["outgoing"]]
    total_count = len(transactions)
    incoming_count = len(incoming)
    outgoing_count = len(outgoing)

    timestamps = sorted(
        transaction["timestamp"]
        for transaction in transactions
        if transaction["timestamp"] is not None
    )
    span_seconds = timestamps[-1] - timestamps[0] if len(timestamps) >= 2 else 0.0
    span_days = span_seconds / 86400.0
    span_hours = span_seconds / 3600.0
    account_age_days = account_age_seconds / 86400.0
    account_age_hours = account_age_seconds / 3600.0
    intervals = [later - earlier for earlier, later in zip(timestamps, timestamps[1:])]

    incoming_amounts = [transaction["amount"] for transaction in incoming]
    outgoing_amounts = [transaction["amount"] for transaction in outgoing]
    min_received, max_received, avg_received, total_received = _amount_stats(incoming_amounts)
    min_sent, max_sent, avg_sent, total_sent = _amount_stats(outgoing_amounts)
    total_transferred = total_received + total_sent

    unique_incoming = {transaction["sender"] for transaction in incoming if transaction["sender"]}
    unique_outgoing = {transaction["receiver"] for transaction in outgoing if transaction["receiver"]}

    features = {
        # Temporal activity features.
        "average_time_between_incoming_transactions": _average_interval(
            transaction["timestamp"] for transaction in incoming
        ),
        "average_time_between_outgoing_transactions": _average_interval(
            transaction["timestamp"] for transaction in outgoing
        ),
        "time_since_first_until_last_transaction": span_seconds,
        "longest_interval_between_two_transactions": max(intervals) if intervals else 0.0,
        "shortest_interval_between_two_transactions": min(intervals) if intervals else 0.0,
        # Transaction-count rates use the shared age of this account: the
        # frozen observation time minus its earliest normal/internal record.
        # Amount rates below continue to use this scope's active span.
        "average_number_of_transactions_per_day": safe_divide(total_count, account_age_days),
        "average_number_of_transactions_per_hour": safe_divide(total_count, account_age_hours),
        "average_number_of_incoming_transactions_per_day": safe_divide(incoming_count, account_age_days),
        "average_number_of_outgoing_transactions_per_day": safe_divide(outgoing_count, account_age_days),
        "average_number_of_incoming_transactions_per_hour": safe_divide(incoming_count, account_age_hours),
        "average_number_of_outgoing_transactions_per_hour": safe_divide(outgoing_count, account_age_hours),

        # Transaction activity and direction features.
        "total_number_of_transactions": total_count,
        "total_number_of_incoming_transactions": incoming_count,
        "total_number_of_outgoing_transactions": outgoing_count,
        "number_of_reverted_transactions": sum(transaction["reverted"] for transaction in transactions),
        "proportion_of_all_incoming_transactions_out_of_all_transactions": safe_divide(incoming_count, total_count),
        "proportion_of_all_outgoing_transactions_out_of_all_transactions": safe_divide(outgoing_count, total_count),

        # Address interaction features.
        "number_of_unique_incoming_addresses": len(unique_incoming),
        "number_of_unique_outgoing_addresses": len(unique_outgoing),
        "proportion_of_unique_incoming_addresses_out_of_all_incoming_transactions": safe_divide(len(unique_incoming), incoming_count),
        "proportion_of_unique_outgoing_addresses_out_of_all_outgoing_transactions": safe_divide(len(unique_outgoing), outgoing_count),

        # Financial amount features in Wei.
        "minimum_amount_ever_received": min_received,
        "maximum_amount_ever_received": max_received,
        "average_amount_received_for_each_transaction": avg_received,
        "minimum_amount_ever_sent": min_sent,
        "maximum_amount_ever_sent": max_sent,
        "average_amount_sent_for_each_transaction": avg_sent,
        "total_amount_ever_received": total_received,
        "total_amount_ever_sent": total_sent,
        "average_amount_transferred_per_day": safe_divide(total_transferred, span_days),
        "average_amount_transferred_per_hour": safe_divide(total_transferred, span_hours),
        "average_incoming_amount_per_day": safe_divide(total_received, span_days),
        "average_outgoing_amount_per_day": safe_divide(total_sent, span_days),
        "average_incoming_amount_per_hour": safe_divide(total_received, span_hours),
        "average_outgoing_amount_per_hour": safe_divide(total_sent, span_hours),
        "total_amount_transferred_by_outgoing_and_incoming_transactions": total_transferred,
    }
    if set(features) != set(BASE_FEATURE_COLUMNS_36):
        raise AssertionError("Invalid 36-feature scope schema")
    return {feature: features[feature] for feature in BASE_FEATURE_COLUMNS_36}


def _extract_ratio_features(normal, internal):
    """Calculate the 24 cross-type transaction and amount ratios."""
    transactions = normal + internal
    if not transactions:
        return {feature: MISSING_FEATURE_VALUE for feature in RATIO_FEATURE_COLUMNS_24}

    incoming = [transaction for transaction in transactions if transaction["incoming"]]
    outgoing = [transaction for transaction in transactions if transaction["outgoing"]]
    normal_incoming = [transaction for transaction in normal if transaction["incoming"]]
    normal_outgoing = [transaction for transaction in normal if transaction["outgoing"]]
    internal_incoming = [transaction for transaction in internal if transaction["incoming"]]
    internal_outgoing = [transaction for transaction in internal if transaction["outgoing"]]

    normal_received = sum((transaction["amount"] for transaction in normal_incoming), Decimal(0))
    normal_sent = sum((transaction["amount"] for transaction in normal_outgoing), Decimal(0))
    internal_received = sum((transaction["amount"] for transaction in internal_incoming), Decimal(0))
    internal_sent = sum((transaction["amount"] for transaction in internal_outgoing), Decimal(0))
    total_received = normal_received + internal_received
    total_sent = normal_sent + internal_sent
    normal_transferred = normal_received + normal_sent
    internal_transferred = internal_received + internal_sent
    total_transferred = total_received + total_sent

    features = {
        # Transaction-type ratios.
        "proportion_of_normal_incoming_transactions_out_of_all_normal_transactions": safe_divide(len(normal_incoming), len(normal)),
        "proportion_of_normal_outgoing_transactions_out_of_all_normal_transactions": safe_divide(len(normal_outgoing), len(normal)),
        "proportion_of_normal_transactions_out_of_all_transactions": safe_divide(len(normal), len(transactions)),
        "proportion_of_normal_incoming_transactions_out_of_all_incoming_transactions": safe_divide(len(normal_incoming), len(incoming)),
        "proportion_of_normal_incoming_transactions_out_of_all_transactions": safe_divide(len(normal_incoming), len(transactions)),
        "proportion_of_normal_outgoing_transactions_out_of_all_outgoing_transactions": safe_divide(len(normal_outgoing), len(outgoing)),
        "proportion_of_normal_outgoing_transactions_out_of_all_transactions": safe_divide(len(normal_outgoing), len(transactions)),
        "proportion_of_internal_transactions_out_of_all_transactions": safe_divide(len(internal), len(transactions)),
        "proportion_of_internal_incoming_transactions_out_of_all_internal_transactions": safe_divide(len(internal_incoming), len(internal)),
        "proportion_of_internal_outgoing_transactions_out_of_all_internal_transactions": safe_divide(len(internal_outgoing), len(internal)),
        "proportion_of_internal_incoming_transactions_out_of_all_incoming_transactions": safe_divide(len(internal_incoming), len(incoming)),
        "proportion_of_internal_incoming_transactions_out_of_all_transactions": safe_divide(len(internal_incoming), len(transactions)),
        "proportion_of_internal_outgoing_transactions_out_of_all_outgoing_transactions": safe_divide(len(internal_outgoing), len(outgoing)),
        "proportion_of_internal_outgoing_transactions_out_of_all_transactions": safe_divide(len(internal_outgoing), len(transactions)),

        # Amount-type ratios.
        "proportion_of_amount_transferred_by_normal_transactions_out_of_all_amount_transferred": safe_divide(normal_transferred, total_transferred),
        "proportion_of_amount_sent_by_normal_transactions_out_of_all_sent_amount": safe_divide(normal_sent, total_sent),
        "proportion_of_amount_sent_by_normal_transactions_out_of_all_amount_transferred": safe_divide(normal_sent, total_transferred),
        "proportion_of_amount_received_by_normal_transactions_out_of_all_received_amount": safe_divide(normal_received, total_received),
        "proportion_of_amount_received_by_normal_transactions_out_of_all_amount_transferred": safe_divide(normal_received, total_transferred),
        "proportion_of_amount_transferred_by_internal_transactions_out_of_all_transferred_amount": safe_divide(internal_transferred, total_transferred),
        "proportion_of_amount_sent_by_internal_transactions_out_of_all_sent_amount": safe_divide(internal_sent, total_sent),
        "proportion_of_amount_sent_by_internal_transactions_out_of_all_amount_transferred": safe_divide(internal_sent, total_transferred),
        "proportion_of_amount_received_by_internal_transactions_out_of_all_received_amount": safe_divide(internal_received, total_received),
        "proportion_of_amount_received_by_internal_transactions_out_of_all_transferred_amount": safe_divide(internal_received, total_transferred),
    }

    if not normal:
        for feature in NORMAL_DEPENDENT_RATIOS:
            features[feature] = MISSING_FEATURE_VALUE
    if not internal:
        for feature in INTERNAL_DEPENDENT_RATIOS:
            features[feature] = MISSING_FEATURE_VALUE
    return {feature: features[feature] for feature in RATIO_FEATURE_COLUMNS_24}


def _account_age_seconds(transactions, observation_timestamp):
    timestamps = [
        transaction["timestamp"]
        for transaction in transactions
        if transaction["timestamp"] is not None
    ]
    if not timestamps:
        return 0.0
    try:
        observation_timestamp = float(observation_timestamp)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if not math.isfinite(observation_timestamp):
        return 0.0
    return max(0.0, observation_timestamp - min(timestamps))


def extract_account_features(
    address,
    normal_transactions,
    internal_transactions,
    observation_timestamp=None,
):
    """Extract 36 normal + 36 internal + 36 all + 24 ratio features."""
    normal = _prepare_transactions(address, normal_transactions)
    internal = _prepare_transactions(address, internal_transactions)
    scoped_transactions = {
        "normal": normal,
        "internal": internal,
        "all": normal + internal,
    }
    if observation_timestamp is None:
        observation_timestamp = time.time()
    account_age_seconds = _account_age_seconds(
        scoped_transactions["all"], observation_timestamp
    )

    features = {}
    for scope in SCOPE_NAMES:
        scope_features = _extract_scope_features(
            scoped_transactions[scope], account_age_seconds
        )
        for name in BASE_FEATURE_COLUMNS_36:
            features[f"{name}_{scope}"] = scope_features[name]
    features.update(_extract_ratio_features(normal, internal))

    if list(features) != FEATURE_COLUMNS_132:
        raise AssertionError("Feature construction order does not match FEATURE_COLUMNS_132")
    if len(features) != 132:
        raise AssertionError(f"Expected 132 feature columns, got {len(features)}")
    return features


def _read_address_rows(csv_address):
    with open(csv_address, "r", encoding="utf-8-sig", newline="") as csvfile:
        rows = list(csv.reader(csvfile))
    if not rows:
        return []

    header = [cell.strip().lower() for cell in rows[0]]
    has_header = "address" in header
    address_index = header.index("address") if has_header else 0
    label_index = None
    if has_header:
        for candidate in ("label", "category"):
            if candidate in header:
                label_index = header.index(candidate)
                break
    elif len(rows[0]) > 1:
        label_index = 1

    result = []
    seen = set()
    for row in rows[1:] if has_header else rows:
        if len(row) <= address_index:
            continue
        address = _normalize_address(row[address_index])
        if not address.startswith("0x") or address in seen:
            continue
        label = row[label_index].strip() if label_index is not None and len(row) > label_index else ""
        result.append((address, label))
        seen.add(address)
    return result


def extract_feature_csv(
    csv_address,
    output_path,
    normal_transactions_dir=NORMAL_TRANSACTIONS_DIR,
    internal_transactions_dir=INTERNAL_TRANSACTIONS_DIR,
    observation_timestamp=None,
):
    """Write one row per address with address, label, and 132 features."""
    address_rows = _read_address_rows(csv_address)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if observation_timestamp is None:
        observation_timestamp = int(time.time())

    with output_path.open("w", encoding="utf-8", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=["address", "label"] + FEATURE_COLUMNS_132)
        writer.writeheader()
        for address, label in address_rows:
            normal = read_transactions_from_file(address, normal_transactions_dir)
            internal = read_transactions_from_file(address, internal_transactions_dir)
            features = extract_account_features(
                address,
                normal,
                internal,
                observation_timestamp=observation_timestamp,
            )
            writer.writerow({"address": address, "label": label, **features})

    print(f"Validated feature schema: {len(FEATURE_COLUMNS_132)} columns")
    print(
        "Transaction-count rate denominator per address: "
        f"{int(observation_timestamp)} - earliest normal/internal timestamp"
    )
    print(f"Wrote {len(address_rows)} address rows to {output_path}")
    return output_path


def get_csv(csv_address, output_path=DEFAULT_OUTPUT_CSV):
    return extract_feature_csv(csv_address, output_path)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Extract 132 features: 36 normal, 36 internal, 36 combined, "
            "and 24 cross-type ratios. Amounts use Wei."
        )
    )
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT_CSV)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--normal-dir", type=Path, default=NORMAL_TRANSACTIONS_DIR)
    parser.add_argument("--internal-dir", type=Path, default=INTERNAL_TRANSACTIONS_DIR)
    parser.add_argument(
        "--observation-timestamp",
        type=int,
        default=None,
        help=(
            "Unix timestamp used as 'now' for per-account transaction-count rates. "
            "Default: capture the current time once when extraction starts."
        ),
    )
    args = parser.parse_args()
    extract_feature_csv(
        args.input_csv,
        args.output_csv,
        args.normal_dir,
        args.internal_dir,
        observation_timestamp=args.observation_timestamp,
    )


if __name__ == "__main__":
    main()
