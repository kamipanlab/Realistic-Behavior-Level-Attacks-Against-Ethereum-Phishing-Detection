#!/usr/bin/env python3
# KamiPan Lab 2026
import argparse
import csv
from pathlib import Path


LABEL_ALIASES = {
    "0": "benign",
    "benign": "benign",
    "non-malicious": "benign",
    "non malicious": "benign",
    "non_malicious": "benign",
    "normal": "benign",
    "1": "phishing",
    "phishing": "phishing",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Merge TSGN unique addresses with phishing/non-malicious rows from another CSV."
    )
    parser.add_argument(
        "--tsgn",
        type=Path,
        default=Path("outputs/tsgn_unique_addresses.csv"),
        help="Existing TSGN CSV with columns address,label.",
    )
    parser.add_argument(
        "--extra",
        type=Path,
        required=True,
        help="Extra CSV containing address and Category/label columns.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("outputs/merged_unique_addresses.csv"),
        help="Output merged CSV path.",
    )
    return parser.parse_args()


def normalize_label(value):
    key = value.strip().lower()
    return LABEL_ALIASES.get(key)


def find_column(fieldnames, candidates):
    normalized = {name.strip().lower(): name for name in fieldnames}
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    return None


def add_row(address_to_label, address, label, source, conflicts):
    address = address.strip().lower()
    if not address:
        return

    old_label = address_to_label.get(address)
    if old_label is not None and old_label != label:
        conflicts.append((address, old_label, label, source))
        return

    address_to_label[address] = label


def read_address_csv(path, address_to_label, source_name):
    counts = {"benign": 0, "phishing": 0, "ignored": 0}
    conflicts = []

    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"{path} has no header row")

        address_col = find_column(reader.fieldnames, ["address", "addr"])
        label_col = find_column(reader.fieldnames, ["label", "category", "type", "class"])

        if address_col is None or label_col is None:
            raise ValueError(
                f"{path} must contain address and label/category columns. "
                f"Found columns: {reader.fieldnames}"
            )

        for row_number, row in enumerate(reader, start=2):
            label = normalize_label(row[label_col])
            if label is None:
                counts["ignored"] += 1
                continue

            add_row(
                address_to_label,
                row[address_col],
                label,
                f"{source_name}:{row_number}",
                conflicts,
            )
            counts[label] += 1

    return counts, conflicts


def write_csv(address_to_label, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(address_to_label.items(), key=lambda item: (item[1], item[0]))
    with output.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["address", "label"])
        writer.writerows(rows)


def main():
    args = parse_args()
    address_to_label = {}

    tsgn_counts, tsgn_conflicts = read_address_csv(
        args.tsgn, address_to_label, args.tsgn.name
    )
    extra_counts, extra_conflicts = read_address_csv(
        args.extra, address_to_label, args.extra.name
    )

    conflicts = tsgn_conflicts + extra_conflicts
    if conflicts:
        address, old_label, new_label, source = conflicts[0]
        raise ValueError(
            "Found address with conflicting labels. "
            f"Example: {address} was {old_label}, got {new_label} at {source}"
        )

    final_counts = {"benign": 0, "phishing": 0}
    for label in address_to_label.values():
        final_counts[label] += 1

    write_csv(address_to_label, args.output)

    print(f"TSGN rows read: benign={tsgn_counts['benign']} phishing={tsgn_counts['phishing']}")
    print(
        "Extra rows read: "
        f"benign={extra_counts['benign']} phishing={extra_counts['phishing']} "
        f"ignored={extra_counts['ignored']}"
    )
    print(f"Merged unique benign addresses: {final_counts['benign']}")
    print(f"Merged unique phishing addresses: {final_counts['phishing']}")
    print(f"Wrote: {args.output}")


if __name__ == "__main__":
    main()
