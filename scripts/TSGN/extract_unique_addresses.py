#!/usr/bin/env python3
# KamiPan Lab 2026
import argparse
import csv
from pathlib import Path


LABEL_NAMES = {
    "0": "benign",
    "1": "phishing",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract unique phishing/benign addresses from label*.Label files."
    )
    parser.add_argument(
        "dataset_dir",
        type=Path,
        help="Directory containing label*.Label files.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("unique_addresses.csv"),
        help="Output CSV path. Default: unique_addresses.csv",
    )
    parser.add_argument(
        "--numeric-label",
        action="store_true",
        help="Write labels as 0/1 instead of benign/phishing.",
    )
    return parser.parse_args()


def read_label_files(dataset_dir):
    address_to_label = {}
    conflicts = []
    label_files = sorted(dataset_dir.glob("label*.Label"))

    if not label_files:
        raise FileNotFoundError(f"No label*.Label files found in {dataset_dir}")

    for label_file in label_files:
        with label_file.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue

                parts = line.split()
                if len(parts) < 3:
                    raise ValueError(
                        f"Bad label line in {label_file}:{line_no}: {line!r}"
                    )

                address = parts[0].lower()
                label = parts[-1]

                if label not in LABEL_NAMES:
                    raise ValueError(
                        f"Unknown label in {label_file}:{line_no}: {label!r}"
                    )

                old_label = address_to_label.get(address)
                if old_label is not None and old_label != label:
                    conflicts.append((address, old_label, label, label_file, line_no))
                else:
                    address_to_label[address] = label

    if conflicts:
        example = conflicts[0]
        raise ValueError(
            "Found addresses with conflicting labels. "
            f"Example: {example[0]} was {example[1]} and {example[2]} "
            f"at {example[3]}:{example[4]}"
        )

    return address_to_label, label_files


def write_csv(address_to_label, output, numeric_label):
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(address_to_label.items(), key=lambda item: (item[1], item[0]))

    with output.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["address", "label"])
        for address, label in rows:
            writer.writerow([address, label if numeric_label else LABEL_NAMES[label]])


def main():
    args = parse_args()
    address_to_label, label_files = read_label_files(args.dataset_dir)
    write_csv(address_to_label, args.output, args.numeric_label)

    counts = {"0": 0, "1": 0}
    for label in address_to_label.values():
        counts[label] += 1

    print(f"Read {len(label_files)} label files from {args.dataset_dir}")
    print(f"Unique benign addresses: {counts['0']}")
    print(f"Unique phishing addresses: {counts['1']}")
    print(f"Wrote: {args.output}")


if __name__ == "__main__":
    main()
