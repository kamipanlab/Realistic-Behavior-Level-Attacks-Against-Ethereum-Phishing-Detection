#!/usr/bin/env python3
# KamiPan Lab 2026
import argparse
import csv
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


API_URL = "https://api.etherscan.io/v2/api"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download Etherscan txlist API responses for addresses in a CSV."
    )
    parser.add_argument(
        "input_csv",
        type=Path,
        help="CSV file containing an address column.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path("etherscan_responses"),
        help="Directory to save ADDRESS.json files.",
    )
    parser.add_argument(
        "--apikey",
        required=True,
        help="Etherscan API key.",
    )
    parser.add_argument("--chainid", default="1", help="Etherscan chain ID. Default: 1")
    parser.add_argument("--startblock", default="0", help="Start block. Default: 0")
    parser.add_argument("--endblock", default="99999999", help="End block. Default: 99999999")
    parser.add_argument("--offset", type=int, default=10000, help="Page size. Default: 10000")
    parser.add_argument("--sort", default="asc", choices=["asc", "desc"], help="Sort order.")
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.25,
        help="Seconds to sleep between API calls. Default: 0.25",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="Retries per request on network/rate-limit errors. Default: 3",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing ADDRESS.json files. Default: skip existing files.",
    )
    parser.add_argument(
        "--paginate",
        action="store_true",
        help="Fetch all pages. Without this, only page 1 is saved.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of addresses to process.",
    )
    return parser.parse_args()


def read_addresses(path):
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"{path} has no header row")

        address_col = None
        for field in reader.fieldnames:
            if field.strip().lower() == "address":
                address_col = field
                break

        if address_col is None:
            raise ValueError(f"{path} must contain an address column")

        seen = set()
        addresses = []
        for row in reader:
            address = row[address_col].strip().lower()
            if not address or address in seen:
                continue
            seen.add(address)
            addresses.append(address)

    return addresses


def build_url(args, address, page):
    params = {
        "chainid": args.chainid,
        "module": "account",
        "action": "txlistinternal",
        "address": address,
        "startblock": args.startblock,
        "endblock": args.endblock,
        "page": str(page),
        "offset": str(args.offset),
        "sort": args.sort,
        "apikey": args.apikey,
    }
    return f"{API_URL}?{urllib.parse.urlencode(params)}"


def fetch_json(url, retries):
    last_error = None

    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "etherscan-downloader/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = resp.read().decode("utf-8")
            data = json.loads(body)

            message = str(data.get("message", "")).lower()
            result = data.get("result")
            if "rate limit" in message or result == "Max rate limit reached":
                raise RuntimeError("Etherscan rate limit reached")

            return data

        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, RuntimeError) as exc:
            last_error = exc
            if attempt >= retries:
                break
            time.sleep(2 ** attempt)

    raise RuntimeError(f"Request failed after {retries + 1} attempts: {last_error}")


def download_one(args, address):
    pages = []
    page = 1

    while True:
        url = build_url(args, address, page)
        data = fetch_json(url, args.retries)
        pages.append(data)

        if not args.paginate:
            break

        result = data.get("result", [])
        if not isinstance(result, list) or len(result) < args.offset:
            break

        page += 1
        time.sleep(args.sleep)

    if args.paginate:
        return {
            "address": address,
            "pages": pages,
        }

    return pages[0]


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    addresses = read_addresses(args.input_csv)
    if args.limit is not None:
        addresses = addresses[: args.limit]

    total = len(addresses)
    print(f"Loaded {total} unique addresses from {args.input_csv}")
    print(f"Saving responses to {args.output_dir}")

    for index, address in enumerate(addresses, start=1):
        output_path = args.output_dir / f"{address}.json"
        if output_path.exists() and not args.overwrite:
            print(f"[{index}/{total}] skip existing {address}")
            continue

        print(f"[{index}/{total}] downloading {address}")
        try:
            data = download_one(args, address)
            with output_path.open("w", encoding="utf-8") as fh:
                json.dump(data, fh, ensure_ascii=False, indent=2)
        except Exception as exc:
            error_path = args.output_dir / f"{address}.error.txt"
            error_path.write_text(str(exc), encoding="utf-8")
            print(f"[{index}/{total}] error {address}: {exc}")

        time.sleep(args.sleep)


if __name__ == "__main__":
    main()
