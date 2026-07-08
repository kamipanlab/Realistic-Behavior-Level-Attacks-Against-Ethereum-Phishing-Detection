#!/usr/bin/env python3
# KamiPan Lab 2026
"""Download ERC20/ERC721/ERC1155 transfer histories from Etherscan V2.

The API key is read from ``ETHERSCAN_API_KEY`` by default so it is never
persisted in this script, an output file, or a command-line process listing.
Downloads are resumable: existing address/action JSON files are skipped unless
``--overwrite`` is supplied.
"""

import argparse
import csv
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from extract_features import _prepare_transactions, read_transactions_from_file


API_URL = "https://api.etherscan.io/v2/api"
NULL_ACCOUNT_ADDRESS = "0x0000000000000000000000000000000000000000"
ACTION_DIRECTORIES = {
    "tokentx": "erc20_token_transactions",
    "tokennfttx": "erc721_token_transactions",
    "token1155tx": "erc1155_token_transactions",
}


class ResultWindowTooLarge(RuntimeError):
    """Raised when Etherscan asks us to reduce the block range."""


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_csv", type=Path, required=True)
    parser.add_argument("--output_root", type=Path, default=Path("."))
    parser.add_argument(
        "--addresses",
        help=(
            "Optional comma-separated address list. Use this for targeted huge "
            "downloads such as the null address."
        ),
    )
    parser.add_argument(
        "--actions",
        default=",".join(ACTION_DIRECTORIES),
        help="Comma-separated Etherscan actions: tokentx,tokennfttx,token1155tx",
    )
    parser.add_argument("--normal_dir", type=Path, default=Path("normal_transactions"))
    parser.add_argument(
        "--internal_dir", type=Path, default=Path("internal_transactions")
    )
    parser.add_argument(
        "--only_empty_native",
        action="store_true",
        help="Query only addresses with no usable normal or internal transaction.",
    )
    parser.add_argument(
        "--api_key_env",
        default="ETHERSCAN_API_KEY",
        help="Environment variable containing the Etherscan API key.",
    )
    parser.add_argument("--chainid", default="1")
    parser.add_argument("--startblock", default="0")
    parser.add_argument("--endblock", default="99999999")
    parser.add_argument(
        "--offset",
        type=int,
        default=10000,
        help=(
            "Records per page. Etherscan's account token endpoints allow at most "
            "page*offset <= 10000, so 10000 minimizes calls during block-range "
            "splitting."
        ),
    )
    parser.add_argument(
        "--request_timeout",
        type=float,
        default=30.0,
        help="Per-request network timeout in seconds.",
    )
    parser.add_argument("--sort", choices=("asc", "desc"), default="asc")
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.36,
        help="Delay between requests; 0.36s stays below the free-tier 3 calls/s limit.",
    )
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--sharded",
        action="store_true",
        help=(
            "Write resumable per-block-range shards before assembling the final "
            "JSON. Recommended for huge addresses such as 0x000...000."
        ),
    )
    parser.add_argument(
        "--shard_block_span",
        type=int,
        default=500000,
        help="Block span per shard when --sharded is enabled.",
    )
    parser.add_argument(
        "--only_missing_or_error",
        action="store_true",
        help=(
            "Resume mode: for each action, request only addresses whose JSON is "
            "missing or whose .error.txt marker exists. This avoids scanning and "
            "logging tens of thousands of already-complete files."
        ),
    )
    parser.add_argument(
        "--exclude_null_address",
        action="store_true",
        help=(
            "Optionally skip 0x0000000000000000000000000000000000000000. "
            "By default it is included for dataset-completeness checks."
        ),
    )
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    actions = [value.strip() for value in args.actions.split(",") if value.strip()]
    unknown = sorted(set(actions) - set(ACTION_DIRECTORIES))
    if unknown:
        parser.error(f"Unknown action(s): {unknown}")
    if not actions:
        parser.error("--actions must contain at least one action")
    if args.offset < 1 or args.sleep < 0 or args.retries < 0:
        parser.error("offset must be positive; sleep and retries must be nonnegative")
    if args.request_timeout <= 0:
        parser.error("--request_timeout must be positive")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.shard_block_span < 1:
        parser.error("--shard_block_span must be positive")
    args.actions = actions
    return args


def load_addresses(path, exclude_null_address=False):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"{path} has no header")
        address_column = next(
            (name for name in reader.fieldnames if name.strip().lower() == "address"),
            None,
        )
        if address_column is None:
            raise ValueError(f"{path} must contain an address column")
        addresses = []
        seen = set()
        for row in reader:
            address = str(row.get(address_column, "")).strip().lower()
            if exclude_null_address and address == NULL_ACCOUNT_ADDRESS:
                continue
            if address and address not in seen:
                seen.add(address)
                addresses.append(address)
    return addresses


def parse_address_list(addresses):
    parsed = []
    seen = set()
    for value in str(addresses).split(","):
        address = value.strip().lower()
        if address and address not in seen:
            seen.add(address)
            parsed.append(address)
    if not parsed:
        raise ValueError("--addresses did not contain any usable address")
    return parsed


def native_history_is_empty(address, normal_dir, internal_dir):
    normal = read_transactions_from_file(address, normal_dir)
    internal = read_transactions_from_file(address, internal_dir)
    return not _prepare_transactions(address, normal) and not _prepare_transactions(
        address, internal
    )


def defer_null_address(addresses):
    """Keep the null address in the run, but process it last.

    The zero address has enormous token-transfer histories. If it is processed
    first, a resume run can look frozen even though the downloader is only
    recursively splitting Etherscan block ranges.
    """
    regular = [address for address in addresses if address != NULL_ACCOUNT_ADDRESS]
    nulls = [address for address in addresses if address == NULL_ACCOUNT_ADDRESS]
    return regular + nulls


def api_parameters(
    args, api_key, action, address, page, startblock=None, endblock=None
):
    return {
        "chainid": args.chainid,
        "module": "account",
        "action": action,
        "address": address,
        "startblock": str(args.startblock if startblock is None else startblock),
        "endblock": str(args.endblock if endblock is None else endblock),
        "page": str(page),
        "offset": str(args.offset),
        "sort": args.sort,
        "apikey": api_key,
    }


def fetch_page(
    args, api_key, action, address, page, startblock=None, endblock=None
):
    url = f"{API_URL}?{urllib.parse.urlencode(api_parameters(args, api_key, action, address, page, startblock, endblock))}"
    last_error = None
    for attempt in range(args.retries + 1):
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "ethereum-phishing-token-downloader/1.0"}
            )
            with urllib.request.urlopen(request, timeout=args.request_timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
            message = str(data.get("message", ""))
            result = data.get("result")
            lowered = f"{message} {result}".lower()
            if "result window is too large" in lowered:
                raise ResultWindowTooLarge(message or str(result))
            if any(
                marker in lowered
                for marker in (
                    "rate limit",
                    "invalid api key",
                    "missing or unsupported chainid",
                    "query timeout",
                )
            ):
                raise RuntimeError(f"Etherscan API error: {message or result}")
            if not isinstance(result, list):
                raise RuntimeError(f"Unexpected Etherscan result: {message or result}")
            return data
        except ResultWindowTooLarge:
            raise
        except (
            urllib.error.URLError,
            TimeoutError,
            json.JSONDecodeError,
            RuntimeError,
        ) as error:
            last_error = error
            if attempt >= args.retries:
                break
            wait_seconds = max(args.sleep, 2**attempt)
            print(
                f"{action}: retry {attempt + 1}/{args.retries} for {address} "
                f"page={page} blocks={startblock}-{endblock}: {error}; "
                f"sleep={wait_seconds:.1f}s",
                flush=True,
            )
            time.sleep(wait_seconds)
    raise RuntimeError(f"request failed after {args.retries + 1} attempts: {last_error}")


def fetch_block_range(args, api_key, action, address, startblock, endblock, depth=0):
    """Fetch one range, recursively splitting Etherscan's 10,000-row window."""
    pages = []
    maximum_pages = max(1, 10000 // args.offset)
    for page_number in range(1, maximum_pages + 1):
        try:
            page = fetch_page(
                args,
                api_key,
                action,
                address,
                page_number,
                startblock,
                endblock,
            )
        except ResultWindowTooLarge:
            break
        page["_request"] = {
            "startblock": int(startblock),
            "endblock": int(endblock),
            "page": page_number,
            "offset": args.offset,
        }
        pages.append(page)
        result = page["result"]
        if len(result) < args.offset:
            return pages
        time.sleep(args.sleep)

    if int(startblock) >= int(endblock):
        raise RuntimeError(
            "More than 10,000 token events occur in one block; Etherscan's "
            "page window cannot represent this address exactly."
        )
    midpoint = (int(startblock) + int(endblock)) // 2
    if depth <= 8 or address == NULL_ACCOUNT_ADDRESS:
        print(
            f"{action}: splitting {address} blocks "
            f"{int(startblock)}-{int(endblock)} at {midpoint} "
            f"(depth={depth})",
            flush=True,
        )
    left = fetch_block_range(
        args, api_key, action, address, int(startblock), midpoint, depth + 1
    )
    right = fetch_block_range(
        args, api_key, action, address, midpoint + 1, int(endblock), depth + 1
    )
    return left + right if args.sort == "asc" else right + left


def download_history(args, api_key, action, address):
    pages = fetch_block_range(
        args,
        api_key,
        action,
        address,
        int(args.startblock),
        int(args.endblock),
    )
    return {"address": address, "action": action, "pages": pages}


def count_records(payload):
    return sum(
        len(page.get("result", []))
        for page in payload.get("pages", [])
        if isinstance(page, dict) and isinstance(page.get("result"), list)
    )


def atomic_json_write(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def shard_ranges(startblock, endblock, span):
    start = int(startblock)
    end = int(endblock)
    while start <= end:
        shard_end = min(end, start + int(span) - 1)
        yield start, shard_end
        start = shard_end + 1


def shard_path(output_directory, action, address, startblock, endblock):
    return (
        output_directory
        / ".shards"
        / action
        / address
        / f"{int(startblock):012d}-{int(endblock):012d}.json"
    )


def write_shard(path, address, action, startblock, endblock, pages):
    payload = {
        "address": address,
        "action": action,
        "startblock": int(startblock),
        "endblock": int(endblock),
        "record_count": count_records({"pages": pages}),
        "pages": pages,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json_write(path, payload)
    return payload["record_count"]


def read_shard_count(path):
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return int(payload.get("record_count", 0) or 0)
    except Exception:
        return 0


def assemble_shards(address, action, shard_files, output_path):
    """Stream shards into the final Etherscan-compatible JSON payload."""
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(
            json.dumps({"address": address, "action": action}, ensure_ascii=False)[:-1]
        )
        handle.write(',"pages":[')
        first = True
        for path in shard_files:
            payload = json.loads(path.read_text(encoding="utf-8"))
            for page in payload.get("pages", []):
                if not first:
                    handle.write(",")
                json.dump(page, handle, ensure_ascii=False, separators=(",", ":"))
                first = False
        handle.write("]}")
    temporary.replace(output_path)


def download_history_sharded(args, api_key, action, address, output_directory, output_path):
    shard_files = []
    total_records = 0
    ranges = list(
        shard_ranges(int(args.startblock), int(args.endblock), args.shard_block_span)
    )
    for shard_index, (startblock, endblock) in enumerate(ranges, start=1):
        path = shard_path(output_directory, action, address, startblock, endblock)
        shard_files.append(path)
        if path.exists() and not args.overwrite:
            total_records += read_shard_count(path)
            if shard_index % 25 == 0 or shard_index == len(ranges):
                print(
                    f"{action}: shard {shard_index}/{len(ranges)} already exists "
                    f"for {address}; records_so_far={total_records}",
                    flush=True,
                )
            continue
        print(
            f"{action}: shard {shard_index}/{len(ranges)} for {address} "
            f"blocks={startblock}-{endblock}",
            flush=True,
        )
        pages = fetch_block_range(
            args, api_key, action, address, startblock, endblock
        )
        total_records += write_shard(
            path, address, action, startblock, endblock, pages
        )
        time.sleep(args.sleep)
    print(
        f"{action}: assembling {len(shard_files)} shards for {address}; "
        f"records={total_records}",
        flush=True,
    )
    assemble_shards(address, action, shard_files, output_path)
    return total_records


def main():
    args = parse_args()
    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key and not args.dry_run:
        raise SystemExit(
            f"Set {args.api_key_env} in the environment; the key is intentionally "
            "not accepted as a command-line argument."
        )

    if args.addresses:
        addresses = parse_address_list(args.addresses)
    else:
        addresses = load_addresses(
            args.input_csv, exclude_null_address=args.exclude_null_address
        )
    if args.only_empty_native:
        addresses = [
            address
            for address in addresses
            if native_history_is_empty(address, args.normal_dir, args.internal_dir)
        ]
    if args.limit is not None:
        addresses = addresses[: args.limit]

    print(f"Selected addresses={len(addresses)}; actions={args.actions}")

    summary_rows = []
    for action in args.actions:
        output_directory = args.output_root / ACTION_DIRECTORIES[action]
        output_directory.mkdir(parents=True, exist_ok=True)
        action_addresses = list(addresses)
        if args.only_missing_or_error and not args.overwrite:
            action_addresses = [
                address
                for address in action_addresses
                if not (output_directory / f"{address}.json").exists()
                or (output_directory / f"{address}.error.txt").exists()
            ]
        action_addresses = defer_null_address(action_addresses)
        print(
            f"{action}: selected {len(action_addresses)}/{len(addresses)} "
            "addresses for this action",
            flush=True,
        )
        if args.dry_run:
            continue
        for index, address in enumerate(action_addresses, start=1):
            output_path = output_directory / f"{address}.json"
            request_made = False
            if output_path.exists() and not args.overwrite:
                state = "skipped_existing"
                record_count = ""
                error_path = output_directory / f"{address}.error.txt"
                if error_path.exists():
                    error_path.unlink()
            else:
                try:
                    request_made = True
                    print(
                        f"{action}: requesting {index}/{len(action_addresses)} "
                        f"{address}",
                        flush=True,
                    )
                    if args.sharded:
                        record_count = download_history_sharded(
                            args,
                            api_key,
                            action,
                            address,
                            output_directory,
                            output_path,
                        )
                    else:
                        payload = download_history(args, api_key, action, address)
                        atomic_json_write(output_path, payload)
                        record_count = count_records(payload)
                    error_path = output_directory / f"{address}.error.txt"
                    if error_path.exists():
                        error_path.unlink()
                    state = "downloaded_sharded" if args.sharded else "downloaded"
                except Exception as error:
                    record_count = 0
                    state = "error"
                    error_path = output_directory / f"{address}.error.txt"
                    error_path.write_text(str(error), encoding="utf-8")
            summary_rows.append(
                {
                    "address": address,
                    "action": action,
                    "state": state,
                    "record_count": record_count,
                    "output_file": str(output_path),
                }
            )
            if index % 25 == 0 or index == len(action_addresses):
                print(
                    f"{action}: {index}/{len(action_addresses)}; "
                    f"latest={state}; records={record_count}"
                )
            if request_made:
                time.sleep(args.sleep)

    summary_path = args.output_root / "token_download_summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("address", "action", "state", "record_count", "output_file"),
        )
        writer.writeheader()
        writer.writerows(summary_rows)
    recovered = len(
        {
            row["address"] for row in summary_rows if int(row["record_count"]) > 0
        }
    )
    print(f"Recovered at least one token transfer for {recovered}/{len(addresses)} addresses")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
