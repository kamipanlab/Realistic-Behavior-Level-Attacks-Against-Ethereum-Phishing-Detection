#!/usr/bin/env python3
# KamiPan Lab 2026
"""Regression checks for normal/internal graph-scope construction."""

from run_tsgn_behavior_attacks import normalize_scoped_tn_rows


def main():
    address = "0xtarget"
    normal = {
        "result": [
            {
                "from": "0xnormal_in",
                "to": address,
                "value": "1000000000000000000",
                "timeStamp": "20",
            },
            {
                "from": address,
                "to": "0xnormal_out",
                "value": "2",
                "timeStamp": "40",
            },
        ]
    }
    internal = {
        "result": [
            {
                "from": "0xinternal_in",
                "to": address,
                "value": "3",
                "timeStamp": "10",
            },
            {
                "from": address,
                "to": "0xinternal_out",
                "value": "4",
                "timeStamp": "30",
            },
        ]
    }

    normal_rows = normalize_scoped_tn_rows(
        address, normal, internal, "normal"
    )
    combined_rows = normalize_scoped_tn_rows(
        address, normal, internal, "normal_internal"
    )

    assert [row["timestamp"] for row in normal_rows] == [20, 40]
    assert [row["timestamp"] for row in combined_rows] == [10, 20, 30, 40]
    assert {row["from"] for row in combined_rows} >= {
        "0xnormal_in",
        "0xinternal_in",
    }
    assert len(combined_rows) == len(normal_rows) + 2
    print("Normal/internal graph-scope regression checks passed")


if __name__ == "__main__":
    main()
