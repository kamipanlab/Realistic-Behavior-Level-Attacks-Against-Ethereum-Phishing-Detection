#!/usr/bin/env python3
# KamiPan Lab 2026
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = Path("/Users/kamipan/Library/CloudStorage/Dropbox/Working/mlvdl")
FIGURE_DIR = PAPER_DIR / "figures"
OUT_DIR = ROOT / "experiments" / "results" / "graph_attack_section55"

GRAPH2VEC_SUMMARY = ROOT / "experiments/results/ml_vs_temporal_tsgn_graph2vec/ml_vs_graph2vec_attack_summary.csv"
GRAPH2VEC_RESULTS = ROOT / "experiments/results/temporal_tsgn_graph2vec_attacks/graph2vec_attack_results.csv"
DIFFPOOL_SUMMARY = ROOT / "experiments/results/ml_vs_paperstyle_tsgn_diffpool_token/ml_vs_paperstyle_diffpool_attack_summary.csv"
DIFFPOOL_RESULTS = ROOT / "experiments/results/paperstyle_tsgn_diffpool_token_attacks/paperstyle_diffpool_attack_results.csv"

BUDGETS = [1, 2, 5, 10, 20, 50, 100]
OPERATORS = ["incoming", "outgoing", "diversification", "value", "combined"]
OPERATOR_LABELS = {
    "incoming": "Incoming",
    "outgoing": "Outgoing",
    "diversification": "Diversification",
    "value": "Value",
    "combined": "Combined",
}
DETECTOR_LABELS = {
    "graph2vec": "TSGN+Graph2Vec",
    "diffpool": "TSGN+DiffPool",
}
MAIN_EFFECT = {
    ("graph2vec", "incoming"): "topology change",
    ("graph2vec", "outgoing"): "topology change",
    ("graph2vec", "diversification"): "counterparty diversification",
    ("graph2vec", "value"): "value statistics",
    ("graph2vec", "combined"): "combined behavior and topology",
    ("diffpool", "incoming"): "topology change",
    ("diffpool", "outgoing"): "topology change",
    ("diffpool", "diversification"): "counterparty diversification",
    ("diffpool", "value"): "value statistics",
    ("diffpool", "combined"): "combined behavior and topology",
}


def load_graph2vec_summary() -> pd.DataFrame:
    frame = pd.read_csv(GRAPH2VEC_SUMMARY)
    frame = frame[frame["detector"].astype(str).str.contains("Graph2Vec", case=False, na=False)].copy()
    frame["detector_key"] = "graph2vec"
    return frame


def load_diffpool_summary() -> pd.DataFrame:
    frame = pd.read_csv(DIFFPOOL_SUMMARY)
    frame = frame[frame["model"].astype(str).str.contains("diffpool", case=False, na=False)].copy()
    frame["detector_key"] = "diffpool"
    return frame


def aggregate_costs(path: Path, detector_key: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "evaluation_success" in frame.columns:
        frame = frame[frame["evaluation_success"].astype(bool)].copy()
    grouped = (
        frame.groupby(["operator", "budget"], as_index=False)
        .agg(
            avg_tx=("actual_added_tx_count", "mean"),
            avg_aux=("auxiliary_address_count", "mean"),
            avg_eth=("total_transferred_value_eth", "mean"),
        )
    )
    grouped["detector_key"] = detector_key
    return grouped


def fmt_pct(value: float) -> str:
    return f"{value * 100:.2f}\\%"


def fmt_float(value: float) -> str:
    if abs(value) < 1e-12 and value != 0:
        return "$<10^{-12}$"
    return f"{value:.2f}"


def latex_table_environment(caption: str, label: str, tabular: str) -> str:
    return (
        "\\begin{table}[t]\n"
        "\\centering\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{3pt}\n"
        "\\renewcommand{\\arraystretch}{1.05}\n"
        f"{tabular}\n"
        "\\end{table}\n"
    )


def build_representative_table(summary: pd.DataFrame, costs: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    selected_budgets = {}
    for detector_key, group in summary.groupby("detector_key"):
        if detector_key == "diffpool":
            selected_budgets[detector_key] = 2
        else:
            best = group.loc[group["global_ASR"].idxmax()]
            selected_budgets[detector_key] = int(best["budget"])

    rows = []
    for detector_key in ["graph2vec", "diffpool"]:
        budget = selected_budgets[detector_key]
        for operator in OPERATORS:
            metric = summary[
                (summary["detector_key"] == detector_key)
                & (summary["operator"] == operator)
                & (summary["budget"] == budget)
            ].iloc[0]
            cost = costs[
                (costs["detector_key"] == detector_key)
                & (costs["operator"] == operator)
                & (costs["budget"] == budget)
            ].iloc[0]
            rows.append(
                {
                    "Detector": DETECTOR_LABELS[detector_key],
                    "Operator": OPERATOR_LABELS[operator],
                    "Eligible": int(metric["eligible_targets"]),
                    "Conditional ASR": metric["conditional_ASR"],
                    "Global ASR": metric["global_ASR"],
                    "Avg. Tx": cost["avg_tx"],
                    "Avg. Aux.": cost["avg_aux"],
                    "Avg. ETH": cost["avg_eth"],
                    "Budget": budget,
                    "detector_key": detector_key,
                    "operator": operator,
                }
            )
    table_data = pd.DataFrame(rows)
    latex_rows = []
    for row in rows:
        latex_rows.append(
            " & ".join(
                [
                    row["Detector"],
                    row["Operator"],
                    str(row["Eligible"]),
                    fmt_pct(row["Conditional ASR"]),
                    fmt_pct(row["Global ASR"]),
                    fmt_float(row["Avg. Tx"]),
                    fmt_float(row["Avg. Aux."]),
                    fmt_float(row["Avg. ETH"]),
                ]
            )
            + r" \\"
        )
    tabular = (
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{llcccccc}\n"
        "\\toprule\n"
        "Detector & Operator & Eligible & Conditional ASR & Global ASR & Avg. Tx & Avg. Aux. & Avg. ETH \\\\\n"
        "\\midrule\n"
        + "\n".join(latex_rows[:5])
        + "\n\\midrule\n"
        + "\n".join(latex_rows[5:])
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        "}"
    )
    return latex_table_environment(
        "Representative behavior attack results against graph representation learning detectors.",
        "tab:graph_attack_representative",
        tabular,
    ), table_data


def build_best_operator_table(summary: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    rows = []
    for detector_key in ["graph2vec", "diffpool"]:
        group = summary[summary["detector_key"] == detector_key]
        best = group.loc[group["global_ASR"].idxmax()]
        operator = str(best["operator"])
        rows.append(
            {
                "Detector": DETECTOR_LABELS[detector_key],
                "Best Operator": OPERATOR_LABELS[operator],
                "Budget": int(best["budget"]),
                "Conditional ASR": best["conditional_ASR"],
                "Global ASR": best["global_ASR"],
                "Main Effect": MAIN_EFFECT[(detector_key, operator)],
                "detector_key": detector_key,
                "operator": operator,
            }
        )
    table_data = pd.DataFrame(rows)
    latex_rows = [
        " & ".join(
            [
                row["Detector"],
                row["Best Operator"],
                str(row["Budget"]),
                fmt_pct(row["Conditional ASR"]),
                fmt_pct(row["Global ASR"]),
                row["Main Effect"],
            ]
        )
        + r" \\"
        for row in rows
    ]
    tabular = (
        "\\begin{tabular}{llcccp{0.28\\textwidth}}\n"
        "\\toprule\n"
        "Detector & Best Operator & Budget & Conditional ASR & Global ASR & Main Effect \\\\\n"
        "\\midrule\n"
        + "\n".join(latex_rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}"
    )
    return latex_table_environment(
        "Best attack operators for graph representation learning detectors.",
        "tab:graph_attack_best_operator",
        tabular,
    ), table_data


def make_figure(summary: pd.DataFrame) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    colors = {
        "incoming": "#4c78a8",
        "outgoing": "#f58518",
        "diversification": "#54a24b",
        "value": "#b279a2",
        "combined": "#e45756",
    }
    markers = {
        "incoming": "o",
        "outgoing": "s",
        "diversification": "^",
        "value": "D",
        "combined": "P",
    }
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 10.8,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.95), sharey=True)
    for ax, detector_key, title in zip(
        axes,
        ["graph2vec", "diffpool"],
        ["(a) TSGN+Graph2Vec", "(b) TSGN+DiffPool"],
    ):
        frame = summary[summary["detector_key"] == detector_key]
        for operator in OPERATORS:
            operator_frame = frame[frame["operator"] == operator].sort_values("budget")
            ax.plot(
                operator_frame["budget"],
                operator_frame["global_ASR"] * 100,
                label=OPERATOR_LABELS[operator],
                color=colors[operator],
                marker=markers[operator],
                linewidth=1.8,
                markersize=4.6,
            )
        ax.set_title(title)
        ax.set_xlabel("Attack budget")
        ax.set_xscale("log")
        ax.set_xticks(BUDGETS)
        ax.set_xticklabels([str(budget) for budget in BUDGETS])
        ax.grid(True, axis="y", color="#d9d9d9", linewidth=0.6)
        ax.grid(True, axis="x", color="#eeeeee", linewidth=0.4)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Global attack success rate (%)")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=[0, 0.12, 1, 1])
    fig.savefig(FIGURE_DIR / "fig_graph_attack_global_asr.pdf", bbox_inches="tight")
    fig.savefig(FIGURE_DIR / "fig_graph_attack_global_asr.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def summarize(summary: pd.DataFrame) -> str:
    lines = []
    for detector_key in ["graph2vec", "diffpool"]:
        group = summary[summary["detector_key"] == detector_key]
        best = group.loc[group["global_ASR"].idxmax()]
        lines.append(
            f"- {DETECTOR_LABELS[detector_key]} best: "
            f"{OPERATOR_LABELS[str(best['operator'])]} at budget {int(best['budget'])} "
            f"(Conditional ASR {best['conditional_ASR'] * 100:.2f}%, "
            f"Global ASR {best['global_ASR'] * 100:.2f}%)."
        )
    for detector_key in ["graph2vec", "diffpool"]:
        group = summary[summary["detector_key"] == detector_key]
        best_by_operator = group.loc[group.groupby("operator")["global_ASR"].idxmax()]
        small_budget_ops = best_by_operator[best_by_operator["budget"].isin([1, 2])]
        lines.append(
            f"- {DETECTOR_LABELS[detector_key]} peaks at small budgets for "
            f"{len(small_budget_ops)}/{len(best_by_operator)} operators."
        )
    for detector_key in ["graph2vec", "diffpool"]:
        budget2 = summary[(summary["detector_key"] == detector_key) & (summary["budget"] == 2)]
        incoming_asr = float(budget2[budget2["operator"] == "incoming"]["global_ASR"].iloc[0])
        stronger = [
            OPERATOR_LABELS[operator]
            for operator in ["diversification", "combined"]
            if float(budget2[budget2["operator"] == operator]["global_ASR"].iloc[0]) > incoming_asr
        ]
        if stronger:
            lines.append(
                f"- At budget 2, {DETECTOR_LABELS[detector_key]} has "
                f"{', '.join(stronger)} stronger than Incoming."
            )
        else:
            lines.append(
                f"- At budget 2, {DETECTOR_LABELS[detector_key]} does not have "
                "Diversification or Combined stronger than Incoming."
            )
    non_monotonic = []
    for detector_key in ["graph2vec", "diffpool"]:
        for operator in OPERATORS:
            values = (
                summary[(summary["detector_key"] == detector_key) & (summary["operator"] == operator)]
                .sort_values("budget")["global_ASR"]
                .tolist()
            )
            if any(next_value < value for value, next_value in zip(values, values[1:])):
                non_monotonic.append(f"{DETECTOR_LABELS[detector_key]} {OPERATOR_LABELS[operator]}")
    lines.append("- Non-monotonic budget trends: " + "; ".join(non_monotonic) + ".")
    return "\n".join(lines) + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = pd.concat([load_graph2vec_summary(), load_diffpool_summary()], ignore_index=True)
    summary = summary[summary["budget"].isin(BUDGETS) & summary["operator"].isin(OPERATORS)].copy()
    costs = pd.concat(
        [
            aggregate_costs(GRAPH2VEC_RESULTS, "graph2vec"),
            aggregate_costs(DIFFPOOL_RESULTS, "diffpool"),
        ],
        ignore_index=True,
    )
    make_figure(summary)
    representative_table, representative_data = build_representative_table(summary, costs)
    best_table, best_data = build_best_operator_table(summary)
    (OUT_DIR / "graph_attack_representative_table.tex").write_text(representative_table, encoding="utf-8")
    (OUT_DIR / "graph_attack_best_operator_table.tex").write_text(best_table, encoding="utf-8")
    representative_data.to_csv(OUT_DIR / "graph_attack_representative_table_data.csv", index=False)
    best_data.to_csv(OUT_DIR / "graph_attack_best_operator_table_data.csv", index=False)
    summary.to_csv(OUT_DIR / "graph_attack_budget_trends_data.csv", index=False)
    summary_text = summarize(summary)
    (OUT_DIR / "graph_attack_summary.txt").write_text(summary_text, encoding="utf-8")
    print(summary_text, end="")
    print(f"Saved figure: {FIGURE_DIR / 'fig_graph_attack_global_asr.pdf'}")
    print(f"Saved figure: {FIGURE_DIR / 'fig_graph_attack_global_asr.png'}")
    print(f"Saved tables: {OUT_DIR}")


if __name__ == "__main__":
    main()
