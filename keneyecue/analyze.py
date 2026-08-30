#!/usr/bin/env python3
"""Step 3 — Score responses, unblind, and generate per-case reports.

Reads rater responses (long or wide format), joins with the sealed
answer key, detects straightliners, computes paired pre/post deltas
per trait per case, and outputs:
  - out/<case_id>_delta.png   (bar chart)
  - out/<case_id>_delta.csv   (numeric deltas)
  - out/<case_id>_block.md    (report block with disclaimers)
  - out/aggregate.csv         (cross-case summary)

Guardrails:
  - < MIN_VALID_RATERS → internal-only note on every output
  - < MIN_CASES → aggregate flagged as insufficient for inference
  - Fixed disclaimer on every output
  - No astrology fields, language, or output anywhere
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import matplotlib
import matplotlib.font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (
    AGGREGATE_INSUFFICIENT_NOTE,
    DISCLAIMER,
    INTERNAL_ONLY_NOTE,
    MIN_CASES,
    MIN_VALID_RATERS,
    TRAITS,
    read_csv,
    write_csv,
)

OUT_DIR = pathlib.Path(__file__).parent / "out"

# ── CJK font setup for matplotlib ──────────────────────────────────
matplotlib.use("Agg")
for _cjk_font in (
    "Noto Sans CJK TC",
    "Noto Sans CJK SC",
    "WenQuanYi Zen Hei",
    "PingFang TC",
    "Microsoft JhengHei",
):
    if _cjk_font in {f.name for f in matplotlib.font_manager.fontManager.ttflist}:
        matplotlib.rcParams["font.sans-serif"] = [_cjk_font]
        matplotlib.rcParams["axes.unicode_minus"] = False
        break


def load_responses(path: str) -> pd.DataFrame:
    """Load responses in either long or wide format, return long-form
    DataFrame with columns: rater_id, anon_id, trait, score.
    """
    df = pd.read_csv(path, encoding="utf-8-sig")
    cols = set(df.columns)

    if {"rater_id", "anon_id", "trait", "score"} <= cols:
        return df[["rater_id", "anon_id", "trait", "score"]].copy()

    if "rater_id" in cols and "anon_id" in cols:
        trait_cols = [c for c in df.columns if c in TRAITS]
        if trait_cols:
            long = df.melt(
                id_vars=["rater_id", "anon_id"],
                value_vars=trait_cols,
                var_name="trait",
                value_name="score",
            )
            return long

    raise ValueError(
        "Cannot parse response file. Expected columns: "
        "rater_id, anon_id, trait, score (long) or "
        "rater_id, anon_id, <trait columns> (wide)"
    )


def detect_straightliners(df: pd.DataFrame) -> set[str]:
    """Raters who gave <= 1 distinct score value across all items."""
    straightliners: set[str] = set()
    for rater_id, group in df.groupby("rater_id"):
        if group["score"].nunique() <= 1:
            straightliners.add(str(rater_id))
    return straightliners


def compute_deltas(
    responses: pd.DataFrame,
    answer_key: list[dict],
) -> pd.DataFrame:
    """Join responses with answer key, compute mean pre/post scores
    per case per trait, return deltas.
    """
    key_df = pd.DataFrame(answer_key)
    merged = responses.merge(key_df[["anon_id", "case_id", "label"]], on="anon_id", how="inner")

    results = []
    for (case_id, trait), group in merged.groupby(["case_id", "trait"]):
        pre = group[group["label"] == "before"]["score"]
        post = group[group["label"] == "after"]["score"]
        if len(pre) > 0 and len(post) > 0:
            delta = float(post.mean() - pre.mean())
            results.append({
                "case_id": case_id,
                "trait": trait,
                "mean_before": round(float(pre.mean()), 2),
                "mean_after": round(float(post.mean()), 2),
                "delta": round(delta, 2),
                "n_raters_before": len(pre),
                "n_raters_after": len(post),
            })

    return pd.DataFrame(results)


def generate_case_chart(case_id: str, deltas: pd.DataFrame, out_dir: pathlib.Path) -> str:
    """Generate delta bar chart for one case. Returns the file path."""
    case_data = deltas[deltas["case_id"] == case_id].copy()
    if case_data.empty:
        return ""

    fig, ax = plt.subplots(figsize=(8, 5))
    traits = case_data["trait"].tolist()
    delta_vals = case_data["delta"].tolist()
    colors = ["#2ecc71" if d >= 0 else "#e74c3c" for d in delta_vals]

    y_pos = np.arange(len(traits))
    ax.barh(y_pos, delta_vals, color=colors, height=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(traits)
    ax.set_xlabel("delta (after - before)")
    ax.set_title(f"{case_id} - before/after delta")
    ax.axvline(x=0, color="gray", linewidth=0.8)

    plt.tight_layout()
    chart_path = out_dir / f"{case_id}_delta.png"
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)
    return str(chart_path)


def generate_case_block(
    case_id: str,
    deltas: pd.DataFrame,
    n_valid_raters: int,
    chart_path: str,
) -> str:
    """Generate markdown report block for one case."""
    lines = [f"## {case_id}\n"]

    if n_valid_raters < MIN_VALID_RATERS:
        lines.append(INTERNAL_ONLY_NOTE.format(threshold=MIN_VALID_RATERS))
        lines.append("")

    case_data = deltas[deltas["case_id"] == case_id]
    lines.append("| 指標 | before 均值 | after 均值 | delta |")
    lines.append("|------|-----------|----------|-------|")
    for _, row in case_data.iterrows():
        lines.append(
            f"| {row['trait']} | {row['mean_before']:.2f} | "
            f"{row['mean_after']:.2f} | {row['delta']:+.2f} |"
        )
    lines.append("")

    if chart_path:
        lines.append(f"![delta chart]({pathlib.Path(chart_path).name})")
        lines.append("")

    lines.append(f"有效評分人數：{n_valid_raters}")
    lines.append("")
    lines.append(f"> {DISCLAIMER}")
    lines.append("")

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze blinded survey responses")
    parser.add_argument("--responses", required=True, help="Path to responses CSV")
    parser.add_argument("--answer-key", required=True, help="Path to answer key CSV")
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── load data ───────────────────────────────────────────────────
    responses = load_responses(args.responses)
    answer_key = read_csv(args.answer_key)

    print(f"Loaded {len(responses)} response rows, {len(answer_key)} answer-key entries")

    # ── detect and exclude straightliners ───────────────────────────
    straightliners = detect_straightliners(responses)
    if straightliners:
        print(f"Detected {len(straightliners)} straightliner(s): {straightliners}")
        responses = responses[~responses["rater_id"].astype(str).isin(straightliners)]
        print(f"After exclusion: {len(responses)} response rows")

    n_valid_raters = responses["rater_id"].nunique()
    print(f"Valid raters: {n_valid_raters}")

    # ── compute deltas ──────────────────────────────────────────────
    deltas = compute_deltas(responses, answer_key)
    if deltas.empty:
        print("No deltas computed — check that responses match the answer key.")
        return 1

    case_ids = sorted(deltas["case_id"].unique())
    print(f"Cases with data: {case_ids}")

    # ── per-case outputs ────────────────────────────────────────────
    for case_id in case_ids:
        case_deltas = deltas[deltas["case_id"] == case_id]

        write_csv(
            out_dir / f"{case_id}_delta.csv",
            case_deltas.to_dict("records"),
            list(case_deltas.columns),
        )

        chart_path = generate_case_chart(case_id, deltas, out_dir)

        block = generate_case_block(case_id, deltas, n_valid_raters, chart_path)
        block_path = out_dir / f"{case_id}_block.md"
        block_path.write_text(block, encoding="utf-8")

        print(f"  {case_id}: delta CSV + chart + block written")

    # ── aggregate ───────────────────────────────────────────────────
    agg_rows = []
    for trait in TRAITS:
        trait_data = deltas[deltas["trait"] == trait]
        if trait_data.empty:
            continue
        agg_rows.append({
            "trait": trait,
            "mean_delta": round(float(trait_data["delta"].mean()), 2),
            "std_delta": round(float(trait_data["delta"].std()), 2) if len(trait_data) > 1 else 0.0,
            "n_cases": len(trait_data),
            "note": AGGREGATE_INSUFFICIENT_NOTE.format(threshold=MIN_CASES)
                    if len(case_ids) < MIN_CASES else "",
        })

    if agg_rows:
        write_csv(
            out_dir / "aggregate.csv",
            agg_rows,
            ["trait", "mean_delta", "std_delta", "n_cases", "note"],
        )
        print(f"Wrote aggregate.csv ({len(agg_rows)} traits, {len(case_ids)} cases)")

    if len(case_ids) < MIN_CASES:
        print(f"\n{AGGREGATE_INSUFFICIENT_NOTE.format(threshold=MIN_CASES)}")

    if n_valid_raters < MIN_VALID_RATERS:
        print(f"\n{INTERNAL_ONLY_NOTE.format(threshold=MIN_VALID_RATERS)}")

    print(f"\n{DISCLAIMER}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
