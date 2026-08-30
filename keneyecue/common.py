"""Shared constants, thresholds, and CSV I/O helpers for the KenEyeCue
blind-testing pipeline.  Imported by validate_photos, build_survey, and
analyze.
"""
from __future__ import annotations

import csv
import pathlib
from typing import Any

# ── Trait list (matches survey Likert columns) ──────────────────────
TRAITS: list[str] = [
    "專業感",
    "親和力",
    "可信賴度",
    "精緻感",
    "整體第一印象",
]

# ── Guardrail thresholds ────────────────────────────────────────────
MIN_VALID_RATERS: int = 30
MIN_CASES: int = 20

# ── Fixed text blocks ──────────────────────────────────────────────
DISCLAIMER: str = (
    "本研究結果僅供 KenEyeCue 內部品質追蹤使用，不作為任何醫療、心理或命理"
    "效果之宣稱依據。所有評分均為主觀第一印象感受，不代表客觀事實。"
)

INTERNAL_ONLY_NOTE: str = (
    "⚠️ 有效評分人數 < {threshold}，結果僅供內部參考，不得對外引用。"
)

AGGREGATE_INSUFFICIENT_NOTE: str = (
    "⚠️ 累積案例數 < {threshold}，尚不足以進行跨案例統計推論。"
)


# ── CSV helpers ─────────────────────────────────────────────────────
def read_csv(path: str | pathlib.Path) -> list[dict[str, Any]]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(
    path: str | pathlib.Path,
    rows: list[dict[str, Any]],
    fieldnames: list[str] | None = None,
) -> None:
    if not rows:
        return
    fieldnames = fieldnames or list(rows[0].keys())
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
