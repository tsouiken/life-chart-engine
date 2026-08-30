#!/usr/bin/env python3
"""Step 2 — Blind photos into a shuffled survey.

For each consented case, generates anonymous IDs (SHA-256 hash), copies
photos into survey/ with anon filenames, and produces:
  - survey/<anon_id>.jpg          (blinded photos)
  - out/survey_manifest.csv       (anon_id → position, for raters)
  - keys/answer_key_<seed>.csv    (anon_id → case_id + label, sealed)

The answer key is the ONLY file that links anonymous IDs back to cases.
It must be kept sealed until analysis.

Consent gate: consent_signed != Y cases are never included.
No astrology fields, language, or output anywhere in this pipeline.
"""
from __future__ import annotations

import argparse
import hashlib
import pathlib
import random
import shutil
import sys

from common import TRAITS, read_csv, write_csv

PHOTO_DIR = pathlib.Path(__file__).parent / "photos"
SURVEY_DIR = pathlib.Path(__file__).parent / "survey"
OUT_DIR = pathlib.Path(__file__).parent / "out"
KEYS_DIR = pathlib.Path(__file__).parent / "keys"

DEFAULT_MIN_GAP = 3
DEFAULT_SALT = "keneyecue-blind-v1"


def make_anon_id(case_id: str, label: str, seed: int, salt: str) -> str:
    """SHA-256 of case_id|label|seed|salt → 7-char alphanumeric code."""
    raw = f"{case_id}|{label}|{seed}|{salt}"
    digest = hashlib.sha256(raw.encode()).hexdigest()
    code = "".join(c for c in digest if c.isalnum())[:7].upper()
    return code


def shuffle_with_separation(
    items: list[dict],
    seed: int,
    min_gap: int = DEFAULT_MIN_GAP,
) -> tuple[list[dict], int]:
    """Shuffle items, trying to keep same-case before/after at least
    `min_gap` positions apart.  Returns (shuffled_list, achieved_gap).
    Auto-relaxes min_gap if impossible with the current number of items.
    """
    rng = random.Random(seed)
    best_order = list(items)
    rng.shuffle(best_order)
    best_gap = _min_case_gap(best_order)

    for attempt_gap in range(min_gap, 0, -1):
        for _ in range(500):
            candidate = list(items)
            rng.shuffle(candidate)
            gap = _min_case_gap(candidate)
            if gap >= attempt_gap and gap > best_gap:
                best_order = candidate
                best_gap = gap
            if best_gap >= attempt_gap:
                break
        if best_gap >= attempt_gap:
            break

    return best_order, best_gap


def _min_case_gap(items: list[dict]) -> int:
    """Minimum positional gap between before/after of the same case."""
    positions: dict[str, list[int]] = {}
    for i, item in enumerate(items):
        cid = item["case_id"]
        positions.setdefault(cid, []).append(i)
    min_gap = len(items)
    for cid, pos_list in positions.items():
        if len(pos_list) >= 2:
            pos_list.sort()
            for a, b in zip(pos_list, pos_list[1:]):
                min_gap = min(min_gap, b - a)
    return min_gap


def main() -> int:
    parser = argparse.ArgumentParser(description="Build blinded survey from validated photos")
    parser.add_argument("--cases", default=str(pathlib.Path(__file__).parent / "cases.csv"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--salt", default=DEFAULT_SALT)
    parser.add_argument("--min-gap", type=int, default=DEFAULT_MIN_GAP)
    args = parser.parse_args()

    cases = read_csv(args.cases)
    consented = [c for c in cases if c.get("consent_signed", "").strip().upper() == "Y"]
    if not consented:
        print("No consented cases found.")
        return 1

    # ── generate anon IDs and prepare items ─────────────────────────
    items: list[dict] = []
    for case in consented:
        cid = case["case_id"]
        for label in ("before", "after"):
            src = PHOTO_DIR / cid / f"{label}.jpg"
            if not src.exists():
                print(f"SKIP {cid}/{label}.jpg — file not found (run validate_photos first)")
                continue
            anon_id = make_anon_id(cid, label, args.seed, args.salt)
            items.append({
                "case_id": cid,
                "label": label,
                "anon_id": anon_id,
                "src": str(src),
            })

    if not items:
        print("No valid photo items to include.")
        return 1

    num_cases = len(consented)

    # ── shuffle with separation ─────────────────────────────────────
    shuffled, achieved_gap = shuffle_with_separation(items, args.seed, args.min_gap)

    if achieved_gap < DEFAULT_MIN_GAP:
        print(
            f"NOTE: gap relaxed to {achieved_gap} (target was {DEFAULT_MIN_GAP}). "
            f"With {num_cases} case(s) / {len(items)} items, "
            f"the target gap is not achievable."
        )
    else:
        print(f"Achieved min gap: {achieved_gap} (target: {DEFAULT_MIN_GAP})")

    # ── copy photos with anon names ─────────────────────────────────
    SURVEY_DIR.mkdir(parents=True, exist_ok=True)
    for existing in SURVEY_DIR.glob("*.jpg"):
        existing.unlink()

    for item in shuffled:
        dst = SURVEY_DIR / f"{item['anon_id']}.jpg"
        shutil.copy2(item["src"], dst)

    # ── write survey manifest (for raters — no case_id or label) ────
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    for pos, item in enumerate(shuffled, 1):
        row = {"position": pos, "anon_id": item["anon_id"]}
        for trait in TRAITS:
            row[trait] = ""
        manifest_rows.append(row)

    manifest_fieldnames = ["position", "anon_id"] + TRAITS
    write_csv(OUT_DIR / "survey_manifest.csv", manifest_rows, manifest_fieldnames)
    print(f"Wrote {OUT_DIR / 'survey_manifest.csv'} ({len(manifest_rows)} items)")

    # ── write answer key (sealed) ───────────────────────────────────
    KEYS_DIR.mkdir(parents=True, exist_ok=True)
    key_rows = []
    for pos, item in enumerate(shuffled, 1):
        key_rows.append({
            "position": pos,
            "anon_id": item["anon_id"],
            "case_id": item["case_id"],
            "label": item["label"],
        })
    key_path = KEYS_DIR / f"answer_key_{args.seed}.csv"
    write_csv(key_path, key_rows, ["position", "anon_id", "case_id", "label"])
    print(f"Wrote {key_path} (SEALED — do not open until analysis)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
