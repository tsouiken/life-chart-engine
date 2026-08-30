#!/usr/bin/env python3
"""Step 1 — Validate before/after photo pairs.

For each case in cases.csv whose consent_signed == Y, checks:
  - photo files exist and are readable images
  - resolution >= 800×600
  - aspect-ratio consistency between before/after (5 % tolerance)
  - exposure (mean brightness) consistency (25 % tolerance)
  - face angle / distance consistency via mediapipe (degrades to WARN)

Exit code 0 = all PASS/WARN, non-zero = at least one FAIL.
"""
from __future__ import annotations

import argparse
import pathlib
import sys
from dataclasses import dataclass, field

from common import read_csv

PHOTO_DIR = pathlib.Path(__file__).parent / "photos"
MIN_WIDTH = 800
MIN_HEIGHT = 600
ASPECT_TOLERANCE = 0.05
EXPOSURE_TOLERANCE = 0.25


@dataclass
class CheckResult:
    case_id: str
    checks: list[tuple[str, str, str]] = field(default_factory=list)  # (name, status, detail)

    @property
    def has_fail(self) -> bool:
        return any(s == "FAIL" for _, s, _ in self.checks)

    def add(self, name: str, status: str, detail: str = "") -> None:
        self.checks.append((name, status, detail))


def _load_image(path: pathlib.Path):
    """Return a PIL Image or None."""
    try:
        from PIL import Image
        img = Image.open(path)
        img.verify()
        return Image.open(path)  # re-open after verify
    except Exception:
        return None


def _mean_brightness(img) -> float:
    import numpy as np
    arr = np.array(img.convert("L"), dtype=float)
    return float(arr.mean())


def validate_case(case_id: str) -> CheckResult:
    result = CheckResult(case_id=case_id)
    case_dir = PHOTO_DIR / case_id
    before = case_dir / "before.jpg"
    after = case_dir / "after.jpg"

    # ── file existence ──────────────────────────────────────────────
    for label, path in [("before", before), ("after", after)]:
        if not path.exists():
            result.add(f"{label}_exists", "FAIL", f"{path} not found")
        else:
            result.add(f"{label}_exists", "PASS")
    if result.has_fail:
        return result

    # ── readable images ─────────────────────────────────────────────
    img_before = _load_image(before)
    img_after = _load_image(after)
    if img_before is None:
        result.add("before_readable", "FAIL", "cannot open as image")
        return result
    else:
        result.add("before_readable", "PASS")
    if img_after is None:
        result.add("after_readable", "FAIL", "cannot open as image")
        return result
    else:
        result.add("after_readable", "PASS")

    # ── resolution ──────────────────────────────────────────────────
    for label, img in [("before", img_before), ("after", img_after)]:
        w, h = img.size
        if w < MIN_WIDTH or h < MIN_HEIGHT:
            result.add(f"{label}_resolution", "FAIL", f"{w}x{h} < {MIN_WIDTH}x{MIN_HEIGHT}")
        else:
            result.add(f"{label}_resolution", "PASS", f"{w}x{h}")

    # ── aspect ratio consistency ────────────────────────────────────
    ar_b = img_before.size[0] / img_before.size[1]
    ar_a = img_after.size[0] / img_after.size[1]
    ar_diff = abs(ar_b - ar_a) / max(ar_b, ar_a)
    if ar_diff > ASPECT_TOLERANCE:
        result.add("aspect_ratio", "FAIL", f"diff={ar_diff:.2%} > {ASPECT_TOLERANCE:.0%}")
    else:
        result.add("aspect_ratio", "PASS", f"diff={ar_diff:.2%}")

    # ── exposure consistency ────────────────────────────────────────
    try:
        mb_b = _mean_brightness(img_before)
        mb_a = _mean_brightness(img_after)
        exp_diff = abs(mb_b - mb_a) / max(mb_b, mb_a, 1)
        if exp_diff > EXPOSURE_TOLERANCE:
            result.add("exposure", "FAIL", f"diff={exp_diff:.2%} > {EXPOSURE_TOLERANCE:.0%}")
        else:
            result.add("exposure", "PASS", f"diff={exp_diff:.2%}")
    except ImportError:
        result.add("exposure", "WARN", "numpy not installed, skipped")

    # ── face angle/distance (mediapipe, optional) ───────────────────
    try:
        import cv2
        import mediapipe as mp
        face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, max_num_faces=1, min_detection_confidence=0.5
        )
        imgs_cv = []
        for p in [before, after]:
            img_cv = cv2.imread(str(p))
            if img_cv is None:
                raise RuntimeError(f"cv2 cannot read {p}")
            imgs_cv.append(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))

        landmarks = []
        for img_cv in imgs_cv:
            res = face_mesh.process(img_cv)
            if not res.multi_face_landmarks:
                result.add("face_detection", "WARN", "face not detected in one photo")
                landmarks = []
                break
            landmarks.append(res.multi_face_landmarks[0])
        face_mesh.close()

        if len(landmarks) == 2:
            import numpy as np
            def _face_width(lm, w):
                left = lm.landmark[234].x * w
                right = lm.landmark[454].x * w
                return abs(right - left)

            fw_b = _face_width(landmarks[0], imgs_cv[0].shape[1])
            fw_a = _face_width(landmarks[1], imgs_cv[1].shape[1])
            dist_diff = abs(fw_b - fw_a) / max(fw_b, fw_a, 1)
            if dist_diff > 0.15:
                result.add("face_distance", "WARN", f"face-width diff={dist_diff:.2%}")
            else:
                result.add("face_distance", "PASS", f"face-width diff={dist_diff:.2%}")

            def _yaw_estimate(lm, w):
                nose = lm.landmark[1].x * w
                left = lm.landmark[234].x * w
                right = lm.landmark[454].x * w
                center = (left + right) / 2
                return (nose - center) / max(abs(right - left), 1)

            yaw_b = _yaw_estimate(landmarks[0], imgs_cv[0].shape[1])
            yaw_a = _yaw_estimate(landmarks[1], imgs_cv[1].shape[1])
            yaw_diff = abs(yaw_b - yaw_a)
            if yaw_diff > 0.10:
                result.add("face_angle", "WARN", f"yaw diff={yaw_diff:.2f}")
            else:
                result.add("face_angle", "PASS", f"yaw diff={yaw_diff:.2f}")
    except ImportError:
        result.add("face_check", "WARN", "mediapipe/opencv not installed, skipped")

    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate KenEyeCue before/after photos")
    parser.add_argument("--cases", default=str(pathlib.Path(__file__).parent / "cases.csv"))
    args = parser.parse_args()

    cases = read_csv(args.cases)
    consented = [c for c in cases if c.get("consent_signed", "").strip().upper() == "Y"]
    if not consented:
        print("No consented cases found in", args.cases)
        return 1

    has_any_fail = False
    for case in consented:
        cid = case["case_id"]
        result = validate_case(cid)
        for name, status, detail in result.checks:
            line = f"[{status:4s}] {cid} / {name}"
            if detail:
                line += f"  ({detail})"
            print(line)
        if result.has_fail:
            has_any_fail = True
        print()

    return 1 if has_any_fail else 0


if __name__ == "__main__":
    sys.exit(main())
