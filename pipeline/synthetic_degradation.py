#!/usr/bin/env python3
"""Synthetic historical manuscript degradation generator (Dr. Mastan's research direction).

Takes easily OCR-readable Devanagari images with verified transcriptions and applies
controlled progressive degradations (Level 1 Mild, Level 2 Moderate, Level 3 Severe):
- Faded ink & stroke erosion/dropout
- Gaussian & camera-defocus blur
- Aged parchment tint, uneven illumination & corner vignetting
- Paper stains / water foxing & salt-and-pepper grain
- Mirrored reverse-side ink bleed-through
- Colored horizontal ruling bands (matching pages like page_012.jpg)

Zero human paleographer needed: every degraded output inherits the exact source label.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np


@dataclass(frozen=True)
class DegradationProfile:
    name: str
    level: int
    ink_fade: float
    blur_sigma: float
    dropout_prob: float
    bleed_alpha: float
    stain_count: int
    grain_std: float
    rule_alpha: float
    vignette_strength: float


PROFILES: Dict[int, DegradationProfile] = {
    0: DegradationProfile("clean", 0, 0.00, 0.0, 0.00, 0.00, 0, 0.0, 0.00, 0.00),
    1: DegradationProfile("mild", 1, 0.20, 0.5, 0.02, 0.04, 5, 6.0, 0.20, 0.15),
    2: DegradationProfile("moderate", 2, 0.38, 0.9, 0.06, 0.12, 14, 12.0, 0.40, 0.35),
    3: DegradationProfile("severe", 3, 0.55, 1.35, 0.12, 0.22, 26, 20.0, 0.55, 0.55),
}


def apply_degradation(
    bgr: np.ndarray,
    profile: DegradationProfile,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply reproducible synthetic historical degradation to a readable image."""
    if profile.level == 0:
        return bgr.copy()

    h, w = bgr.shape[:2]
    img = bgr.astype(np.float32)

    parchment = np.array([205.0, 224.0, 240.0], dtype=np.float32) if profile.level <= 2 else np.array([175.0, 200.0, 220.0], dtype=np.float32)
    img = img * (1.0 - 0.15 * profile.level) + parchment * (0.15 * profile.level)

    bg_estimate = cv2.GaussianBlur(img, (31, 31), 0)
    if profile.ink_fade > 0:
        img = img * (1.0 - profile.ink_fade) + bg_estimate * profile.ink_fade

    if profile.dropout_prob > 0:
        drop_mask = rng.random((h, w)) < profile.dropout_prob
        img[drop_mask] = bg_estimate[drop_mask]

    if profile.bleed_alpha > 0:
        flipped = cv2.flip(bgr, 1).astype(np.float32)
        flipped_blur = cv2.GaussianBlur(flipped, (5, 5), 1.4)
        ink_mask = np.clip((220.0 - flipped_blur.mean(axis=2)) / 220.0, 0.0, 1.0)[..., None]
        img = img * (1.0 - profile.bleed_alpha * ink_mask) + flipped_blur * (profile.bleed_alpha * ink_mask)

    if profile.rule_alpha > 0:
        overlay = img.copy()
        num_bands = max(2, round(h / 72.0))
        step = h / float(num_bands)
        for idx in range(num_bands + 1):
            y = int(round(idx * step))
            color = (90, 150, 115) if idx % 2 == 0 else (60, 110, 190)
            cv2.rectangle(overlay, (0, max(0, y - 3)), (w, min(h, y + 3)), color, -1)
        img = cv2.addWeighted(overlay, profile.rule_alpha, img, 1.0 - profile.rule_alpha, 0.0)

    if profile.stain_count > 0:
        stain_layer = img.copy()
        for _ in range(profile.stain_count):
            cx = int(rng.integers(0, w))
            cy = int(rng.integers(0, h))
            axes = (int(rng.integers(15, max(20, w // 8))), int(rng.integers(10, max(15, h // 6))))
            angle = int(rng.integers(0, 180))
            stain_col = (float(rng.integers(90, 130)), float(rng.integers(130, 165)), float(rng.integers(155, 195)))
            cv2.ellipse(stain_layer, (cx, cy), axes, angle, 0, 360, stain_col, -1)
        stain_layer = cv2.GaussianBlur(stain_layer, (21, 21), 0)
        alpha = 0.14 + 0.05 * profile.level
        img = cv2.addWeighted(stain_layer, alpha, img, 1.0 - alpha, 0.0)

    if profile.blur_sigma > 0:
        img = cv2.GaussianBlur(img, (0, 0), sigmaX=profile.blur_sigma, sigmaY=profile.blur_sigma)

    if profile.vignette_strength > 0:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        dist = np.sqrt(((xx - w / 2.0) / (w / 2.0)) ** 2 + ((yy - h / 2.0) / (h / 2.0)) ** 2)
        vignette = np.clip(1.0 - profile.vignette_strength * 0.35 * (dist ** 2), 0.55, 1.0)[..., None]
        img *= vignette

    if profile.grain_std > 0:
        noise = rng.normal(0.0, profile.grain_std, size=img.shape).astype(np.float32)
        img += noise

    return np.clip(img, 0, 255).astype(np.uint8)


def generate_dataset(
    input_dir: Path,
    labels_json: Path | None,
    output_dir: Path,
    levels: List[int],
    seed: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    labels: Dict[str, str] = {}
    if labels_json and labels_json.exists():
        labels = json.loads(labels_json.read_text(encoding="utf-8"))

    records: List[Dict[str, object]] = []
    images = sorted(input_dir.glob("*.png")) + sorted(input_dir.glob("*.jpg"))

    for img_path in images:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        gt_text = labels.get(img_path.name, labels.get(img_path.stem, ""))

        for lvl in levels:
            prof = PROFILES[lvl]
            lvl_dir = output_dir / f"level_{lvl}_{prof.name}"
            lvl_dir.mkdir(parents=True, exist_ok=True)
            degraded = apply_degradation(bgr, prof, rng)
            out_path = lvl_dir / f"{img_path.stem}.png"
            cv2.imwrite(str(out_path), degraded)
            records.append(
                {
                    "source": str(img_path),
                    "degraded_image": str(out_path),
                    "level": lvl,
                    "profile": prof.name,
                    "ground_truth": gt_text,
                }
            )

    manifest_path = output_dir / "degradation_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Generated {len(records)} degraded images across levels {levels} -> {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetically degrade readable Devanagari images across severity levels.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Clean readable images directory")
    parser.add_argument("--labels-json", type=Path, default=None, help="Optional JSON mapping filename -> ground_truth")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory")
    parser.add_argument("--levels", type=int, nargs="+", default=[0, 1, 2, 3], help="Severity levels (0..3)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate_dataset(args.input_dir, args.labels_json, args.output_dir, args.levels, args.seed)


if __name__ == "__main__":
    main()
