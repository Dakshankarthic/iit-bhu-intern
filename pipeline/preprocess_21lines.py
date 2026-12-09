#!/usr/bin/env python3
"""Deterministic inner-frame cropper and padded 21-line slicer for Kanchana Chitra Ramayana.

Solves two primary OCR bottlenecks identified in the audit:
1. Floral borders & left-margin folio stamps causing false detections (e.g., Surya margin line).
2. Kraken BLLA clipping 1-3 chars at line edges and splitting/merging lines on 270/437 pages.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


def to_normalized_gray(bgr: np.ndarray) -> np.ndarray:
    """Convert grayscale or colored manuscript scans (e.g., page_012) to uniform gray."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def _innermost_peak(energy: np.ndarray, start: int, end: int, inward_from_left: bool) -> int:
    """Pick the innermost frame edge (>55% of slice max) closest to the text interior."""
    seg = energy[start:end]
    if seg.size == 0:
        return start
    thresh = 0.55 * float(seg.max())
    idxs = np.where(seg >= thresh)[0]
    if idxs.size == 0:
        return start + int(np.argmax(seg))
    return start + int(idxs[-1] if inward_from_left else idxs[0])


def detect_inner_text_box(gray: np.ndarray) -> Tuple[int, int, int, int]:
    """Locate the inner text rectangle inside the ornate border and margin folio stamp.

    Falls back to calibrated fractional bounds if edge peaks are obscured.
    """
    h, w = gray.shape
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)

    # Search for innermost vertical frame boundaries around the text area
    col_energy = edges[int(h * 0.18) : int(h * 0.82), :].mean(axis=0)
    x1 = _innermost_peak(col_energy, int(w * 0.16), int(w * 0.24), inward_from_left=True) + 4
    x2 = _innermost_peak(col_energy, int(w * 0.87), int(w * 0.96), inward_from_left=False) - 4

    # Search for innermost horizontal frame lines
    row_energy = edges[:, x1:x2].mean(axis=1)
    y1 = _innermost_peak(row_energy, int(h * 0.12), int(h * 0.19), inward_from_left=True) + 4
    y2 = _innermost_peak(row_energy, int(h * 0.82), int(h * 0.91), inward_from_left=False) - 4

    # Guard against degenerate detections
    if (x2 - x1) < w * 0.55 or (y2 - y1) < h * 0.55:
        return int(w * 0.19), int(h * 0.15), int(w * 0.915), int(h * 0.865)
    return max(0, x1), max(0, y1), min(w, x2), min(h, y2)


def is_text_manuscript_page(inner_gray: np.ndarray) -> Tuple[bool, float]:
    """Classify 21-line ruled manuscript pages vs. covers/miniature paintings.

    Text pages exhibit strong periodic dark ink bands at ~21 rows/page.
    """
    # Normalize each row's variance / high-frequency ink energy
    sobel_x = np.abs(cv2.Sobel(inner_gray, cv2.CV_32F, 1, 0, ksize=3))
    profile = sobel_x.mean(axis=1)
    profile = profile - profile.mean()
    if profile.std() < 1e-5:
        return False, 0.0

    # FFT magnitude near 21 cycles across page height
    fft = np.abs(np.fft.rfft(profile / (profile.std() + 1e-6)))
    norm_fft = fft / (len(profile) / 2.0)
    band_score = float(norm_fft[19:24].max())
    return band_score >= 0.20, band_score


def slice_21_lines(
    inner_bgr: np.ndarray,
    expected_lines: int = 21,
    pad_y_frac: float = 0.14,
    pad_x_px: int = 12,
) -> List[Tuple[int, int, np.ndarray]]:
    """Extract padded line strips aligned to the 21 ruled bands."""
    h, w = inner_bgr.shape[:2]
    gray = to_normalized_gray(inner_bgr)

    # Smooth vertical ink projection to refine equally spaced ruled bands
    ink = 255.0 - gray.astype(np.float32)
    row_ink = cv2.GaussianBlur(ink.mean(axis=1).reshape(-1, 1), (1, 15), 0).ravel()

    step = h / float(expected_lines)
    pad_y = int(step * pad_y_frac)
    crops: List[Tuple[int, int, np.ndarray]] = []

    for idx in range(expected_lines):
        nom_y1 = int(round(idx * step))
        nom_y2 = int(round((idx + 1) * step))

        # Snap boundaries toward local row-ink minima (ruling gaps) within +-18% of line height
        search_r = max(4, int(step * 0.18))
        if idx > 0:
            lo, hi = max(0, nom_y1 - search_r), min(h - 1, nom_y1 + search_r)
            y1 = lo + int(np.argmin(row_ink[lo : hi + 1]))
        else:
            y1 = 0

        if idx < expected_lines - 1:
            lo, hi = max(0, nom_y2 - search_r), min(h - 1, nom_y2 + search_r)
            y2 = lo + int(np.argmin(row_ink[lo : hi + 1]))
        else:
            y2 = h

        py1 = max(0, y1 - pad_y)
        py2 = min(h, y2 + pad_y)
        # Keep full inner width plus optional margin safety so edge chars are never clipped
        px1 = max(0, 0)
        px2 = min(w, w)
        strip = inner_bgr[py1:py2, px1:px2]
        if pad_x_px > 0:
            strip = cv2.copyMakeBorder(
                strip, 0, 0, pad_x_px, pad_x_px, cv2.BORDER_REPLICATE
            )
        crops.append((py1, py2, strip))

    return crops


def process_folder(input_dir: Path, output_dir: Path, expected_lines: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: List[Dict[str, object]] = []

    for img_path in sorted(input_dir.glob("*.jpg")) + sorted(input_dir.glob("*.png")):
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        gray = to_normalized_gray(bgr)
        x1, y1, x2, y2 = detect_inner_text_box(gray)
        inner_bgr = bgr[y1:y2, x1:x2]
        inner_gray = gray[y1:y2, x1:x2]
        is_text, period_score = is_text_manuscript_page(inner_gray)

        page_id = img_path.stem
        record: Dict[str, object] = {
            "page": page_id,
            "is_text_page": is_text,
            "periodicity_score": round(period_score, 4),
            "inner_box": [x1, y1, x2, y2],
            "lines": [],
        }

        if is_text:
            page_out = output_dir / page_id
            page_out.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(page_out / f"{page_id}_inner.png"), inner_bgr)

            for i, (ly1, ly2, strip) in enumerate(
                slice_21_lines(inner_bgr, expected_lines=expected_lines), start=1
            ):
                line_file = page_out / f"{page_id}_line_{i:02d}.png"
                cv2.imwrite(str(line_file), strip)
                record["lines"].append({"line": i, "y1": ly1, "y2": ly2, "file": str(line_file)})

        manifest.append(record)

    with (output_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    text_pages = sum(1 for r in manifest if r["is_text_page"])
    print(f"Processed {len(manifest)} pages: {text_pages} text pages sliced into {expected_lines} padded lines.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Crop inner text box and extract 21 padded manuscript lines.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory of raw page_*.jpg scans")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for cropped pages and lines")
    parser.add_argument("--lines", type=int, default=21, help="Expected ruled lines per page (default: 21)")
    args = parser.parse_args()
    process_folder(args.input_dir, args.output_dir, args.lines)


if __name__ == "__main__":
    main()
