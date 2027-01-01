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

    col_energy = edges[int(h * 0.18) : int(h * 0.82), :].mean(axis=0)
    x1 = _innermost_peak(col_energy, int(w * 0.16), int(w * 0.24), inward_from_left=True) + 4
    x2 = _innermost_peak(col_energy, int(w * 0.87), int(w * 0.96), inward_from_left=False) - 4

    row_energy = edges[:, x1:x2].mean(axis=1)
    y1 = _innermost_peak(row_energy, int(h * 0.12), int(h * 0.19), inward_from_left=True) + 4
    y2 = _innermost_peak(row_energy, int(h * 0.82), int(h * 0.91), inward_from_left=False) - 4

    if (x2 - x1) < w * 0.55 or (y2 - y1) < h * 0.55:
        return int(w * 0.19), int(h * 0.15), int(w * 0.915), int(h * 0.865)
    return max(0, x1), max(0, y1), min(w, x2), min(h, y2)


def is_text_manuscript_page(inner_gray: np.ndarray) -> Tuple[bool, float]:
    """Classify 21-line ruled manuscript pages vs. covers/miniature paintings.

    Text pages exhibit strong periodic dark ink bands at ~21 rows/page.
    """
    sobel_x = np.abs(cv2.Sobel(inner_gray, cv2.CV_32F, 1, 0, ksize=3))
    profile = sobel_x.mean(axis=1)
    profile = profile - profile.mean()
    if profile.std() < 1e-5:
        return False, 0.0

    fft = np.abs(np.fft.rfft(profile / (profile.std() + 1e-6)))
    norm_fft = fft / (len(profile) / 2.0)
    band_score = float(norm_fft[19:24].max())
    return band_score >= 0.20, band_score


def detect_line_peaks(row_ink: np.ndarray, min_gap_frac: float = 0.025) -> List[int]:
    h = len(row_ink)
    if h == 0:
        return []
    lo, hi = float(row_ink.min()), float(row_ink.max())
    if hi - lo < 1e-4:
        return []
    norm = (row_ink - lo) / (hi - lo)
    thr = max(0.28, float(np.median(norm)) + 0.10)
    min_gap = max(12, int(h * min_gap_frac))
    peaks: List[int] = []
    for y in range(2, h - 2):
        val = norm[y]
        if val >= thr and val >= norm[y - 1] and val >= norm[y + 1] and val >= norm[y - 2] and val >= norm[y + 2]:
            if not peaks or y - peaks[-1] >= min_gap:
                peaks.append(y)
            elif val > norm[peaks[-1]]:
                peaks[-1] = y
    return peaks


def slice_adaptive_lines(
    inner_bgr: np.ndarray,
    expected_lines: int = 0,
    pad_y_frac: float = 0.16,
    pad_x_px: int = 18,
) -> List[Tuple[int, int, np.ndarray]]:
    h, w = inner_bgr.shape[:2]
    gray = to_normalized_gray(inner_bgr)
    ink = 255.0 - gray.astype(np.float32)
    row_ink = cv2.GaussianBlur(ink.mean(axis=1).reshape(-1, 1), (1, 15), 0).ravel()

    peaks = detect_line_peaks(row_ink) if expected_lines <= 0 else []
    crops: List[Tuple[int, int, np.ndarray]] = []

    if len(peaks) >= 3:
        bounds = [0]
        for a, b in zip(peaks[:-1], peaks[1:]):
            mid_lo = min(h - 1, a + max(2, (b - a) // 4))
            mid_hi = max(mid_lo + 1, b - max(2, (b - a) // 4))
            v = mid_lo + int(np.argmin(row_ink[mid_lo:mid_hi]))
            bounds.append(v)
        bounds.append(h)
        for i in range(len(peaks)):
            y1, y2 = bounds[i], bounds[i + 1]
            pad_y = max(4, int((y2 - y1) * pad_y_frac))
            py1, py2 = max(0, y1 - pad_y), min(h, y2 + pad_y)
            strip = inner_bgr[py1:py2, 0:w]
            if pad_x_px > 0:
                strip = cv2.copyMakeBorder(strip, 0, 0, pad_x_px, pad_x_px, cv2.BORDER_REPLICATE)
            crops.append((py1, py2, strip))
        return crops

    n_lines = expected_lines if expected_lines > 0 else max(1, len(peaks) or 21)
    step = h / float(n_lines)
    pad_y = int(step * pad_y_frac)
    for idx in range(n_lines):
        nom_y1 = int(round(idx * step))
        nom_y2 = int(round((idx + 1) * step))
        search_r = max(4, int(step * 0.18))
        if idx > 0:
            lo, hi = max(0, nom_y1 - search_r), min(h - 1, nom_y1 + search_r)
            y1 = lo + int(np.argmin(row_ink[lo : hi + 1]))
        else:
            y1 = 0
        if idx < n_lines - 1:
            lo, hi = max(0, nom_y2 - search_r), min(h - 1, nom_y2 + search_r)
            y2 = lo + int(np.argmin(row_ink[lo : hi + 1]))
        else:
            y2 = h
        py1 = max(0, y1 - pad_y)
        py2 = min(h, y2 + pad_y)
        strip = inner_bgr[py1:py2, 0:w]
        if pad_x_px > 0:
            strip = cv2.copyMakeBorder(strip, 0, 0, pad_x_px, pad_x_px, cv2.BORDER_REPLICATE)
        crops.append((py1, py2, strip))
    return crops


def slice_21_lines(
    inner_bgr: np.ndarray,
    expected_lines: int = 0,
    pad_y_frac: float = 0.16,
    pad_x_px: int = 18,
) -> List[Tuple[int, int, np.ndarray]]:
    return slice_adaptive_lines(inner_bgr, expected_lines=expected_lines, pad_y_frac=pad_y_frac, pad_x_px=pad_x_px)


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
                slice_adaptive_lines(inner_bgr, expected_lines=expected_lines), start=1
            ):
                line_file = page_out / f"{page_id}_line_{i:02d}.png"
                cv2.imwrite(str(line_file), strip)
                record["lines"].append({"line": i, "y1": ly1, "y2": ly2, "file": str(line_file)})

        manifest.append(record)

    with (output_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    text_pages = sum(1 for r in manifest if r["is_text_page"])
    print(f"Processed {len(manifest)} pages: {text_pages} text pages sliced adaptively (no fixed 21-line cap).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Crop inner text box and extract adaptive padded manuscript lines.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory of raw page_*.jpg scans")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for cropped pages and lines")
    parser.add_argument("--lines", type=int, default=0, help="0 = adaptive auto-detect per page (default), or fixed count")
    args = parser.parse_args()
    process_folder(args.input_dir, args.output_dir, args.lines)


if __name__ == "__main__":
    main()
