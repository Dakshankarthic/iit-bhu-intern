#!/usr/bin/env python3
"""Degradation-category classifier and calibrated confidence scorer for manuscript OCR."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont


DEVANAGARI_MATRAS = set(chr(c) for c in range(0x093E, 0x094E)) | {
    "\u0901",
    "\u0902",
    "\u0903",
    "\u093C",
    "\u0951",
    "\u0952",
}
VIRAMA = "\u094D"
HTML_TAG_RE = re.compile(r"<[^>]+>")
LATIN_RE = re.compile(r"[A-Za-z]")
NON_DEVA_NOISE_RE = re.compile(r"[^\u0900-\u097F\s0-9।॥.,\-()\[\]\"':;!?]")
PAGE_STEM_RE = re.compile(r"(page_\d+)", re.IGNORECASE)
SYNTH_ACCURACY = {
    "degrad_level_0_clean": 96.09,
    "degrad_level_1_mild": 86.72,
    "degrad_level_2_moderate": 75.39,
    "degrad_level_3_severe": 8.98,
}


def clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, value))


def canonical_page_id(name: str) -> str:
    stem = Path(name).stem
    match = PAGE_STEM_RE.search(stem)
    if match:
        return match.group(1).lower()
    return stem.lower()


def gaussian_smooth_1d(arr: np.ndarray, sigma: float) -> np.ndarray:
    radius = max(1, int(round(3.0 * sigma)))
    xs = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-(xs * xs) / (2.0 * sigma * sigma))
    kernel /= kernel.sum()
    padded = np.pad(arr.astype(np.float32), radius, mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def find_peaks_1d(arr: np.ndarray, min_dist: int, min_height: float, min_prom: float) -> List[int]:
    n = len(arr)
    if n < 3:
        return []
    candidates = []
    for i in range(1, n - 1):
        val = float(arr[i])
        if val < min_height:
            continue
        if val >= float(arr[i - 1]) and val >= float(arr[i + 1]):
            left = max(0, i - min_dist)
            right = min(n, i + min_dist + 1)
            local_min_l = float(arr[left:i].min()) if i > left else val
            local_min_r = float(arr[i + 1 : right].min()) if right > i + 1 else val
            prom = val - max(local_min_l, local_min_r)
            if prom >= min_prom:
                candidates.append((val, i))
    candidates.sort(key=lambda pair: (-pair[0], pair[1]))
    selected: List[int] = []
    for _, idx in candidates:
        if all(abs(idx - prev) >= min_dist for prev in selected):
            selected.append(idx)
    selected.sort()
    return selected


def innermost_peak(energy: np.ndarray, start: int, end: int, inward_from_left: bool) -> int:
    seg = energy[start:end]
    if seg.size == 0:
        return start
    thresh = 0.55 * float(seg.max())
    idxs = np.where(seg >= thresh)[0]
    if idxs.size == 0:
        return start + int(np.argmax(seg))
    return start + int(idxs[-1] if inward_from_left else idxs[0])


def detect_inner_box(gray: np.ndarray, skip_crop: bool = False) -> Tuple[int, int, int, int]:
    h, w = gray.shape
    if skip_crop:
        return 0, 0, w, h
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    mag = np.sqrt(gx * gx + gy * gy)
    edges = (mag >= float(np.percentile(mag, 88))).astype(np.float32)

    col_energy = edges[int(h * 0.18) : int(h * 0.82), :].mean(axis=0)
    x1 = innermost_peak(col_energy, int(w * 0.15), int(w * 0.24), inward_from_left=True) + 2
    x2 = innermost_peak(col_energy, int(w * 0.88), int(w * 0.97), inward_from_left=False) - 2

    if (x2 - x1) < int(w * 0.60):
        x1, x2 = int(w * 0.19), int(w * 0.925)

    row_energy = edges[:, x1:x2].mean(axis=1)
    y1 = innermost_peak(row_energy, int(h * 0.08), int(h * 0.16), inward_from_left=True) + 2
    y2 = innermost_peak(row_energy, int(h * 0.83), int(h * 0.93), inward_from_left=False) - 2

    if (y2 - y1) < int(h * 0.62):
        y1, y2 = int(h * 0.12), int(h * 0.875)

    return max(0, x1), max(0, y1), min(w, x2), min(h, y2)


def compute_fft_metrics(prof: np.ndarray) -> Tuple[float, float, int]:
    centered = prof - float(prof.mean())
    std = float(centered.std())
    if std < 1e-5 or len(centered) < 32:
        return 0.0, 0.0, 0
    fft = np.abs(np.fft.rfft(centered / (std + 1e-6))) / (len(centered) / 2.0)
    band_21 = float(fft[18:25].max()) if len(fft) > 25 else 0.0
    low_hi = min(len(fft), 36)
    if low_hi > 4:
        peak_rel = int(np.argmax(fft[4:low_hi]))
        peak_freq = peak_rel + 4
        peak_val = float(fft[peak_freq])
    else:
        peak_freq, peak_val = 0, 0.0
    return band_21, peak_val, peak_freq


def compute_horiz_char_metrics(
    gray_region: np.ndarray, peaks: Sequence[int], full_h: int
) -> Tuple[float, float, float, int]:
    if len(peaks) == 0 or gray_region.size == 0:
        return 0.0, 0.0, 0.0, 0
    gh, gw = gray_region.shape
    dy = max(4, int(round(full_h * 0.016)))
    xs = int(gw * 0.06)
    xe = int(gw * 0.94)
    span_w = max(1, xe - xs)
    oscs: List[int] = []
    dens_list: List[float] = []
    contrasts: List[float] = []
    valid = 0
    for p in peaks:
        y0 = max(0, int(p) - dy)
        y1 = min(gh, int(p) + dy + 1)
        band = gray_region[y0:y1, xs:xe]
        if band.size < 20 or band.shape[1] < 20:
            continue
        col_gx = np.abs(np.diff(band, axis=1)).mean(axis=0)
        sm = gaussian_smooth_1d(col_gx, 1.0)
        mu = float(sm.mean())
        sd = float(sm.std())
        if sd < 0.8:
            oscs.append(0)
            dens_list.append(0.0)
            contrasts.append(0.0)
            continue
        above = (sm > (mu + 0.35 * sd)).astype(np.int32)
        rising = int(np.sum((above[1:] == 1) & (above[:-1] == 0)))
        contrast = float(np.percentile(band, 85) - np.percentile(band, 10))
        oscs.append(rising)
        dens_list.append(rising / (span_w / 100.0))
        contrasts.append(contrast)
        if rising >= max(12, int(round(span_w * 0.03))) and contrast >= 40.0:
            valid += 1
    if not oscs:
        return 0.0, 0.0, 0.0, 0
    return (
        float(np.median(oscs)),
        float(np.median(dens_list)),
        float(np.median(contrasts)),
        valid,
    )


def analyze_subwindow_text(
    prof: np.ndarray, inner_g: np.ndarray, full_h: int
) -> Dict[str, float]:
    n = len(prof)
    best = {
        "has_text_band": 0.0,
        "band_start": 0.0,
        "band_end": 1.0,
        "band_lines": 0.0,
        "band_cv": 1.0,
        "band_fft": 0.0,
        "band_vp": 1.0,
        "band_dens": 0.0,
        "band_contrast": 0.0,
        "blank_other_frac": 0.0,
    }
    if n < 80:
        return best
    min_dist = max(5, int(round(full_h * 0.028)))
    best_score = -999.0
    for frac_start, frac_end in (
        (0.00, 0.28),
        (0.00, 0.36),
        (0.00, 0.45),
        (0.00, 0.58),
        (0.00, 0.68),
        (0.15, 0.85),
        (0.35, 1.00),
        (0.48, 1.00),
        (0.58, 1.00),
    ):
        s = int(round(n * frac_start))
        e = int(round(n * frac_end))
        seg = prof[s:e]
        if len(seg) < 50:
            continue
        mu = float(seg.mean())
        sd = float(seg.std())
        if sd < 1.2:
            continue
        peaks = find_peaks_1d(
            seg,
            min_dist=min_dist,
            min_height=mu + 0.15 * sd,
            min_prom=max(1.5, 0.45 * sd),
        )
        if len(peaks) < 4:
            continue
        diffs = np.diff(peaks).astype(np.float32)
        pitch = float(np.median(diffs))
        pitch_ratio = pitch / float(full_h)
        cv = float(diffs.std() / (diffs.mean() + 1e-6))
        if not (0.030 <= pitch_ratio <= 0.072) or cv > 0.16:
            continue
        expected_in_win = len(seg) / pitch
        if len(peaks) < max(4.0, 0.55 * expected_in_win):
            continue
        abs_peaks = [p + s for p in peaks]
        _, med_dens, med_contrast, _ = compute_horiz_char_metrics(inner_g, abs_peaks, full_h)
        if med_dens < 6.0 or med_contrast < 55.0:
            continue
        seg_fft_raw = np.abs(np.fft.rfft((seg - mu) / (sd + 1e-6))) / (len(seg) / 2.0)
        lo_f = max(2, int(math.floor(expected_in_win * 0.78)))
        hi_f = min(len(seg_fft_raw), int(math.ceil(expected_in_win * 1.22)) + 1)
        seg_fft = float(seg_fft_raw[lo_f:hi_f].max()) if hi_f > lo_f else 0.0
        vp = float(np.percentile(seg, 15) / (np.percentile(seg, 90) + 1e-6))
        score = seg_fft + 0.08 * med_dens + 0.004 * med_contrast - 0.8 * cv - 0.5 * vp
        if seg_fft >= 0.60 and vp <= 0.34 and score > best_score:
            best_score = score
            best = {
                "has_text_band": 1.0,
                "band_start": frac_start,
                "band_end": frac_end,
                "band_lines": float(len(peaks)),
                "band_cv": cv,
                "band_fft": seg_fft,
                "band_vp": vp,
                "band_dens": med_dens,
                "band_contrast": med_contrast,
                "blank_other_frac": 0.0,
            }
    return best


def analyze_image(image_path: Path, is_synthetic: bool = False) -> Dict[str, object]:
    with Image.open(image_path) as raw_img:
        rgb_img = raw_img.convert("RGB")
        w0, h0 = rgb_img.size
        scale = min(1.0, 900.0 / float(max(w0, h0)))
        if scale < 1.0:
            rgb_img = rgb_img.resize(
                (max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))),
                Image.Resampling.BILINEAR,
            )
        arr = np.asarray(rgb_img, dtype=np.float32)

    h, w, _ = arr.shape
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    x1, y1, x2, y2 = detect_inner_box(gray, skip_crop=is_synthetic)
    inner_rgb = arr[y1:y2, x1:x2]
    inner_g = gray[y1:y2, x1:x2]
    ih, iw = inner_g.shape

    mx = inner_rgb.max(axis=2)
    mn = inner_rgb.min(axis=2)
    sat = np.where(mx > 1e-3, (mx - mn) / (mx + 1e-3), 0.0)
    sat_mean = float(sat.mean())
    sat_gt20_frac = float((sat > 0.20).mean())
    warm_gold_frac = float(((inner_rgb[:, :, 0] - inner_rgb[:, :, 2] > 25.0) & (sat > 0.18)).mean())

    gx = np.abs(np.diff(inner_g, axis=1))
    raw_prof = gx.mean(axis=1)
    sigma = max(1.0, ih / 340.0)
    smooth_prof = gaussian_smooth_1d(raw_prof, sigma=sigma)

    fft_21, fft_peak_val, fft_peak_freq = compute_fft_metrics(raw_prof)
    min_dist = max(5, int(round(ih * 0.028)))
    p_mu = float(smooth_prof.mean())
    p_sd = float(smooth_prof.std())
    peaks = find_peaks_1d(
        smooth_prof,
        min_dist=min_dist,
        min_height=p_mu + 0.05 * p_sd,
        min_prom=max(0.8, 0.25 * p_sd),
    )
    if len(peaks) >= 3:
        diffs = np.diff(peaks).astype(np.float32)
        pitch_med = float(np.median(diffs))
        pitch_ratio = pitch_med / float(ih)
        line_cv = float(diffs.std() / (diffs.mean() + 1e-6))
    else:
        pitch_med = 0.0
        pitch_ratio = 0.0
        line_cv = 1.0

    vp_ratio = float(np.percentile(smooth_prof, 15) / (np.percentile(smooth_prof, 90) + 1e-6))
    peak_span = ((peaks[-1] - peaks[0]) / float(ih)) if len(peaks) >= 2 else 0.0
    _, full_horiz_dens, _, valid_text_peaks = compute_horiz_char_metrics(inner_g, peaks, ih)
    inner_p50 = float(np.percentile(inner_g, 50))
    white_frac = float((inner_g > 225.0).mean())
    is_modern_front_matter = (not is_synthetic) and (inner_p50 > 220.0) and (white_frac > 0.65)
    sub = analyze_subwindow_text(smooth_prof, inner_g, ih)

    is_full_text = (
        not is_modern_front_matter
        and ((fft_21 >= 0.45 and 17 <= fft_peak_freq <= 25) or fft_21 >= 0.30)
        and len(peaks) >= 16
        and peak_span >= 0.68
        and full_horiz_dens >= 5.5
    )
    other_is_blank = False
    if not is_synthetic and not is_modern_front_matter and not is_full_text and sub["has_text_band"] > 0.5:
        s0 = int(round(ih * sub["band_start"]))
        s1 = int(round(ih * sub["band_end"]))
        other_parts = []
        if s0 > 20:
            other_parts.append(inner_g[:s0, :])
        if ih - s1 > 20:
            other_parts.append(inner_g[s1:, :])
        if other_parts:
            other_arr = np.concatenate([part.ravel() for part in other_parts])
            other_std = float(other_arr.std())
            other_mean = float(other_arr.mean())
            other_is_blank = (other_std < 22.0 and other_mean > 155.0)

    is_sparse_colophon = (
        not is_synthetic
        and not is_modern_front_matter
        and not is_full_text
        and sub["has_text_band"] <= 0.5
        and valid_text_peaks >= 5
        and fft_21 >= 0.18
        and peak_span >= 0.45
        and full_horiz_dens >= 4.5
        and inner_p50 > 180.0
    )

    if is_synthetic:
        layout_type = "Synthetic Benchmark"
        detected_lines = len(peaks)
    elif is_modern_front_matter:
        layout_type = "Non-Text / Artwork"
        detected_lines = 0
    elif is_full_text:
        layout_type = "Full-Text"
        detected_lines = len(peaks)
    elif sub["has_text_band"] > 0.5:
        layout_type = "Sparse / Closing Text" if other_is_blank else "Mixed (Image + Text)"
        detected_lines = int(round(sub["band_lines"]))
    elif is_sparse_colophon or (
        2 <= len(peaks) <= 8 and float(inner_g.std()) < 30.0 and vp_ratio < 0.35 and full_horiz_dens >= 4.5
    ):
        layout_type = "Sparse / Closing Text"
        detected_lines = len(peaks)
    else:
        layout_type = "Non-Text / Artwork"
        detected_lines = 0

    active_g = inner_g
    active_rgb = inner_rgb
    active_sat = sat
    if layout_type in ("Mixed (Image + Text)", "Sparse / Closing Text") and sub["has_text_band"] > 0.5:
        as_y1 = int(round(ih * sub["band_start"]))
        as_y2 = int(round(ih * sub["band_end"]))
        active_g = inner_g[as_y1:as_y2, :]
        active_rgb = inner_rgb[as_y1:as_y2, :]
        active_sat = sat[as_y1:as_y2, :]

    horiz_char_density = (
        sub["band_dens"]
        if (layout_type in ("Mixed (Image + Text)", "Sparse / Closing Text") and sub["has_text_band"] > 0.5)
        else full_horiz_dens
    )

    ah, aw = active_g.shape
    p05, p50, p85, p95 = np.percentile(active_g, [5, 50, 85, 95])
    contrast_p95_p05 = float(p95 - p05)
    ink_p02 = float(np.percentile(active_g, 2))
    ink_bg_gap = float(p85 - ink_p02)

    grid = 6
    bmeds = []
    for r in range(grid):
        for c in range(grid):
            blk = active_g[r * ah // grid : (r + 1) * ah // grid, c * aw // grid : (c + 1) * aw // grid]
            if blk.size > 0:
                bmeds.append(float(np.percentile(blk, 78)))
    bg_std = float(np.std(bmeds)) if bmeds else 0.0
    blotch_frac = float((active_g < (float(p85) - 52.0)).mean())

    lap = (
        -4.0 * active_g[1:-1, 1:-1]
        + active_g[:-2, 1:-1]
        + active_g[2:, 1:-1]
        + active_g[1:-1, :-2]
        + active_g[1:-1, 2:]
    )
    sharpness = float(np.std(lap)) if lap.size else 0.0

    inner_area_ratio = ((x2 - x1) * (y2 - y1)) / float(w * h)
    margin_w = max(4, x1 - int(w * 0.03) - 6)
    lband = gray[int(h * 0.16) : int(h * 0.44), int(w * 0.03) : int(w * 0.03) + margin_w]
    if not is_synthetic and lband.size > 20:
        lb_p85 = float(np.percentile(lband, 85))
        margin_stamp_ink = float((lband < max(40.0, lb_p85 - 55.0)).mean())
    else:
        margin_stamp_ink = 0.0

    active_sat_mean = float(active_sat.mean())
    active_sat_gt20 = float((active_sat > 0.20).mean())
    active_warm_gold = float(((active_rgb[:, :, 0] - active_rgb[:, :, 2] > 25.0) & (active_sat > 0.18)).mean())

    tags: List[str] = []
    if is_modern_front_matter:
        tags.extend(["Non-Text / Artwork", "Modern Front-Matter"])
    elif layout_type == "Non-Text / Artwork":
        tags.append("Non-Text / Artwork")
    else:
        if layout_type == "Mixed (Image + Text)":
            tags.append("Mixed (Image + Text)")
        elif layout_type == "Sparse / Closing Text":
            tags.append("Sparse / Closing Text")

        if active_sat_mean >= 0.10 or active_warm_gold >= 0.10 or active_sat_gt20 >= 0.20:
            tags.append("Golden / Color-Ruled")
        if not is_synthetic and (inner_area_ratio <= 0.44 or margin_stamp_ink >= 0.45):
            tags.append("Wide Margins / Stamps")
        if ink_bg_gap < 115.0 or (not is_synthetic and contrast_p95_p05 < 168.0):
            tags.append("Faded / Low Contrast")
        if bg_std >= 12.0:
            tags.append("Stained / Uneven Lighting")
        if sharpness < 50.0:
            tags.append("Blur / Soft Focus")
        if (not is_synthetic and (vp_ratio >= 0.175 or (0.0 < pitch_ratio <= 0.044))) or (
            is_synthetic and vp_ratio >= 0.10
        ):
            tags.append("Tightly Spaced / Dense")
        if not tags:
            tags.append("Standard / Clean")

    if layout_type == "Non-Text / Artwork":
        primary_category = "Non-Text / Artwork"
    elif layout_type == "Mixed (Image + Text)":
        primary_category = "Mixed (Image + Text)"
    elif layout_type == "Sparse / Closing Text":
        primary_category = "Sparse / Closing Text"
    elif "Golden / Color-Ruled" in tags:
        primary_category = "Golden / Color-Ruled"
    elif "Faded / Low Contrast" in tags or "Blur / Soft Focus" in tags:
        primary_category = "Faded / Blur / Degraded"
    elif "Stained / Uneven Lighting" in tags:
        primary_category = "Stained / Uneven Lighting"
    elif "Tightly Spaced / Dense" in tags:
        primary_category = "Tightly Spaced / Dense"
    elif "Wide Margins / Stamps" in tags:
        primary_category = "Wide Margins / Stamps"
    else:
        primary_category = "Standard / Clean"

    if layout_type == "Non-Text / Artwork":
        image_quality = None
        layout_score = None
    else:
        penalty = 0.0
        if is_synthetic:
            penalty += clamp((180.0 - ink_bg_gap) * 0.09, 0.0, 10.0)
            penalty += clamp((48.0 - sharpness) * 0.42, 0.0, 12.0)
            penalty += clamp(active_sat_mean * 60.0, 0.0, 18.0)
            penalty += clamp(active_warm_gold * 26.0, 0.0, 26.0)
            penalty += clamp(bg_std * 1.4, 0.0, 16.0)
            penalty += clamp(vp_ratio * 42.0, 0.0, 8.0)
            image_quality = round(clamp(97.0 - penalty), 2)
            layout_score = 100.0
        else:
            penalty += clamp((195.0 - contrast_p95_p05) * 0.22, 0.0, 24.0)
            penalty += clamp((145.0 - ink_bg_gap) * 0.25, 0.0, 20.0)
            penalty += clamp((68.0 - sharpness) * 0.45, 0.0, 22.0)
            penalty += clamp(active_sat_mean * 38.0, 0.0, 16.0)
            penalty += clamp(active_warm_gold * 14.0, 0.0, 10.0)
            penalty += clamp((bg_std - 6.0) * 0.85, 0.0, 16.0)
            penalty += clamp((vp_ratio - 0.12) * 55.0, 0.0, 12.0)
            penalty += clamp((0.44 - inner_area_ratio) * 65.0, 0.0, 8.0)
            penalty += clamp((margin_stamp_ink - 0.28) * 18.0, 0.0, 5.0)
            image_quality = round(clamp(96.0 - penalty), 2)

            if layout_type == "Full-Text":
                l_pen = 0.0
                l_pen += clamp(line_cv * 120.0, 0.0, 30.0)
                if detected_lines != 21:
                    l_pen += clamp(abs(detected_lines - 21) * 4.0, 0.0, 25.0)
                if fft_21 < 0.70:
                    l_pen += clamp((0.70 - fft_21) * 40.0, 0.0, 20.0)
                layout_score = round(clamp(100.0 - l_pen), 2)
            elif layout_type == "Mixed (Image + Text)":
                l_pen = clamp(sub["band_cv"] * 120.0, 0.0, 30.0)
                if sub["band_fft"] < 0.55:
                    l_pen += clamp((0.55 - sub["band_fft"]) * 35.0, 0.0, 18.0)
                layout_score = round(clamp(100.0 - l_pen), 2)
            else:
                l_pen = clamp(line_cv * 90.0, 0.0, 20.0)
                layout_score = round(clamp(95.0 - l_pen), 2)

    return {
        "page": canonical_page_id(image_path.name),
        "file": image_path.name,
        "width": w0,
        "height": h0,
        "inner_box": [x1, y1, x2, y2],
        "inner_area_ratio": round(inner_area_ratio, 4),
        "margin_stamp_ink": round(margin_stamp_ink, 4),
        "layout_type": layout_type,
        "primary_category": primary_category,
        "categories": tags,
        "detected_lines": detected_lines,
        "fft_21": round(fft_21, 4),
        "fft_peak_freq": fft_peak_freq,
        "fft_peak_val": round(fft_peak_val, 4),
        "line_cv": round(line_cv if layout_type != "Mixed (Image + Text)" else sub["band_cv"], 4),
        "pitch_ratio": round(pitch_ratio, 4),
        "valley_peak_ratio": round(vp_ratio, 4),
        "horiz_char_density": round(horiz_char_density, 3),
        "sat_mean": round(active_sat_mean, 4),
        "sat_gt20_frac": round(active_sat_gt20, 4),
        "warm_gold_frac": round(active_warm_gold, 4),
        "contrast_p95_p05": round(contrast_p95_p05, 2),
        "ink_bg_gap": round(ink_bg_gap, 2),
        "bg_std": round(bg_std, 2),
        "blotch_frac": round(blotch_frac, 4),
        "sharpness": round(sharpness, 2),
        "image_quality_score": image_quality,
        "image_layout_score": layout_score,
        "subwindow_lines": int(round(sub["band_lines"])),
        "subwindow_fft": round(sub["band_fft"], 4),
        "subwindow_band": f"{sub['band_start']:.2f}-{sub['band_end']:.2f}" if sub["has_text_band"] > 0.5 else "",
    }


def levenshtein_distance(a: Sequence[str], b: Sequence[str]) -> int:
    m, n = len(a), len(b)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    curr = [0] * (n + 1)
    for i, ac in enumerate(a):
        curr[0] = i + 1
        for j, bc in enumerate(b):
            cost = 0 if ac == bc else 1
            v_del = prev[j + 1] + 1
            v_ins = curr[j] + 1
            v_sub = prev[j] + cost
            curr[j + 1] = v_del if v_del < v_ins and v_del < v_sub else (v_ins if v_ins < v_sub else v_sub)
        prev, curr = curr, prev
    return prev[n]


def normalize_nospace(text: str) -> str:
    return re.sub(r"\s+", "", text)


def analyze_ocr_text(text: str, layout_type: Optional[str] = None, audit_entry: Optional[Dict[str, object]] = None) -> Dict[str, object]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    n_lines = len(lines)
    nospace = normalize_nospace(text)
    total_chars = len(nospace)
    html_hits = len(HTML_TAG_RE.findall(text))
    latin_hits = len(LATIN_RE.findall(text))
    noise_hits = len(NON_DEVA_NOISE_RE.findall(text))
    pipe_hits = text.count("|")
    dandas = text.count("।") + text.count("॥")

    orphan_matras = 0
    for ln in lines:
        for idx, ch in enumerate(ln):
            if ch in DEVANAGARI_MATRAS:
                if idx == 0 or ln[idx - 1].isspace():
                    orphan_matras += 1

    short_lines = sum(1 for ln in lines if len(normalize_nospace(ln)) < 18)
    long_lines = sum(1 for ln in lines if len(normalize_nospace(ln)) > 90)
    avg_len = (sum(len(normalize_nospace(ln)) for ln in lines) / n_lines) if n_lines else 0.0

    noise_ratio = (noise_hits + 2 * html_hits + 2 * latin_hits) / float(max(1, total_chars))
    orphan_ratio = orphan_matras / float(max(1, total_chars))

    penalty = 0.0
    penalty += clamp(noise_ratio * 450.0, 0.0, 35.0)
    penalty += clamp(pipe_hits * 1.5, 0.0, 12.0)
    penalty += clamp(orphan_ratio * 350.0, 0.0, 20.0)
    if total_chars < 60:
        penalty += 30.0
    elif dandas == 0 and total_chars > 300:
        penalty += 8.0
    if layout_type in ("Mixed (Image + Text)", "Sparse / Closing Text"):
        penalty += clamp(long_lines * 4.0, 0.0, 15.0)
    else:
        penalty += clamp(short_lines * 2.5, 0.0, 22.0)
        penalty += clamp(long_lines * 4.0, 0.0, 15.0)

    text_health = round(clamp(100.0 - penalty), 2)

    audit_layout_score: Optional[float] = None
    audit_flags: List[str] = []
    if audit_entry is not None:
        audit_flags = list(audit_entry.get("flags", []))
        lc = int(audit_entry.get("line_count", n_lines))
        sl = int(audit_entry.get("short_lines", short_lines))
        if layout_type in ("Mixed (Image + Text)", "Sparse / Closing Text"):
            audit_layout_score = round(clamp(100.0 - sl * 6.0), 2)
        else:
            dev = abs(lc - 21)
            audit_layout_score = round(clamp(100.0 - dev * 4.5 - sl * 3.0), 2)

    return {
        "ocr_lines": n_lines,
        "ocr_chars_nospace": total_chars,
        "ocr_avg_line_len": round(avg_len, 1),
        "ocr_short_lines": short_lines,
        "ocr_dandas": dandas,
        "ocr_ascii_pipes": pipe_hits,
        "ocr_latin_chars": latin_hits,
        "ocr_html_tags": html_hits,
        "ocr_orphan_matras": orphan_matras,
        "ocr_noise_ratio": round(noise_ratio, 5),
        "text_health_score": text_health,
        "audit_layout_score": audit_layout_score,
        "audit_flags": audit_flags,
    }


def load_text_map_from_dir(folder: Optional[Path]) -> Dict[str, str]:
    texts: Dict[str, str] = {}
    if not folder or not folder.exists():
        return texts
    for p in sorted(folder.glob("*.txt")):
        key = canonical_page_id(p.name)
        if key not in texts or "training_fit" in p.name:
            texts[key] = p.read_text(encoding="utf-8", errors="replace")
    return texts


def load_text_map_from_zip(zip_path: Optional[Path]) -> Dict[str, str]:
    texts: Dict[str, str] = {}
    if not zip_path or not zip_path.exists():
        return texts
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir() or not info.filename.lower().endswith(".txt"):
                continue
            key = canonical_page_id(info.filename)
            texts[key] = zf.read(info).decode("utf-8", errors="replace")
    return texts


def load_gt_map(gt_dir: Optional[Path]) -> Dict[str, str]:
    texts: Dict[str, str] = {}
    if not gt_dir or not gt_dir.exists():
        return texts
    for p in sorted(gt_dir.glob("*_training_fit_ocr.txt")):
        texts[canonical_page_id(p.name)] = p.read_text(encoding="utf-8", errors="replace")
    return texts


def load_audit_map(audit_json: Optional[Path]) -> Dict[str, Dict[str, object]]:
    mapping: Dict[str, Dict[str, object]] = {}
    if not audit_json or not audit_json.exists():
        return mapping
    data = json.loads(audit_json.read_text(encoding="utf-8"))
    for entry in data.get("pages", []):
        key = canonical_page_id(str(entry.get("page", "")))
        mapping[key] = entry
    return mapping


def assign_tier(score: Optional[float], layout_type: Optional[str]) -> str:
    if layout_type == "Non-Text / Artwork" or score is None:
        return "N/A (Artwork)"
    if score >= 80.0:
        return "High"
    if score >= 60.0:
        return "Medium"
    return "Low"


def combine_confidence(row: Dict[str, object]) -> Tuple[Optional[float], str]:
    layout_type = str(row.get("layout_type") or "")
    if layout_type == "Non-Text / Artwork":
        return None, "N/A (Artwork)"
    img_q = row.get("image_quality_score")
    img_l = row.get("image_layout_score")
    aud_l = row.get("audit_layout_score")
    txt_h = row.get("text_health_score")
    agr = row.get("cross_model_agreement")

    if img_q is not None and img_l is not None:
        layout = float(img_l) if aud_l is None else (0.5 * float(img_l) + 0.5 * float(aud_l))
        if txt_h is not None and agr is not None:
            score = 0.40 * float(img_q) + 0.20 * layout + 0.20 * float(txt_h) + 0.20 * float(agr)
            mode = "full_img_layout_text_cross"
        elif txt_h is not None:
            score = 0.45 * float(img_q) + 0.25 * layout + 0.30 * float(txt_h)
            mode = "img_layout_text"
        else:
            score = 0.65 * float(img_q) + 0.35 * layout
            mode = "img_layout_only"
        return round(clamp(score), 2), mode

    if txt_h is not None:
        layout = float(aud_l) if aud_l is not None else float(txt_h)
        score = (0.45 * layout + 0.55 * float(txt_h)) * 0.88
        return round(clamp(score), 2), "text_layout_only"

    return None, "unscored"


def build_category_summary(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    by_cat: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for r in rows:
        by_cat[str(r.get("primary_category", "Unknown"))].append(r)

    summary = []
    for cat, items in sorted(by_cat.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        scores = [float(x["confidence_score"]) for x in items if x.get("confidence_score") is not None]
        iqs = [float(x["image_quality_score"]) for x in items if x.get("image_quality_score") is not None]
        lss = [float(x["effective_layout_score"]) for x in items if x.get("effective_layout_score") is not None]
        ths = [float(x["text_health_score"]) for x in items if x.get("text_health_score") is not None]
        accs = [float(x["gt_primary_acc"]) for x in items if x.get("gt_primary_acc") is not None]
        tier_counts = Counter(str(x.get("confidence_tier")) for x in items)
        summary.append(
            {
                "category": cat,
                "pages": len(items),
                "high": tier_counts.get("High", 0),
                "medium": tier_counts.get("Medium", 0),
                "low": tier_counts.get("Low", 0),
                "na_artwork": tier_counts.get("N/A (Artwork)", 0),
                "mean_confidence": round(sum(scores) / len(scores), 2) if scores else None,
                "mean_image_quality": round(sum(iqs) / len(iqs), 2) if iqs else None,
                "mean_layout_score": round(sum(lss) / len(lss), 2) if lss else None,
                "mean_text_health": round(sum(ths) / len(ths), 2) if ths else None,
                "mean_gt_acc": round(sum(accs) / len(accs), 2) if accs else None,
            }
        )
    return summary


def write_csv(path: Path, rows: List[Dict[str, object]], fieldnames: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            flat = dict(r)
            if isinstance(flat.get("categories"), list):
                flat["categories"] = " | ".join(str(x) for x in flat["categories"])
            if isinstance(flat.get("audit_flags"), list):
                flat["audit_flags"] = " | ".join(str(x) for x in flat["audit_flags"])
            writer.writerow(flat)


def fmt_opt(val: object, suffix: str = "") -> str:
    if val is None or val == "":
        return "N/A"
    return f"{float(val):.2f}{suffix}"


def write_markdown_summary(
    path: Path,
    img_summary: List[Dict[str, object]],
    text_summary: List[Dict[str, object]],
    synth_rows: List[Dict[str, object]],
    gt_rows: List[Dict[str, object]],
    total_images: int,
    total_text_only: int,
) -> None:
    lines: List[str] = []
    lines.append("# Degradation-Category Confidence Audit")
    lines.append("")
    lines.append(f"- Image-analyzed pages: `{total_images}`")
    lines.append(f"- Text/layout-only corpus pages (no local scan): `{total_text_only}`")
    lines.append("")

    if img_summary:
        lines.append("## 1. Category-Wise Confidence (Image-Analyzed Pages)")
        lines.append("")
        lines.append("| Primary Category | Pages | High | Med | Low | N/A | Mean Confidence | Mean Img Quality | Mean Layout | Mean Text Health | Measured GT Acc |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for s in img_summary:
            lines.append(
                f"| {s['category']} | {s['pages']} | {s['high']} | {s['medium']} | {s['low']} | {s['na_artwork']} | "
                f"{fmt_opt(s['mean_confidence'], '%')} | {fmt_opt(s['mean_image_quality'])} | "
                f"{fmt_opt(s['mean_layout_score'])} | {fmt_opt(s['mean_text_health'])} | {fmt_opt(s['mean_gt_acc'], '%')} |"
            )
        lines.append("")

    if text_summary:
        lines.append("## 2. Corpus Text & Layout Audit (No Local Scans Yet)")
        lines.append("")
        lines.append("| Group | Pages | High | Med | Low | Mean Confidence | Mean Layout | Mean Text Health |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for s in text_summary:
            lines.append(
                f"| {s['category']} | {s['pages']} | {s['high']} | {s['medium']} | {s['low']} | "
                f"{fmt_opt(s['mean_confidence'], '%')} | {fmt_opt(s['mean_layout_score'])} | {fmt_opt(s['mean_text_health'])} |"
            )
        lines.append("")

    if synth_rows:
        lines.append("## 3. Synthetic Degradation Calibration (L0-L3)")
        lines.append("")
        lines.append("| Sample | Predicted Image Quality | Actual Qwen2.5-VL-3B Char Acc | Sharpness | Ink-BG Gap | Warm Gold | BG Std |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in synth_rows:
            lines.append(
                f"| {r['file']} | {fmt_opt(r['image_quality_score'], '%')} | {fmt_opt(r.get('synth_actual_acc'), '%')} | "
                f"{fmt_opt(r['sharpness'])} | {fmt_opt(r['ink_bg_gap'])} | {fmt_opt(r['warm_gold_frac'])} | {fmt_opt(r['bg_std'])} |"
            )
        lines.append("")

    if gt_rows:
        lines.append("## 4. Checked Ground-Truth Calibration (84 Lines)")
        lines.append("")
        lines.append("| Page | Primary Category | Predicted Confidence | Tier | DevaCTC Char Acc | Surya 2.5 Char Acc | Cross-Model Agreement |")
        lines.append("| --- | --- | ---: | --- | ---: | ---: | ---: |")
        for r in gt_rows:
            lines.append(
                f"| {r['page']} | {r['primary_category']} | {fmt_opt(r['confidence_score'], '%')} | {r['confidence_tier']} | "
                f"{fmt_opt(r.get('gt_primary_acc'), '%')} | {fmt_opt(r.get('gt_alt_acc'), '%')} | {fmt_opt(r.get('cross_model_agreement'), '%')} |"
            )
        lines.append("")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def bar_color(tier_or_val: float) -> Tuple[int, int, int]:
    if tier_or_val >= 80.0:
        return (31, 138, 91)
    if tier_or_val >= 60.0:
        return (217, 145, 22)
    return (199, 62, 58)


def render_dashboard_png(
    out_path: Path,
    img_summary: List[Dict[str, object]],
    synth_rows: List[Dict[str, object]],
    gt_rows: List[Dict[str, object]],
    text_rows: List[Dict[str, object]],
    title: str,
) -> None:
    width, height = 1600, 960
    img = Image.new("RGB", (width, height), (248, 250, 253))
    draw = ImageDraw.Draw(img)

    f_title = load_font(30)
    f_sub = load_font(17)
    f_head = load_font(20)
    f_body = load_font(16)
    f_small = load_font(14)

    draw.rectangle([0, 0, width, 92], fill=(18, 42, 74))
    draw.text((40, 22), title, fill=(255, 255, 255), font=f_title)
    draw.text(
        (40, 60),
        "Multi-signal reliability audit: image quality, layout-aware slicing (fair to mixed image+text pages), text health & cross-model agreement",
        fill=(206, 220, 238),
        font=f_sub,
    )

    def panel(x1: int, y1: int, x2: int, y2: int, heading: str) -> None:
        draw.rounded_rectangle([x1, y1, x2, y2], radius=12, fill=(255, 255, 255), outline=(218, 225, 236), width=2)
        draw.text((x1 + 22, y1 + 16), heading, fill=(20, 44, 78), font=f_head)
        draw.line([x1 + 22, y1 + 48, x2 - 22, y1 + 48], fill=(230, 236, 245), width=2)

    panel(36, 118, 860, 540, "1. Category-Wise Page Count & Mean Confidence")
    y = 176
    for s in img_summary[:9]:
        cat = str(s["category"])
        pages = int(s["pages"])
        conf = s["mean_confidence"]
        draw.text((58, y + 4), f"{cat} ({pages})", fill=(35, 48, 66), font=f_body)
        bx1, bx2 = 365, 760
        bw = bx2 - bx1
        draw.rounded_rectangle([bx1, y + 2, bx2, y + 24], radius=5, fill=(235, 240, 247))
        if conf is None:
            draw.rounded_rectangle([bx1, y + 2, bx1 + int(bw * 0.12), y + 24], radius=5, fill=(138, 148, 165))
            draw.text((bx2 + 12, y + 4), "N/A", fill=(95, 106, 122), font=f_body)
        else:
            cval = float(conf)
            fill_w = max(8, int(bw * clamp(cval) / 100.0))
            draw.rounded_rectangle([bx1, y + 2, bx1 + fill_w, y + 24], radius=5, fill=bar_color(cval))
            draw.text((bx2 + 12, y + 4), f"{cval:.1f}%", fill=(25, 36, 52), font=f_body)
        y += 35
    draw.rectangle([58, 504, 74, 520], fill=(31, 138, 91))
    draw.text((82, 503), "High (>=80%)", fill=(50, 62, 78), font=f_small)
    draw.rectangle([200, 504, 216, 520], fill=(217, 145, 22))
    draw.text((224, 503), "Medium (60-79.9%)", fill=(50, 62, 78), font=f_small)
    draw.rectangle([380, 504, 396, 520], fill=(199, 62, 58))
    draw.text((404, 503), "Low (<60%)", fill=(50, 62, 78), font=f_small)
    draw.rectangle([510, 504, 526, 520], fill=(138, 148, 165))
    draw.text((534, 503), "N/A (Artwork)", fill=(50, 62, 78), font=f_small)

    panel(890, 118, 1564, 540, "2. Synthetic Aging Calibration (L0-L3)")
    gx1, gy1, gx2, gy2 = 965, 200, 1515, 455
    draw.line([gx1, gy2, gx2, gy2], fill=(120, 134, 154), width=2)
    draw.line([gx1, gy1, gx1, gy2], fill=(120, 134, 154), width=2)
    for tick in (0, 25, 50, 75, 100):
        ty = gy2 - int((gy2 - gy1) * tick / 100.0)
        draw.line([gx1, ty, gx2, ty], fill=(235, 240, 247), width=1)
        draw.text((gx1 - 42, ty - 8), f"{tick}%", fill=(90, 102, 118), font=f_small)
    if synth_rows:
        slot = (gx2 - gx1) / float(len(synth_rows))
        for i, r in enumerate(synth_rows):
            cx = int(gx1 + slot * (i + 0.5))
            pred = float(r.get("image_quality_score") or 0.0)
            act = float(r.get("synth_actual_acc") or 0.0)
            ph = int((gy2 - gy1) * clamp(pred) / 100.0)
            ah = int((gy2 - gy1) * clamp(act) / 100.0)
            draw.rectangle([cx - 32, gy2 - ph, cx - 4, gy2], fill=(34, 102, 186))
            draw.rectangle([cx + 4, gy2 - ah, cx + 32, gy2], fill=(230, 126, 34))
            draw.text((cx - 34, gy2 - ph - 20), f"{pred:.0f}", fill=(24, 72, 138), font=f_small)
            draw.text((cx + 6, gy2 - ah - 20), f"{act:.0f}", fill=(176, 92, 16), font=f_small)
            lbl = Path(str(r["file"])).stem.replace("degrad_level_", "L").replace("_", " ")
            draw.text((cx - 38, gy2 + 10), lbl, fill=(40, 52, 68), font=f_small)
    draw.rectangle([965, 498, 983, 514], fill=(34, 102, 186))
    draw.text((990, 497), "Predicted Img Quality Score", fill=(45, 58, 74), font=f_small)
    draw.rectangle([1215, 498, 1233, 514], fill=(230, 126, 34))
    draw.text((1240, 497), "Actual Qwen2.5-VL Char Acc", fill=(45, 58, 74), font=f_small)

    panel(36, 566, 860, 926, "3. Ground-Truth Pages: Confidence vs. Measured Accuracy")
    if gt_rows:
        cx1, cy1, cx2, cy2 = 100, 646, 818, 862
        draw.line([cx1, cy2, cx2, cy2], fill=(120, 134, 154), width=2)
        draw.line([cx1, cy1, cx1, cy2], fill=(120, 134, 154), width=2)
        for tick in (0, 25, 50, 75, 100):
            ty = cy2 - int((cy2 - cy1) * tick / 100.0)
            draw.line([cx1, ty, cx2, ty], fill=(235, 240, 247), width=1)
            draw.text((cx1 - 42, ty - 8), f"{tick}%", fill=(90, 102, 118), font=f_small)
        slot = (cx2 - cx1) / float(len(gt_rows))
        for i, r in enumerate(gt_rows):
            cx = int(cx1 + slot * (i + 0.5))
            vals = [
                (float(r.get("confidence_score") or 0.0), (31, 138, 91), -42, -16),
                (float(r.get("gt_primary_acc") or 0.0), (34, 102, 186), -13, 13),
                (float(r.get("gt_alt_acc") or 0.0), (217, 145, 22), 16, 42),
            ]
            for v, col, dx1, dx2 in vals:
                bh = int((cy2 - cy1) * clamp(v) / 100.0)
                draw.rectangle([cx + dx1, cy2 - bh, cx + dx2, cy2], fill=col)
                draw.text((cx + dx1, cy2 - bh - 18), f"{v:.0f}", fill=col, font=f_small)
            draw.text((cx - 34, cy2 + 8), str(r["page"]), fill=(35, 48, 66), font=f_small)
        draw.rectangle([100, 892, 116, 908], fill=(31, 138, 91))
        draw.text((124, 891), "Predicted Confidence", fill=(45, 58, 74), font=f_small)
        draw.rectangle([300, 892, 316, 908], fill=(34, 102, 186))
        draw.text((324, 891), "DevaCTC Actual Acc", fill=(45, 58, 74), font=f_small)
        draw.rectangle([490, 892, 506, 908], fill=(217, 145, 22))
        draw.text((514, 891), "Surya 2.5 Actual Acc", fill=(45, 58, 74), font=f_small)
    else:
        draw.text((62, 680), "No ground-truth directory provided for this run.", fill=(100, 112, 128), font=f_body)

    panel(890, 566, 1564, 926, "4. Corpus Reliability Tiers (Text + Layout Only)")
    if text_rows:
        tc = Counter(str(r.get("confidence_tier")) for r in text_rows)
        total = len(text_rows)
        ty = 656
        for label, col in (("High (>=80%)", (31, 138, 91)), ("Medium (60-79.9%)", (217, 145, 22)), ("Low (<60%)", (199, 62, 58))):
            key = label.split()[0]
            cnt = tc.get(key, 0)
            pct = (cnt / float(total) * 100.0) if total else 0.0
            draw.text((920, ty + 6), f"{label}", fill=(35, 48, 66), font=f_body)
            bx1, bx2 = 1130, 1435
            bw = bx2 - bx1
            draw.rounded_rectangle([bx1, ty + 4, bx2, ty + 34], radius=6, fill=(235, 240, 247))
            if cnt > 0:
                draw.rounded_rectangle([bx1, ty + 4, bx1 + max(8, int(bw * pct / 100.0)), ty + 34], radius=6, fill=col)
            draw.text((bx2 + 12, ty + 6), f"{cnt} ({pct:.1f}%)", fill=(25, 36, 52), font=f_body)
            ty += 58
        scores = [float(r["confidence_score"]) for r in text_rows if r.get("confidence_score") is not None]
        mean_c = (sum(scores) / len(scores)) if scores else 0.0
        draw.text((920, 845), f"Total audited text-only pages: {total} | Mean confidence: {mean_c:.2f}%", fill=(48, 62, 82), font=f_body)
        draw.text((920, 876), "Note: Run Run_1048_Degradation_Audit.ipynb on Colab for all 1,048 scans.", fill=(98, 110, 126), font=f_small)
    else:
        total_img = sum(int(s["pages"]) for s in img_summary)
        draw.text((920, 680), f"Full image analysis completed for {total_img} pages.", fill=(48, 62, 82), font=f_body)
        tc = Counter()
        for s in img_summary:
            tc["High"] += int(s["high"])
            tc["Medium"] += int(s["medium"])
            tc["Low"] += int(s["low"])
            tc["N/A (Artwork)"] += int(s["na_artwork"])
        ty = 724
        for key, col in (("High", (31, 138, 91)), ("Medium", (217, 145, 22)), ("Low", (199, 62, 58)), ("N/A (Artwork)", (138, 148, 165))):
            cnt = tc.get(key, 0)
            pct = (cnt / float(max(1, total_img)) * 100.0)
            draw.text((920, ty + 4), f"{key}", fill=(35, 48, 66), font=f_body)
            bx1, bx2 = 1090, 1410
            draw.rounded_rectangle([bx1, ty + 4, bx2, ty + 28], radius=5, fill=(235, 240, 247))
            if cnt > 0:
                draw.rounded_rectangle([bx1, ty + 4, bx1 + max(8, int((bx2 - bx1) * pct / 100.0)), ty + 28], radius=5, fill=col)
            draw.text((bx2 + 12, ty + 4), f"{cnt} ({pct:.1f}%)", fill=(25, 36, 52), font=f_small)
            ty += 44

    img.save(out_path)


def collect_images(images_dir: Optional[Path]) -> List[Path]:
    if not images_dir or not images_dir.exists():
        return []
    found: List[Path] = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
        found.extend(images_dir.glob(ext))
    unique = {p.resolve(): p for p in found}
    return sorted(unique.values(), key=lambda p: p.name.lower())


def run_pipeline(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    primary_ocr = load_text_map_from_dir(args.ocr_dir)
    alt_ocr = load_text_map_from_zip(args.alt_ocr_zip) if args.alt_ocr_zip else load_text_map_from_dir(args.alt_ocr_dir)
    gt_map = load_gt_map(args.gt_dir)
    audit_map = load_audit_map(args.audit_json)

    img_paths = collect_images(args.images_dir)
    image_rows: List[Dict[str, object]] = []

    for idx, img_path in enumerate(img_paths, start=1):
        rec = analyze_image(img_path, is_synthetic=False)
        pg = str(rec["page"])
        layout_type = str(rec["layout_type"])
        rec["data_mode"] = "image"

        if pg in primary_ocr and layout_type != "Non-Text / Artwork":
            ocr_info = analyze_ocr_text(primary_ocr[pg], layout_type=layout_type, audit_entry=audit_map.get(pg))
            rec.update(ocr_info)
        else:
            rec["text_health_score"] = None
            rec["audit_layout_score"] = None
            rec["audit_flags"] = list(audit_map.get(pg, {}).get("flags", []))

        if pg in primary_ocr and pg in alt_ocr and layout_type != "Non-Text / Artwork":
            h1 = list(normalize_nospace(primary_ocr[pg]))
            h2 = list(normalize_nospace(alt_ocr[pg]))
            dist = levenshtein_distance(h1, h2)
            denom = max(1, max(len(h1), len(h2)))
            rec["cross_model_agreement"] = round(clamp(100.0 - dist / float(denom) * 100.0), 2)
        else:
            rec["cross_model_agreement"] = None

        if pg in gt_map and layout_type != "Non-Text / Artwork":
            ref = list(normalize_nospace(gt_map[pg]))
            if pg in primary_ocr:
                d1 = levenshtein_distance(list(normalize_nospace(primary_ocr[pg])), ref)
                rec["gt_primary_acc"] = round(clamp(100.0 - d1 / float(max(1, len(ref))) * 100.0), 2)
            if pg in alt_ocr:
                d2 = levenshtein_distance(list(normalize_nospace(alt_ocr[pg])), ref)
                rec["gt_alt_acc"] = round(clamp(100.0 - d2 / float(max(1, len(ref))) * 100.0), 2)

        conf, mode = combine_confidence(rec)
        rec["confidence_score"] = conf
        rec["confidence_mode"] = mode
        rec["confidence_tier"] = assign_tier(conf, layout_type)
        rec["effective_layout_score"] = rec.get("image_layout_score")
        image_rows.append(rec)
        if idx % 50 == 0 or idx == len(img_paths):
            print(f"[images] processed {idx}/{len(img_paths)}")

    analyzed_ids = {str(r["page"]) for r in image_rows}
    text_only_rows: List[Dict[str, object]] = []
    for pg in sorted(primary_ocr.keys()):
        if pg in analyzed_ids:
            continue
        aud = audit_map.get(pg)
        ocr_info = analyze_ocr_text(primary_ocr[pg], layout_type=None, audit_entry=aud)
        lc = int(ocr_info["ocr_lines"])
        if lc <= 8:
            layout_label = "Sparse / Closing Text (Text-Only)"
            ocr_info = analyze_ocr_text(primary_ocr[pg], layout_type="Sparse / Closing Text", audit_entry=aud)
        elif lc == 21 and int(ocr_info["ocr_short_lines"]) == 0:
            layout_label = "21-Line Clean (Text-Only)"
        elif 20 <= lc <= 26:
            layout_label = "Line-Split / Flagged (Text-Only)"
        else:
            layout_label = "Outlier Line Count (Text-Only)"
        row: Dict[str, object] = {
            "page": pg,
            "file": f"{pg}.txt",
            "data_mode": "text_only",
            "layout_type": layout_label,
            "primary_category": layout_label,
            "categories": [layout_label],
            "image_quality_score": None,
            "image_layout_score": None,
            "cross_model_agreement": None,
        }
        row.update(ocr_info)
        conf, mode = combine_confidence(row)
        row["confidence_score"] = conf
        row["confidence_mode"] = mode
        row["confidence_tier"] = assign_tier(conf, layout_label)
        row["effective_layout_score"] = row.get("audit_layout_score")
        text_only_rows.append(row)

    synth_rows: List[Dict[str, object]] = []
    if args.synthetic_dir and args.synthetic_dir.exists():
        for sp in sorted(args.synthetic_dir.glob("degrad_level_*.png")):
            srec = analyze_image(sp, is_synthetic=True)
            srec["synth_actual_acc"] = SYNTH_ACCURACY.get(sp.stem)
            synth_rows.append(srec)

    img_summary = build_category_summary(image_rows)
    text_summary = build_category_summary(text_only_rows)
    gt_rows = [r for r in image_rows if r.get("gt_primary_acc") is not None]
    special_rows = [
        r for r in image_rows if str(r.get("layout_type")) in ("Mixed (Image + Text)", "Sparse / Closing Text", "Non-Text / Artwork")
    ]

    all_rows = image_rows + text_only_rows
    fieldnames = [
        "page",
        "file",
        "data_mode",
        "layout_type",
        "primary_category",
        "categories",
        "confidence_score",
        "confidence_tier",
        "confidence_mode",
        "image_quality_score",
        "image_layout_score",
        "audit_layout_score",
        "text_health_score",
        "cross_model_agreement",
        "gt_primary_acc",
        "gt_alt_acc",
        "detected_lines",
        "ocr_lines",
        "ocr_short_lines",
        "ocr_dandas",
        "ocr_ascii_pipes",
        "ocr_latin_chars",
        "ocr_orphan_matras",
        "fft_21",
        "fft_peak_freq",
        "subwindow_lines",
        "subwindow_fft",
        "subwindow_band",
        "inner_area_ratio",
        "margin_stamp_ink",
        "sat_mean",
        "warm_gold_frac",
        "contrast_p95_p05",
        "ink_bg_gap",
        "bg_std",
        "sharpness",
        "valley_peak_ratio",
        "horiz_char_density",
        "audit_flags",
    ]

    write_csv(args.output_dir / "page_confidence_report.csv", all_rows, fieldnames)
    write_csv(args.output_dir / "mixed_and_artwork_pages.csv", special_rows, fieldnames)
    write_csv(
        args.output_dir / "category_summary.csv",
        img_summary,
        [
            "category",
            "pages",
            "high",
            "medium",
            "low",
            "na_artwork",
            "mean_confidence",
            "mean_image_quality",
            "mean_layout_score",
            "mean_text_health",
            "mean_gt_acc",
        ],
    )
    write_markdown_summary(
        args.output_dir / "category_summary.md",
        img_summary,
        text_summary,
        synth_rows,
        gt_rows,
        len(image_rows),
        len(text_only_rows),
    )

    payload = {
        "total_image_pages": len(image_rows),
        "total_text_only_pages": len(text_only_rows),
        "image_category_summary": img_summary,
        "text_only_summary": text_summary,
        "synthetic_calibration": synth_rows,
        "pages": all_rows,
    }
    (args.output_dir / "page_confidence_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    dash_title = f"Degradation-Category Confidence Dashboard ({len(image_rows)} Scans + {len(text_only_rows)} Text-Only)"
    if len(text_only_rows) == 0:
        dash_title = f"Degradation-Category Confidence Dashboard ({len(image_rows)} Manuscript Scans)"
    render_dashboard_png(
        args.output_dir / "confidence_dashboard.png",
        img_summary,
        synth_rows,
        gt_rows,
        text_only_rows,
        dash_title,
    )
    print(f"Saved report, CSVs, summary markdown, and dashboard PNG -> {args.output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify manuscript degradation categories and score OCR confidence.")
    parser.add_argument("--images-dir", type=Path, default=None, help="Directory of manuscript scans (*.jpg / *.png)")
    parser.add_argument("--ocr-dir", type=Path, default=None, help="Primary OCR .txt directory")
    parser.add_argument("--alt-ocr-dir", type=Path, default=None, help="Optional secondary OCR .txt directory")
    parser.add_argument("--alt-ocr-zip", type=Path, default=None, help="Optional secondary OCR .zip archive")
    parser.add_argument("--gt-dir", type=Path, default=None, help="Optional checked ground-truth directory")
    parser.add_argument("--audit-json", type=Path, default=None, help="Optional readability_audit.json path")
    parser.add_argument("--synthetic-dir", type=Path, default=None, help="Optional synthetic degrad_level_*.png folder")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for reports and charts")
    args = parser.parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
