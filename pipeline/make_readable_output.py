#!/usr/bin/env python3
"""Post-OCR readability formatter for unspaced Ramcharitmanas manuscript outputs.

Converts raw unspaced OCR lines into clean, readable Devanagari text:
1. Unicode NFC normalization & cleanup of stray artifacts (HTML tags, non-Devanagari noise).
2. Verse punctuation spacing (`।` and `॥` + verse numbers).
3. Optional lexicon-guided dynamic-programming word segmentation built from verified
   reference vocabulary (plus Awadhi/Ramcharitmanas corpus) without altering recognized glyphs.
4. Quality audit flags for line count mismatches (!= 21 lines) or truncated lines.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple


DEVANAGARI_WORD_RE = re.compile(r"[\u0900-\u097F]+")


def clean_ocr_line(line: str) -> str:
    """Normalize NFC Unicode, strip HTML tags, and standardize danda punctuation spacing."""
    line = unicodedata.normalize("NFC", line)
    line = re.sub(r"<[^>]+>", "", line)
    line = re.sub(r"[A-Za-z]+", "", line)
    line = re.sub(r"।{2,}", "॥", line)
    line = re.sub(r"\s*(॥|।)\s*", r" \1 ", line)
    line = re.sub(r"\s+", " ", line).strip()
    return line


def build_lexicon(corpus_paths: List[Path]) -> Tuple[Dict[str, float], int]:
    counts: Counter[str] = Counter()
    for p in corpus_paths:
        if not p.exists():
            continue
        text = unicodedata.normalize("NFC", p.read_text(encoding="utf-8"))
        for tok in DEVANAGARI_WORD_RE.findall(text):
            if len(tok) >= 1:
                counts[tok] += 1
    total = sum(counts.values()) or 1
    max_len = max((len(w) for w in counts), default=12)
    log_probs = {w: math.log(c / total) for w, c in counts.items()}
    return log_probs, min(max_len, 18)


def segment_devanagari_run(run: str, log_probs: Dict[str, float], max_len: int) -> str:
    """Segment an unspaced Devanagari string via DP Viterbi over known lexicon."""
    if not log_probs or len(run) <= 3:
        return run
    n = len(run)
    dp = [-1e18] * (n + 1)
    back = [0] * (n + 1)
    dp[0] = 0.0

    # Penalty for unknown substrings scales with length to prefer known words
    for i in range(1, n + 1):
        for j in range(max(0, i - max_len), i):
            piece = run[j:i]
            # Never split on a dependent mark or immediately after halant (breaks conjuncts)
            if 0x093E <= ord(piece[0]) <= 0x094D or ord(piece[0]) in (0x0901, 0x0902, 0x0903, 0x093C):
                continue
            if j > 0 and ord(run[j - 1]) == 0x094D:
                continue
            if piece in log_probs:
                score = dp[j] + log_probs[piece]
            else:
                short_pen = 6.0 if len(piece) <= 2 else 0.0
                score = dp[j] - 12.0 - short_pen - 1.8 * len(piece)
            if score > dp[i]:
                dp[i] = score
                back[i] = j

    tokens: List[str] = []
    idx = n
    while idx > 0:
        prev = back[idx]
        tokens.append(run[prev:idx])
        idx = prev
    tokens.reverse()
    return " ".join(tokens)


def format_readable_page(raw_text: str, log_probs: Dict[str, float], max_len: int) -> Dict[str, object]:
    raw_lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    formatted_lines: List[str] = []
    short_lines = 0

    for ln in raw_lines:
        cleaned = clean_ocr_line(ln)
        if len(re.sub(r"\s+", "", cleaned)) < 12:
            short_lines += 1
        if log_probs:
            parts = []
            for tok in cleaned.split(" "):
                if DEVANAGARI_WORD_RE.fullmatch(tok) and len(tok) > 4:
                    parts.append(segment_devanagari_run(tok, log_probs, max_len))
                else:
                    parts.append(tok)
            cleaned = re.sub(r"\s+", " ", " ".join(parts)).strip()
        formatted_lines.append(cleaned)

    flags: List[str] = []
    if len(raw_lines) != 21:
        flags.append(f"line_count={len(raw_lines)} (expected 21)")
    if short_lines >= 3:
        flags.append(f"fragmented_lines={short_lines}")

    return {
        "line_count": len(raw_lines),
        "flags": flags,
        "readable_text": "\n".join(formatted_lines),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Format raw OCR outputs into readable Devanagari text.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory of raw page_*.txt files")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for readable files")
    parser.add_argument("--lexicon-files", type=Path, nargs="*", default=[], help="Optional spaced Devanagari texts to build word-segmentation lexicon")
    args = parser.parse_args()

    log_probs, max_len = build_lexicon(args.lexicon_files)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    audit: List[Dict[str, object]] = []

    for txt_path in sorted(args.input_dir.glob("*.txt")):
        res = format_readable_page(txt_path.read_text(encoding="utf-8"), log_probs, max_len)
        (args.output_dir / txt_path.name).write_text(str(res["readable_text"]) + "\n", encoding="utf-8")
        audit.append({"page": txt_path.stem, "line_count": res["line_count"], "flags": res["flags"]})

    (args.output_dir / "readability_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    flagged = sum(1 for a in audit if a["flags"])
    print(f"Formatted {len(audit)} pages ({flagged} flagged for line-count/fragmentation anomalies).")


if __name__ == "__main__":
    main()
