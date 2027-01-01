import argparse
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]+")
HTML_RE = re.compile(r"<[^>]+>")
LATIN_NOISE_RE = re.compile(r"[A-Za-z]+")
DUP_MATRA_RE = re.compile(r"([\u093E-\u094C\u094D\u093C\u0901\u0902\u0903])\1+")
DUP_DANDA_RE = re.compile(r"(?:\|\s*\||।\s*।|।\s*\||\|\s*।)")
VERSE_NUM_SINGLE_RE = re.compile(r"(?<!॥)\s*[।|]\s*([०-९]{1,4})\s*[।|](?!॥)")
VERSE_NUM_LEFT_RE = re.compile(r"(?<!॥)\s*[।|]\s*([०-९]{1,4})\s*॥")
VERSE_NUM_RIGHT_RE = re.compile(r"॥\s*([०-९]{1,4})\s*[।|](?!॥)")
ALLO_EQUIV = str.maketrans({"ब": "व", "ष": "ख", "श": "स", "ँ": "ं"})


def normalize_digits_ascii_to_deva(text):
    table = str.maketrans("0123456789", "०१२३४५६७८९")
    return text.translate(table)


def clean_line_diplomatic(line, convert_verse_danda=True):
    s = unicodedata.normalize("NFC", line or "").replace("\u2581", " ")
    s = HTML_RE.sub("", s)
    s = LATIN_NOISE_RE.sub("", s)
    s = s.replace("\u200c", "").replace("\u200d", "")
    s = s.replace("||", "॥")
    s = DUP_DANDA_RE.sub("॥", s)
    s = s.replace("|", "।")
    s = re.sub(r"॥{2,}", "॥", s)
    s = DUP_MATRA_RE.sub(r"\1", s)
    s = re.sub(r"\u094d\s+(?=[\u0900-\u097f])", "\u094d", s)
    if convert_verse_danda:
        s = normalize_digits_ascii_to_deva(s)
        s = VERSE_NUM_SINGLE_RE.sub(r"॥\1॥", s)
        s = VERSE_NUM_LEFT_RE.sub(r"॥\1॥", s)
        s = VERSE_NUM_RIGHT_RE.sub(r"॥\1॥", s)
    s = re.sub(r"^\s*[\u093E-\u094D\u0901-\u0903\u093C]+", "", s)
    s = re.sub(r"\s*(॥|।)\s*", r" \1 ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def build_lexicon(corpus_texts):
    counts = Counter()
    for text in corpus_texts:
        s = unicodedata.normalize("NFC", text or "")
        for tok in DEVANAGARI_RE.findall(s):
            if len(tok) >= 1:
                counts[tok] += 1
    total = sum(counts.values()) or 1
    max_len = min(max((len(w) for w in counts), default=12), 18)
    log_probs = {w: math.log(c / total) for w, c in counts.items()}
    return log_probs, max_len


def build_scribe_va_ba_rules(ref_texts):
    freq = Counter()
    for text in ref_texts:
        for tok in DEVANAGARI_RE.findall(unicodedata.normalize("NFC", text or "")):
            if len(tok) >= 2:
                freq[tok] += 1
    sub_map = {}
    for tok, c in freq.items():
        if "व" in tok and c >= 2:
            modern = tok.replace("व", "ब")
            if modern != tok and freq.get(modern, 0) == 0:
                sub_map[modern] = tok
        if "ष" in tok and c >= 2:
            modern = tok.replace("ष", "ख")
            if modern != tok and freq.get(modern, 0) == 0:
                sub_map[modern] = tok
    return sub_map


def segment_viterbi(run, log_probs, max_len):
    if not log_probs or len(run) <= 3:
        return run
    n = len(run)
    dp = [-1e18] * (n + 1)
    back = [0] * (n + 1)
    dp[0] = 0.0
    for i in range(1, n + 1):
        for j in range(max(0, i - max_len), i):
            piece = run[j:i]
            cp = ord(piece[0])
            if 0x093E <= cp <= 0x094D or cp in (0x0901, 0x0902, 0x0903, 0x093C):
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
    tokens = []
    idx = n
    while idx > 0:
        prev = back[idx]
        tokens.append(run[prev:idx])
        idx = prev
    tokens.reverse()
    return " ".join(tokens)


def apply_safe_danda_repair(line):
    s = line
    s = re.sub(r"([०-९]{1,4})\s*।(?!\s*।)", r"\1॥", s)
    s = re.sub(r"(?<!।)(?<!॥)([०-९]{1,4})\s*॥", r"॥\1॥", s)
    return s


def postprocess_line(line, log_probs=None, max_len=16, scribe_rules=None, scribe_orth=False):
    s = clean_line_diplomatic(line, convert_verse_danda=True)
    s = apply_safe_danda_repair(s)
    if scribe_orth:
        s = s.replace("ब", "व").replace("ख", "ष")
    if scribe_rules:
        for src, dst in scribe_rules.items():
            if src in s:
                s = s.replace(src, dst)
    if log_probs:
        out_parts = []
        for tok in s.split(" "):
            if DEVANAGARI_RE.fullmatch(tok) and len(tok) > 4:
                out_parts.append(segment_viterbi(tok, log_probs, max_len))
            else:
                out_parts.append(tok)
        s = re.sub(r"\s+", " ", " ".join(out_parts)).strip()
    return s


def process_folder(input_dir, output_dir, lexicon_files, scribe_orth=False):
    output_dir.mkdir(parents=True, exist_ok=True)
    lex_texts = [p.read_text(encoding="utf-8", errors="replace") for p in lexicon_files if p.exists()]
    log_probs, max_len = build_lexicon(lex_texts) if lex_texts else ({}, 16)
    audit = []
    for tp in sorted(input_dir.glob("*.txt")):
        raw_lines = [ln for ln in tp.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        out_lines = [postprocess_line(ln, log_probs=log_probs, max_len=max_len, scribe_orth=scribe_orth) for ln in raw_lines]
        (output_dir / tp.name).write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        short_lines = sum(1 for ln in out_lines if len(re.sub(r"\s+", "", ln)) < 12)
        flags = [f"fragmented_lines={short_lines}"] if short_lines >= 3 else []
        audit.append({"page": tp.stem, "line_count": len(out_lines), "short_lines": short_lines, "flags": flags})
    (output_dir / "postprocess_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Post-processed {len(audit)} pages (adaptive line count, scribe_orth={scribe_orth}, 0 fixed 21-line penalties).")


def main():
    ap = argparse.ArgumentParser(description="Diplomatic post-processor for historical Devanagari OCR.")
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--lexicon-files", type=Path, nargs="*", default=[])
    ap.add_argument("--scribe-orth", action="store_true")
    args = ap.parse_args()
    process_folder(args.input_dir, args.output_dir, args.lexicon_files, scribe_orth=args.scribe_orth)


if __name__ == "__main__":
    main()
