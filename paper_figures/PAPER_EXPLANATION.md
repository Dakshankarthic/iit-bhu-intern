# Research Paper Summary: Model, Accuracy, Novelty & Figure Explanations

## 1. What Is Our Final / Main Model?

Our main system is **`DevaCTC-HTR`**, an end-to-end historical Devanagari OCR/HTR pipeline designed for the *Kanchana Chitra Ramayana* (`1796–1814`, `1,046` restored scans, `1,048` archive total).

- **Main Recognizer (Round 2):** Fine-tuned **Kraken 7.2 `ppocrv6` small** architecture — specifically **`LCNetV4` + `LightSVTR` + `CTC`** (`~3.06M` inference parameters, **no BiLSTM** in recognition; lightweight BiLSTMs live inside the **`BLLA` `1.26M` line segmenter**).
- **Why CTC line recognition instead of VLMs alone?** On narrow historical line strips, autoregressive VLMs fall into severe repetition loops (`Qwen2.5-VL-3B`: `422.14%` CER, `IndicOCR`: `452.61%` CER on `page_024`), while monotonic CTC decoding prevents hallucinated loops and runs far faster on modest hardware.
- **Readability Post-Processor:** Unicode `NFC` normalization + halant/virama-safe (`U+094D`) Viterbi word segmentation to reconstruct readable words from unspaced *scriptio continua* Devanagari with **zero character loss**.

---

## 2. Current Verified Accuracy (Honest Separation)

| Benchmark | Lines / Chars | Model | Diplomatic Acc (CER) | Allograph Acc |
| --- | ---: | --- | ---: | ---: |
| **`KCR-Eval-20` (Tier-2, 7 full pgs)** | `147` L / `6,990` ch | **`DevaCTC-HTR R2` (matched lines)** | **80.13% (19.87%)** | **83.95%** |
| **`KCR-Eval-20` (Tier-2, 8 pgs incl. `p1045`)** | `8` pgs / `7,067` ch | **`DevaCTC-HTR R2` (full page)** | **79.30% (20.70%)** | **83.08%** |
| **`KCR-Eval-20` (Tier-2, 8 pgs readable)** | `8` pgs / `7,067` ch | **`DevaCTC-HTR R2` + Viterbi** | **79.30% (20.70%)** | **83.08%** |
| **`KCR-Eval-20` (All 20 pgs)** | `335` L / `15,990` ch | `PP-OCRv6 small` (zero-shot crop) | **66.37% (33.63%)** | **66.62%** |
| ↳ Tier-1 Strictly Unseen (`12` pgs) | `186` L / `8,923` ch | `PP-OCRv6 small` (zero-shot crop) | **63.82% (36.18%)** | **64.00%** |
| ↳ Tier-2 In-Corpus (`8` pgs) | `149` L / `7,067` ch | `PP-OCRv6 small` (zero-shot crop) | **69.58% (30.42%)** | **69.93%** |
| **`KCR-Eval-20` (2 Tier-1 overlap pgs)** | `2` pgs / `1,971` ch | `Surya Random-50` | **55.10% (44.90%)** | **55.30%** |
| **Legacy `4`-Page Anchor** *(training pool)* | `84` L / `4,143` ch | `DevaCTC-HTR R2` | **83.21% (16.79%)** | — |
| **Legacy `4`-Page Anchor** | `84` L / `4,143` ch | `IndicOCR` raw / cropped† | `80.46%` / `79.53%` | — |
| **Legacy `4`-Page Anchor** | `84` L / `4,143` ch | `Surya OCR 2.5` GGUF | `73.07% (26.93%)` | — |

*†`bodhan-ai/indic-ocr` emits SentencePiece `U+2581` spaces; exact stripped re-score is pending.*

- **Headline takeaway:** On our new, multi-Kanda, human-verified **`KCR-Eval-20`** benchmark (`335` lines, `15,990` chars, `99.7%` genuinely edited by 5 annotators), **`DevaCTC-HTR R2` outperforms zero-shot `PP-OCRv6 small` by `+10.55 pts` Diplomatic and `+14.02 pts` Allograph**, and **fixing BLLA edge-padding + diplomatic orthography/danda labels gives a disjoint fixable ceiling of `91.14%`**.
- **Important honesty caveat:** `DevaCTC-HTR R2` has **not yet been evaluated on the `12` Tier-1 strictly unseen pages** (`IndicOCR`, `Surya 2.5`, `Qwen2.5-VL`, `Tesseract 5`, and `Mitra-Sanskrit-OCR-HTR` are also pending on `KCR-Eval-20`).

---

## 3. What Is Our Novel Technology? (For the Paper)

Our novelty is **the end-to-end auto-annotated pipeline** — **not** Kraken or any single backbone alone:

1. **Layout-Aware Manuscript Router (`Canny` + `Sobel-X FFT` + `LAB-CLAHE`):** Automatically separates **`525` full-page artworks** (skipped), **`13` mixed image+text folios**, **`3` sparse closing pages**, and **`505` full-text folios** with **zero unfair `<21`-line penalty** on illustrated/closing pages, matching human categories **`20 / 20` (`100%`)** on `KCR-Eval-20`.
2. **Two-Round Auto-Annotated CTC Alignment (`DevaCTC-HTR`):** Trains a compact `3.06M`-parameter recognizer (`LCNetV4 + LightSVTR + CTC`) across `6,502` aligned manuscript lines without manual transcription of thousands of folios — eliminating both small-sample overfitting (`Surya FT`: `0.00%` train vs `37.20%` unseen pooled CER) and VLM line-strip repetition loops.
3. **Synthetic Paleographic Aging (`L0–L3`) & Degradation-Category Audit:** Generates exact-label aging stress tests (`Clean → Mild → Moderate → Severe`) and extracts multi-signal physical metrics (`39` columns per folio across `1,046` scans) to diagnose *why* OCR fails instead of relying on overconfident decoder probabilities (`surya-ocr-2.5` returned zero flags at `26.93%` CER).
4. **Zero-Loss Halant-Safe (`U+094D`) Viterbi Word Segmentation:** Reconstructs readable spaced Hindi/Awadhi words from *scriptio continua* Devanagari while preserving **100% of characters** (`79.30% → 79.30%`, `0.00%` drop).
5. **Stratified Diplomatic Benchmark (`KCR-Eval-20`) & Paleographic Discovery:** First multi-Kanda, 8-category, 5-annotator diplomatic benchmark (`335` verified lines, `15,990` chars) uncovering:
   - **`50.1%` (`343/684`)** of all `DevaCTC-R2` deletions occur strictly at line boundaries (BLLA edge clipping).
   - Historical scribe conventions (`व़` sub-dot for `/v/`, `व↔ब`, `ष↔ख`, `।।` vs `॥`) account for **`+6.10 pts`** of exact disjoint error.
   - Heuristic image-quality confidence is **negatively correlated** (`r = -0.444`) with real `DevaCTC-R2` accuracy, proving the necessity of empirically calibrated category-wise reliability scoring.

---

## 4. Figure-by-Figure Explanation (Generated in `paper_figures/`, 300 DPI PNG + Vector PDF)

Generated reproducibly by [generate_paper_figures.py](../pipeline/generate_paper_figures.py) (zero code comments).

- **`fig1_model_comparison.png / .pdf`** — *Panel (a)* shows our real, human-verified **`KCR-Eval-20`** scores (Diplomatic vs. Allograph-Tolerant accuracy), clearly proving `DevaCTC-HTR R2` leads zero-shot `PP-OCRv6 small` (`80.13% / 83.95%` vs `69.58% / 69.93%`) and `Surya Random-50` (`55.10%`). *Panel (b)* preserves the legacy `4`-page (`84`-line) alignment-pool anchor showing how VLMs (`Qwen2.5-VL-3B`) struggle with ornate floral borders (`7.28%` raw → `27.68%` inner-cropped).
- **`fig2_category_and_corpus.png / .pdf`** — *Panel (a)* breaks down character accuracy across all `8` degradation categories: `DevaCTC-HTR R2` achieves `83.63%` (`88.07%` Allo) on Standard/Clean and `82.58%` (`86.12%` Allo) on Golden/Color-Ruled, dropping to `2.60%` on the sparse torn colophon (`page_1045`). *Panel (b)* summarizes full `1,046`-folio corpus coverage: `525` artworks skipped, `437` folios OCR'd, and **`84` text folios still awaiting OCR** (`39` Golden, `17` Tightly Spaced, `13/13` Mixed, `12` Stained, `1` each Wide/Standard/Sparse).
- **`fig3_error_waterfall_and_calibration.png / .pdf`** — *Panel (a)* plots the **exact non-overlapping error waterfall** on `147` Tier-2 verified lines (`6,990` chars): starting at **`80.13%`**, fixing BLLA edge clipping adds **`+4.91 pts`**, non-edge danda normalization adds **`+2.53 pts`**, `va/ba` allograph alignment adds **`+2.85 pts`**, and `ssa/kha + sha/sa + candrabindu` adds **`+0.73 pts`**, reaching a **`91.14%` disjoint fixable ceiling** (`8.86%` residual true recognition errors). *Panel (b)* plots predicted heuristic confidence vs. measured accuracy, visually revealing the calibration gap (`PP-OCRv6`: `r = +0.245`; `DevaCTC-R2`: `r = -0.444`).
- **`fig4_edge_clipping_and_synthetic.png / .pdf`** — *Panel (a)* shows why padding matters: unpadded BLLA line crops cause **`35.4%–63.4%`** of all `DevaCTC-R2` deletions to occur at line edges (`50.1%` overall), compared with only **`13.6%`** on padded `PP-OCRv6` crops. *Panel (b)* displays the `L0–L3` synthetic paleographic degradation curve (`5` `page_010` lines), showing gradual degradation for `Qwen2.5-VL-3B` (`96.1% → 8.98%`) versus perfect `100%` retention on `L0–L2` followed by sudden repetition-loop collapse (`CER 2675.4%`) on `L3` for `IndicOCR`.
- **`fig5_architecture_flowchart.png / .pdf`** *(generated by [generate_architecture_flowchart.py](../pipeline/generate_architecture_flowchart.py))* — Clean IEEE/ICDAR-style **proposed-model-only** architecture diagram (no external baselines box, no fixed 21-line cap/penalty): Manuscript Folio → **1. Adaptive Layout Routing** (`Canny` crop + `Sobel-X FFT` decision diamond → Skip Artwork / Text Folio) → **2. Line Extraction** (`LAB-CLAHE` + adaptive padded Valley/`BLLA 1.26M` line slicer) → **3. `DevaCTC-HTR` Recognizer** (`LCNetV4` → `LightSVTR` → `CTC ~3.06M` recog., no BiLSTM) → **4. Post-Process & Output** (Unicode `NFC` + artifact/danda cleanup + optional scribe rules → halant-safe `U+094D` Viterbi spacer → `.txt` + JSON confidence), with a dashed **Offline Training & Calibration Loop** (`2`-round auto-alignment, `L0–L3` synthetic aging, category calibration).
