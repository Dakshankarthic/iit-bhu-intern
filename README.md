# Kanchana Chitra Ramayana: Historical Devanagari OCR & Readability Pipeline

**IIT (BHU) Varanasi Internship** | Supervisor: **Dr. Indra Deep Mastan** | Author: **Dakshan Karthic**

This project covers the OCR evaluation, preprocessing, synthetic degradation stress-testing, and text readability formatting pipeline for the **Kanchana Chitra Ramayana** manuscript corpus (`1,048` scanned folios at roughly `1700x2200 px`, Awadhi and Sanskrit verses written in *scriptio continua* Devanagari).

Across the manuscript collection, raw pages mix ornate brocade covers, painted miniature scenes with scattered short labels, standard 21-line grayscale text folios, left-margin folio stamps, and color-ruled pages with green and orange horizontal paint bands. Because no human-verified transcription set covers the full corpus yet, the work focuses on three concrete engineering problems: auditing existing model outputs (`Surya OCR` and `Kraken 7.2 ppocrv6`), fixing line-level geometry before recognition, and converting continuous unspaced OCR streams into readable, conjunct-safe Devanagari text while stress-testing VLM robustness under controlled synthetic aging.

---

## Architecture Overview

1. **Page Filtering & Inner-Frame Cropping ([`pipeline/preprocess_21lines.py`](pipeline/preprocess_21lines.py))**
   - Computes row-wise Sobel-X FFT spectral power across `19-23` cycles/page (`threshold >= 0.20`) to separate 21-line text folios from covers and miniature paintings (`page_001.jpg`, `page_005.jpg`, `page_025.jpg`).
   - Strips ornate floral borders and margin stamps (`gu.ba.` / `ra.ba.`) via innermost ink-density peak bounds, then normalizes grayscale and color-ruled scans (`page_012.jpg`) using LAB-space CLAHE.
   - Extracts `21` valley-snapped strips with `+14%` vertical padding (for top/bottom vowel matras) and `+12 px` replicated horizontal margins so edge glyphs are not clipped.

2. **Model Audit & SOTA Benchmarking ([`pipeline/run_indicocr_sota_benchmark.py`](pipeline/run_indicocr_sota_benchmark.py), [`Kanchana_Chitra_Ramayana_Colab.ipynb`](Kanchana_Chitra_Ramayana_Colab.ipynb))**
   - Evaluates **Kraken 7.2 `ppocrv6`** (3.0M CNN-BiLSTM + 9.7M attention training decoder, CTC inference) across **437** processed pages (`kraken_output/_clean/`), **Surya OCR** (`batch_output/`), and **Qwen2.5-VL-3B-Instruct** on a Google Colab Tesla T4 GPU (zero-shot fallback alongside the `bodhan-ai/indic-ocr` loader).
   - Quantifies three distinct failure modes: Surya crop memorization on a 4-page fine-tune, Kraken BLLA polygon edge clipping and color-band splits (`270/437` pages off from 21 lines), and VLM repetition loops on isolated narrow line crops.

3. **Zero-Human-Label Synthetic Degradation ([`pipeline/synthetic_degradation.py`](pipeline/synthetic_degradation.py))**
   - Applies progressive manuscript aging (`Level 0` clean through `Level 3` severe: ink fade up to `55%`, stroke dropouts, mirrored bleed-through, Gaussian defocus, foxing blotches, vignetting, and colored ruling bands) to clean rendered `NotoSansDevanagari` (`RAQM` shaped) text while preserving exact ground-truth strings.

4. **Halant-Safe Readability Post-Processing ([`pipeline/make_readable_output.py`](pipeline/make_readable_output.py), [`readable_output/viewer.html`](readable_output/viewer.html))**
   - Normalizes Unicode to NFC, cleans spurious HTML/Latin tags emitted by attention decoders, standardizes spacing around single/double dandas, and inserts word spaces via dynamic-programming lexicon matching with a hard guard against splitting on dependent matras or after halants (`U+094D`).
   - Formats all **437** Kraken pages without modifying recognized glyphs and exports an automated anomaly log (`166` clean 21-line folios, `271` flagged pages).

---

## Benchmark & SOTA Comparison (Filtered <= 83.21%)

All published external baselines and local models below are filtered strictly against our manuscript anchor (**`83.21%` mean Character Accuracy** on `Kraken 7.2 ppocrv6`). Any published baseline exceeding `83.21%` is excluded from this comparison.

![Accuracy comparison across manuscript models and published Indic/historical OCR baselines up to 83.21%](assets/benchmark_accuracy_comparison.png)

### Quantitative Comparison Table (<= 83.21% Ceiling)

| System / Model | Dataset / Evaluation Scope | Accuracy (<= 83.21%) | Metric Type | Error / Additional Notes |
| --- | --- | ---: | --- | --- |
| **Kraken 7.2 `ppocrv6`** (Team) | Kanchana Chitra Ramayana (4 GT folios, 4,143 chars) | **83.21%** | Char Acc (`1 - CER`) | `16.79%` mean CER (`16.82%` pooled); `100.0%` unspaced WER |
| **Gemini 3.1 Pro** (Pub.) | `IndicOCR-PR` (22 Indian langs, printed avg) | 80.40% | Word Acc (`1 - WER`) | Bodhan AI / AI4Bharat benchmark |
| **PLATTER `CRNN_VGG` + Synth** (Pub.) | `IIIT-Indic-HW-Words` (Devanagari, w/ synth aug) | 77.73% | CRR (Char Rec. Rate) | IIT Bombay (arXiv 2025) |
| **IndicOCR** (`bodhan-ai`, Pub.) | `IndicOCR-HW` (Hindi handwriting subset) | 77.60% | Word Acc (`1 - WER`) | `IndicDocLayout` + `IndicBlockOCR` |
| **PLATTER `CRNN_VGG`** (Pub.) | `IIIT-Indic-HW-Words` (Devanagari, real only) | 74.04% | CRR (Char Rec. Rate) | Baseline without synthetic augmentation |
| **Gemini 3.1 Pro** (Pub.) | `IndicOCR-HW` (13-script handwritten avg) | 72.00% | Word Acc (`1 - WER`) | Closed frontier VLM baseline |
| **AnciDev `Tesseract-5`** (Pub.) | `AnciDev` (500 ancient Dev. MSS pgs / 3,000 lines) | 69.94% | Char Acc (`1 - CER`) | `30.06%` CER, `87.42%` WER (Sharma et al., BHASHA 2025) |
| **Surya OCR 2** (Pub.) | `IndicOCR-PR` (22 Indian langs, printed avg) | 67.90% | Word Acc (`1 - WER`) | Bodhan AI / AI4Bharat benchmark |
| **IndicOCR** (`bodhan-ai`, Pub.) | `IndicOCR-HW` (13-script handwritten avg) | 66.70% | Word Acc (`1 - WER`) | Overall handwriting average |
| **Gemma-4-31B** (Pub.) | `IndicOCR-PR` (22 Indian langs, printed avg) | 66.30% | Word Acc (`1 - WER`) | Open-weights VLM baseline |
| **Chandra OCR 2** (Pub.) | `IndicOCR-PR` (22 Indian langs, printed avg) | 64.20% | Word Acc (`1 - WER`) | Open-source document parser |
| **Surya OCR** (4-pg fine-tune, Team) | Kanchana Chitra Ramayana (unseen `p010/p012/p022`) | 62.80% | Char Acc (`1 - CER`) | `37.20%` pooled CER (`69.86%` 4-pg mean incl. trained `p024`) |
| **Sarvam Vision** (Pub.) | `IndicOCR-HW` (13-script handwritten avg) | 55.40% | Word Acc (`1 - WER`) | Handwriting benchmark average |
| **Gemma-4-31B** (Pub.) | `IndicOCR-HW` (13-script handwritten avg) | 33.90% | Word Acc (`1 - WER`) | Sharp drop on handwritten scripts |
| **Qwen2.5-VL-3B** (Inner-Cropped, Colab T4) | Kanchana Chitra Ramayana (4 GT folios, zero-shot) | 27.68% | Char Acc (`1 - CER`) | `72.32%` CER; border crop cut CER by **20.40 pts** vs. raw |
| **Chandra OCR 2** (Pub.) | `IndicOCR-HW` (13-script handwritten avg) | 24.70% | Word Acc (`1 - WER`) | Handwriting benchmark average |
| **Surya OCR 2** (Pub.) | `IndicOCR-HW` (13-script handwritten avg) | 23.00% | Word Acc (`1 - WER`) | Open-source handwriting baseline |
| **Qwen2.5-VL-3B** (Raw Page, Colab T4) | Kanchana Chitra Ramayana (4 GT folios, zero-shot) | 7.28% | Char Acc (`1 - CER`) | `92.72%` CER; ornate borders & stamps degrade VLM attention |

---

## Per-Folio Error Breakdown & Synthetic Stress Test Graphs

### Per-Folio CER Across Ground-Truth Pages (`page_010`, `page_012`, `page_022`, `page_024`)

![Per-folio Character Error Rate comparison across Kraken, Surya, and Qwen2.5-VL-3B](assets/per_page_cer_comparison.png)

Exact measured no-space CER percentages from local audit and Colab Cell 5:

| Model / Preprocessing | `page_010` (Grayscale) | `page_012` (Color Rules) | `page_022` (Grayscale) | `page_024` (Surya Train Set) | 4-Page Mean CER |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Kraken 7.2 `ppocrv6`** | **17.60%** | **18.84%** | **15.48%** | 15.23% | **16.79%** |
| **Surya (4-pg / 84-crop fine-tune)** | 35.78% | 42.74% | 32.91% | 9.12%* | 30.14% |
| **Qwen2.5-VL-3B (Inner-Cropped, T4)** | 68.32% | 91.47% | 65.14% | 64.33% | 72.32% |
| **Qwen2.5-VL-3B (Raw Uncropped, T4)** | 91.72% | 107.31% | 96.59% | 75.25% | 92.72% |
| **Qwen2.5-VL-3B (21-Line Strip Mode)** | 415.51% | 322.77% | 518.31% | 431.96% | 422.14% |

*\*`page_024` appeared inside Surya's 4-page training set (`0.00%` CER on memorized crops, jumping to `9.12%` no-space / `14.22%` with-space CER under full-page box shifts).*

### Colab T4 Synthetic Degradation Curve (Levels 0 to 3)

| Colab T4 Error Curve (`Qwen2.5-VL-3B` Fallback) | Synthetic Corruption Samples (L0 -> L3) |
| :---: | :---: |
| ![Colab T4 CER and WER curve across synthetic degradation levels 0 to 3](assets/colab_degradation_curve.png) | ![Synthetic manuscript degradation panels Level 0 to Level 3 with measured CER and WER](assets/colab_degradation_visuals.png) |

Measured on Colab Tesla T4 (`NotoSansDevanagari` + `libraqm0` shaping):
- **Level 0 (Clean):** `3.91%` CER (`96.09%` Char Acc, `8.97%` WER)
- **Level 1 (Mild aging + ruling lines):** `13.28%` CER (`86.72%` Char Acc, `25.64%` WER)
- **Level 2 (Moderate fade, bleed, blur):** `24.61%` CER (`75.39%` Char Acc, `43.59%` WER)
- **Level 3 (Severe fade, dropouts, stain):** `91.02%` CER (`8.98%` Char Acc, `98.72%` WER)

---

## Visual Outputs & Qualitative Comparisons

### 1. Deterministic 21-Line Alignment: Grayscale vs. Color Ruling Folios

On grayscale `page_010.jpg`, inner-frame cropping removes the floral frame and left-margin stamp before reading 21 lines cleanly. On `page_012.jpg`, green and orange painted horizontal rules break Kraken's default BLLA detector into `26` fragmented segments (`270/437` audited pages deviate from `21` lines), whereas the deterministic 21-line valley-snapped slicer isolates all rows uniformly.

| `page_010.jpg` Overlay vs. Formatted Output (21 Lines) | `page_012.jpg` Color Bands vs. BLLA 26-Split Output |
| :---: | :---: |
| ![21-line overlay and Devanagari transcription output on page_010](overleaf_beamer/images/comp_010.png) | ![Color-ruled folio page_012 showing BLLA 26-line fragmentation vs 21-line box](overleaf_beamer/images/comp_012.png) |
| **Cropped Padded Strips: `page_010` (Lines 1-3)** | **Cropped Padded Strips: `page_012` (Lines 1-3)** |
| ![Padded lines 1 to 3 cropped from page_010](assets/page_010_lines_1_3.png) | ![Padded lines 1 to 3 cropped from color-ruled page_012](assets/page_012_lines_1_3.png) |

### 2. Four-Way Model Text Comparison (`page_010` and `page_024`)

Side-by-side line comparison exposes exact error mechanics: Surya reads the margin stamp as a synthetic line (`gu.ba.`) on unseen `page_010` and injects HTML `<b>` tags plus Latin `u` on trained `page_024`, while Kraken preserves Devanagari structure and post-processing adds readable spacing.

| Unseen Folio `page_010` (Margin Hallucination in Surya) | In-Training Folio `page_024` (Shifted-Box `<b>` & `u` Artifacts) |
| :---: | :---: |
| ![Four-way OCR comparison on page_010 lines 1-6](overleaf_beamer/images/model_diff_010.png) | ![Four-way OCR comparison on page_024 lines 1-6](overleaf_beamer/images/model_diff_024.png) |

### 3. Halant-Safe Readability Post-Processing (437 Pages)

The segmentation pass restores spaces around dandas and valid syllable boundaries while blocking splits after halants (`U+094D`) so conjuncts like `सहस्त्र` remain intact without altering underlying recognized characters.

![Before and after comparison of halant-safe word spacing and readability formatting](overleaf_beamer/images/before_after_readable.png)

---

## Corpus Audit Summary (437 Kraken Pages)

Across all **437** files in `kraken_output/_clean/` (`page_006.txt` through `page_1045.txt`):
- **Clean 21-line pages:** `166 / 437` (`readability_audit.json`, zero short/split flags)
- **Deviating line-count counts (`270` pages):** `158` pages with 22 lines, `61` with 23 lines, `44` with 24-26 lines, and `7` outliers (`5`, `20`, `31`, `32`, `37` lines)
- **Total flagged in [`readable_output/readability_audit.json`](readable_output/readability_audit.json):** `271` pages (including short/fragmented lines)
- **Kraken defect flags isolated:** (1) 1-3 char left/right edge clipping from BLLA, (2) color-band fragmentation, (3) dropped meter headers (`दोहा`, `सोरठा`) and verse numerals, (4) modern-spelling bias from automated alignment labels, (5) unspaced output (~100% raw WER)

---

## Repository Contents

- [`pipeline/`](pipeline/README.md) - Modular preprocessing, synthetic degradation, SOTA benchmark runner, and halant-safe formatter
- [`Kanchana_Chitra_Ramayana_Colab.ipynb`](Kanchana_Chitra_Ramayana_Colab.ipynb) - Executed Google Colab Tesla T4 notebook with saved outputs across all 8 cells
- [`readable_output/`](readable_output/viewer.html) - 437 formatted `.txt` files (`pages/`), [`Kanchana_Chitra_Ramayana_OCR_Compiled.md`](readable_output/Kanchana_Chitra_Ramayana_OCR_Compiled.md), [`readability_audit.json`](readable_output/readability_audit.json), and interactive [`viewer.html`](readable_output/viewer.html)
- [`overleaf_beamer/`](overleaf_beamer/README.md) & [`Kanchana_Chitra_Ramayana_Overleaf_Beamer.zip`](Kanchana_Chitra_Ramayana_Overleaf_Beamer.zip) - 39-slide 16:9 `pdfLaTeX`-native Beamer presentation
- [`Kanchana_Chitra_Ramayana_OCR_Presentation.pptx`](Kanchana_Chitra_Ramayana_OCR_Presentation.pptx) - 10-slide PowerPoint overview
- [`assets/`](assets/) - Generated benchmark graphs, Colab plots, degradation visuals, and cropped strip examples
- [`samples/`](samples/) - 15 sampled manuscript scans (`page_001.jpg` to `page_040.jpg`) covering covers, miniatures, grayscale folios, and color-ruled pages
- [`batch_output/`](batch_output/) & [`kraken_output/`](kraken_output/) - Baseline Surya and Kraken inference outputs audited in this study

---

## Quick Usage (Colab / Python 3.10+)

```bash
# 1. Crop inner text frame and slice into 21 padded strips
python pipeline/preprocess_21lines.py --input-dir ./samples --output-dir ./sliced_21lines

# 2. Generate progressive synthetic manuscript degradations (Levels 0-3)
python pipeline/synthetic_degradation.py --input-dir ./clean_images --labels-json ./labels.json --output-dir ./synthetic_bench

# 3. Format unspaced Kraken OCR text with halant-safe spacing and audit flags
python pipeline/make_readable_output.py --input-dir ./kraken_output/_clean --output-dir ./readable_out
```

For GPU runs, open [`Kanchana_Chitra_Ramayana_Colab.ipynb`](Kanchana_Chitra_Ramayana_Colab.ipynb) on a Google Colab T4 or A100 runtime. To evaluate the gated `bodhan-ai/indic-ocr` checkpoint directly instead of the `Qwen2.5-VL-3B` fallback, export an authorized Hugging Face token (`HF_TOKEN`) in the runtime environment.

---

## Next Steps

1. Run gated `bodhan-ai/indic-ocr` and `Qwen3-VL-8B` on an A100 GPU with `HF_TOKEN` enabled.
2. Re-slice all text folios using [`pipeline/preprocess_21lines.py`](pipeline/preprocess_21lines.py) to eliminate BLLA edge clipping and stabilize line counts to 21 across all pages.
3. Fine-tune Kraken `ppocrv6` on padded 21-line strips combining synthetic aging (Levels 1-2) with 300 human-verified manuscript lines, and report CER and space-aware WER on 200 unseen held-out lines.
