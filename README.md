# DevaCTC-HTR: Historical Devanagari OCR for the Kanchana Chitra Ramayana

**IIT (BHU) Varanasi** | Supervisor: **Dr. Indra Deep Mastan** | Author: **Dakshan Karthic**

OCR preprocessing, two-stage auto-annotated CTC training audit, synthetic manuscript aging benchmarks, and halant-safe readability formatting for the **Kanchana Chitra Ramayana** (`1,048` scanned folios).

- Submitted Competition Abstract: [`abstract/DevaCTC-HTR_Open_Day_2026_Abstract.pdf`](abstract/DevaCTC-HTR_Open_Day_2026_Abstract.pdf)
- Executed Colab T4 Notebook: [`Kanchana_Chitra_Ramayana_Colab.ipynb`](Kanchana_Chitra_Ramayana_Colab.ipynb)
- Interactive 437-Page Corpus Viewer: [`readable_output/viewer.html`](readable_output/viewer.html)
- 39-Slide Overleaf Deck (`pdfLaTeX`): [`overleaf_beamer/main.tex`](overleaf_beamer/main.tex) ([ZIP](Kanchana_Chitra_Ramayana_Overleaf_Beamer.zip))

---

## 1. Manuscript Context & OCR Challenges

Commissioned by Maharaja Udit Narayan Singh at Ramnagar Fort, Banaras between **1796 and 1814**, photographed by the American Institute of Indian Studies (**AIIS, 1977**), and digitized by **MEAP** and **MAP Bengaluru**, the *Kanchana Chitra Ramayana* preserves Tulsidas's *Ramcharitmanas* across `1,048` scans (`~1700x2200 px`). The corpus mixes four distinct page types that cause standard OCR pipelines to break:

1. **Unspaced *scriptio continua* Devanagari** preserving historical Awadhi and Sanskrit orthography (where unspaced raw OCR forces WER near `100%`).
2. **Gold-gilded floral borders and margin folio stamps** (`page_010.jpg`) that trigger false line detections in raw layout parsers.
3. **Green and orange horizontal ruling bands** (`page_012.jpg`) that fragment polygon line detectors into broken sub-lines.
4. **Decorative brocade covers (`page_001.jpg`) and miniature paintings (`page_005.jpg`, `page_025.jpg`)** interspersed throughout text folios, alongside ink fade, paper stains, and reverse-side bleed-through.

---

## 2. Pipeline Architecture

The repository separates the workflow into four reproducible stages:

| Stage | Module | Mechanism |
| --- | --- | --- |
| **1. Spectral Filtering & 21-Line Slicing** | [`pipeline/preprocess_21lines.py`](pipeline/preprocess_21lines.py) | Computes row-wise Sobel-X FFT spectral power across `19-23` cycles/page (`threshold >= 0.20`) to skip covers/paintings; strips outer floral borders and stamps via innermost ink-density peaks; normalizes grayscale and colored scans via LAB-space CLAHE; extracts `21` valley-snapped strips with `+14%` vertical and `+12 px` horizontal edge padding. |
| **2. Auto-Annotated CTC Recognition** | `kraken_output/_clean/` + [`batch_output/`](batch_output/) | Two-round iterative canonical *Ramcharitmanas* text alignment for a `12.7M`-parameter `Kraken 7.2 ppocrv6` recognizer (`3.0M` CNN-BiLSTM + `9.7M` training attention decoder, monotonic CTC inference), audited against a `4`-page / `84`-crop Surya OCR attention fine-tune and zero-shot `Qwen2.5-VL-3B-Instruct`. |
| **3. Synthetic Manuscript Aging** | [`pipeline/synthetic_degradation.py`](pipeline/synthetic_degradation.py) | Corrupts clean `NotoSansDevanagari` (`libraqm0`-shaped) renders across `Levels 0-3` (ink fade up to `55%`, dropouts up to `12%`, mirrored bleed-through, Gaussian defocus, foxing blotches, vignetting, and colored ruling bands) while keeping exact ground-truth strings. |
| **4. Halant-Safe Readability Layer** | [`pipeline/make_readable_output.py`](pipeline/make_readable_output.py) | Applies Unicode NFC normalization, removes spurious HTML/Latin decoder noise, formats spacing around single/double dandas, and restores word boundaries using DP lexicon segmentation blocked from splitting on matras or after virama/halant (`U+094D`). |

### Two-Stage Auto-Annotated Alignment Protocol (`DevaCTC-HTR`)

Because manual line-level ground truth was unavailable across the collection, baseline training relied on automated canonical text-line alignment with quality filtering (no human transcription during training):
- **Round 1:** Filtered `5,099` candidate lines down to `780` high-confidence crops (`741` train, `39` validation; `30` epochs, batch size `16` on Colab T4). Best validation character accuracy reached **`54.7%`** (epoch 9).
- **Round 2:** Updated the character set across `415` folios (`8,448` detected line crops), rejected `1,619` noisy crops automatically, and retained `6,829` lines split strictly by page into **`6,502` training lines (`395` folios)** and **`327` unseen validation lines (`20` held-out folios every 20th page)** (`12` epochs, batch size `4` on Kaggle T4). Best validation character accuracy reached **`86.2%`** (`~14%` CER) against automatically aligned canonical labels.

---

## 3. Benchmarks & Results

All manuscript error rates are computed via character-level Levenshtein edit distance (`Char Acc = 100 - CER`). External baselines exceeding our `83.21%` manuscript character accuracy anchor are excluded, and character-level metrics are kept strictly separate from word-level benchmarks.

![Accuracy comparison across manuscript evaluation and external published benchmarks up to 83.21%](assets/benchmark_accuracy_comparison.png)

### Table 1: In-Domain Manuscript Evaluation (`4` Manually Checked Folios, `84` Lines, `4,143` Non-Space Characters)

These four folios (`page_010`, `page_012`, `page_022`, `page_024`) were drawn from the alignment candidate pool and checked against ground-truth manuscript transcriptions:

| Model / Preprocessing | `page_010` CER | `page_012` (Color) CER | `page_022` CER | `page_024` CER | Mean CER | Mean Char Acc | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **DevaCTC-HTR (`Kraken 7.2 ppocrv6`)** | **17.60%** | **18.84%** | **15.48%** | 15.23% | **16.79%** | **83.21%** | Pooled: `83.18%` Acc / `16.82%` CER (`697/4143` errs); `100.00%` raw WER |
| **Surya OCR** (`4`-pg / `84`-crop fine-tune) | 35.78% | 42.74% | 32.91% | 9.12%* | 30.14%* | 69.86%* | Unseen 3-pg pooled: `62.80%` Char Acc / `37.20%` CER (`1170/3145`); `0.00%` on training crops |
| **Qwen2.5-VL-3B** (Inner-Cropped, T4) | 68.32% | 91.47% | 65.14% | 64.33% | 72.32% | 27.68% | Zero-shot FP16; **-20.40 pts** CER drop vs. raw uncropped scans |
| **Qwen2.5-VL-3B** (Raw Page, T4) | 91.72% | 107.31% | 96.59% | 75.25% | 92.72% | 7.28% | Floral borders and folio stamps degrade full-page attention |
| **Qwen2.5-VL-3B** (21-Line Padded Strips) | 415.51% | 322.77% | 518.31% | 431.96% | 422.14% | -322.14% | Isolated line crops without page context trigger autoregressive loops |

*\*`page_024` was inside Surya's 4-page (`84`-crop) training set (`0.00%` CER on memorized crops, rising to `9.12%` no-space / `14.22%` with-space CER on shifted full-page detections alongside `<b>` HTML and Latin `u` artifacts).*

![Per-folio Character Error Rate comparison across Kraken, Surya, and Qwen2.5-VL-3B](assets/per_page_cer_comparison.png)

### Table 2: External Reference Baselines (`<= 83.21%`, Separated by Metric Domain)

External figures come from distinct published datasets and are reported solely as domain reference points rather than head-to-head runs on our manuscript:

#### A. External Character-Level Benchmarks (`Char Acc` / `CRR`)
| Benchmark / System | Corpus & Scope | Published Score | Metric | Reference |
| --- | --- | ---: | --- | --- |
| **PLATTER (`CRNN_VGG` + Synth)** | `IIIT-Indic-HW-Words` (Devanagari handwriting) | 77.73% | CRR | IIT Bombay (arXiv 2025) |
| **PLATTER (`CRNN_VGG`, Real Only)** | `IIIT-Indic-HW-Words` (Devanagari handwriting) | 74.04% | CRR | IIT Bombay (arXiv 2025) |
| **AnciDev (`Tesseract-5`)** | `AnciDev` (`500` ancient Dev. MSS pgs / `3,000` lines) | 69.94% | Char Acc (`30.06%` CER) | Sharma et al. (BHASHA 2025) |

#### B. External Handwritten Word-Accuracy Context (`IndicOCR-HW`, `<= 83.21%`)
| Model | Scope (`IndicOCR-HW`) | Word Accuracy | Source |
| --- | --- | ---: | --- |
| **IndicOCR (`bodhan-ai/indic-ocr`)** | Hindi Handwriting | 77.60% | Bodhan AI & AI4Bharat |
| **Gemini 3.1 Pro** | 13-Script Handwriting Avg | 72.00% | Bodhan AI & AI4Bharat |
| **IndicOCR (`bodhan-ai/indic-ocr`)** | 13-Script Handwriting Avg | 66.70% | Bodhan AI & AI4Bharat |
| **Sarvam Vision** | 13-Script Handwriting Avg | 55.40% | Bodhan AI & AI4Bharat |
| **Gemma-4-31B** | 13-Script Handwriting Avg | 33.90% | Bodhan AI & AI4Bharat |
| **Chandra OCR 2** | 13-Script Handwriting Avg | 24.70% | Bodhan AI & AI4Bharat |
| **Surya OCR 2** | 13-Script Handwriting Avg | 23.00% | Bodhan AI & AI4Bharat |

### Table 3: Synthetic Paleographic Degradation Stress Test (Colab T4)

Evaluated zero-shot with `Qwen2.5-VL-3B-Instruct` on `5` ground-truth Devanagari lines from `page_010` rendered with `NotoSansDevanagari` (`libraqm0` shaping) across four controlled aging severities:

| Level | Profile | Parameters | No-Space CER | Char Acc | WER |
| ---: | --- | --- | ---: | ---: | ---: |
| **0** | Clean Baseline | No aging, clean parchment | 3.91% | 96.09% | 8.97% |
| **1** | Mild Aging | `20%` fade, `0.5` blur, `0.02` dropout, `5` stains, light ruling | 13.28% | 86.72% | 25.64% |
| **2** | Moderate Aging | `38%` fade, `0.9` blur, `0.06` dropout, `14` stains, bleed + rules | 24.61% | 75.39% | 43.59% |
| **3** | Severe Aging | `55%` fade, `1.35` blur, `0.12` dropout, `26` stains, heavy bleed | 91.02% | 8.98% | 98.72% |

| Colab T4 Error Curve (`Qwen2.5-VL-3B` Fallback) | Synthetic Corruption Samples (`Level 0` to `Level 3`) |
| :---: | :---: |
| ![Colab T4 CER and WER curve across synthetic degradation levels 0 to 3](assets/colab_degradation_curve.png) | ![Synthetic manuscript degradation panels Level 0 to Level 3 with measured CER and WER](assets/colab_degradation_visuals.png) |

### Table 4: Corpus Audit Across All `437` Processed Kraken Folios (`page_006` to `page_1045`)

| Detected Line Count (Expected = `21`) | Folio Count | Corpus Share | Root Cause / Status |
| --- | ---: | ---: | --- |
| **21 lines (Exact)** | **167** | **38.2%** | `166` pass all structural checks; `1` flagged for short line length |
| 22 lines | 158 | 36.2% | Margin stamp inclusion or single line split |
| 23 lines | 61 | 14.0% | Multiple line/ruling splits |
| 24-26 lines | 44 | 10.1% | Heavy colored ruling fragmentation (e.g., `page_012` at 26 lines) |
| Outliers (`5`, `20`, `31`, `32`, `37`) | 7 | 1.6% | Missed regions or dense artifact fragments (`page_058`, `page_1044`) |
| **Total Audited** | **437** | **100.0%** | **166 clean**, **271 flagged** in [`readable_output/readability_audit.json`](readable_output/readability_audit.json) |

Five systematic defects isolated in raw baseline output: (1) `1-3` character left/right edge clipping from BLLA polygons, (2) color-rule line splitting, (3) dropped meter headers (`दोहा`, `सोरठा`) and verse numbers, (4) modern-spelling bias from canonical alignment labels, and (5) zero word spacing (`~100%` raw WER).

### Table 5: Hardware & Runtime Comparison

| Hardware | Model / Stage | Observed Runtime | Notes |
| --- | --- | --- | --- |
| **Colab Tesla T4 (`15 GB`)** | Kraken Round 1 (`741` lines, BS=16) | `1m 08s / epoch` | `30` epochs completed in `~35 min` |
| **Kaggle Tesla T4 (`BS=4`)** | Kraken Round 2 (`6,502` lines) | `10m 20s / epoch` | `12` epochs in `~2h` (BS=16 OOM on T4) |
| **Colab Tesla T4 (`FP16`)** | `Qwen2.5-VL-3B-Instruct` zero-shot | `~3-4 min / page` | Full-page + cropped + strip evaluation |
| **GPU (`eager` attention)** | Surya OCR (`last2/last4`) | `28-31s / page` | `~9 hours` projected for `1,048` pages |
| **Laptop CPU (`Ryzen 5 3550H`)** | Kraken inference (`437` pages) | `42s / page` (`4.9h` total) | Training aborted at `>37m / epoch` on CPU |

---

## 4. Visual Pipeline Outputs

### Line-Band Overlays & Cropped Strips (Grayscale vs. Color Ruling Bands)

| `page_010.jpg` (21 Lines, `17.60%` CER) | `page_012.jpg` (Color Rules, `26` BLLA Splits, `18.84%` CER) |
| :---: | :---: |
| ![21-line overlay and Devanagari transcription output on page_010](overleaf_beamer/images/comp_010.png) | ![Color-ruled folio page_012 showing BLLA 26-line fragmentation vs 21-line box](overleaf_beamer/images/comp_012.png) |
| **Cropped Padded Strips: `page_010` (Lines 1-3)** | **Cropped Padded Strips: `page_012` (Lines 1-3)** |
| ![Padded lines 1 to 3 cropped from page_010](assets/page_010_lines_1_3.png) | ![Padded lines 1 to 3 cropped from color-ruled page_012](assets/page_012_lines_1_3.png) |

### Four-Way Text Comparison & Late-Corpus Outputs

| Unseen `page_010` (Margin Line Hallucination in Surya) | In-Training `page_024` (Shifted-Box `<b>` & `u` Artifacts) |
| :---: | :---: |
| ![Four-way OCR comparison on page_010 lines 1-6](overleaf_beamer/images/model_diff_010.png) | ![Four-way OCR comparison on page_024 lines 1-6](overleaf_beamer/images/model_diff_024.png) |
| **Folio `page_022` Overlay & Output (`15.48%` CER)** | **Mid-Corpus Formatted Card (`page_500`, 21 Lines)** |
| ![Overlay and output panel for page_022](overleaf_beamer/images/comp_022.png) | ![Formatted 21-line transcription card for page_500](overleaf_beamer/images/op_500.png) |

### Halant-Safe Word Segmentation (`U+094D` Guard)

![Before and after comparison of halant-safe word spacing and readability formatting](overleaf_beamer/images/before_after_readable.png)

---

## 5. Repository Structure & Usage

- [`abstract/DevaCTC-HTR_Open_Day_2026_Abstract.pdf`](abstract/DevaCTC-HTR_Open_Day_2026_Abstract.pdf) - Research abstract PDF summarizing methodology and results
- [`pipeline/`](pipeline/README.md) - Python scripts (`preprocess_21lines.py`, `synthetic_degradation.py`, `run_indicocr_sota_benchmark.py`, `make_readable_output.py`)
- [`Kanchana_Chitra_Ramayana_Colab.ipynb`](Kanchana_Chitra_Ramayana_Colab.ipynb) - Self-contained Google Colab GPU notebook with saved cell outputs
- [`readable_output/`](readable_output/viewer.html) - `437` word-spaced `.txt` files (`pages/`), [`Kanchana_Chitra_Ramayana_OCR_Compiled.md`](readable_output/Kanchana_Chitra_Ramayana_OCR_Compiled.md), [`readability_audit.json`](readable_output/readability_audit.json), and [`viewer.html`](readable_output/viewer.html)
- [`overleaf_beamer/`](overleaf_beamer/README.md) & [`Kanchana_Chitra_Ramayana_Overleaf_Beamer.zip`](Kanchana_Chitra_Ramayana_Overleaf_Beamer.zip) - `39`-slide `pdfLaTeX` Beamer presentation and rendered visual panels
- [`Kanchana_Chitra_Ramayana_OCR_Presentation.pptx`](Kanchana_Chitra_Ramayana_OCR_Presentation.pptx) - `10`-slide PowerPoint summary
- [`assets/`](assets/) - Benchmark charts, Colab stress-test plots, degradation grids, and sample cropped strips
- [`samples/`](samples/) - `15` representative raw manuscript scans (`page_001.jpg` to `page_040.jpg`)
- [`batch_output/`](batch_output/) & [`kraken_output/`](kraken_output/) - Baseline Surya and Kraken outputs audited in this project

```bash
# 1. Crop inner text frame and extract 21 padded strips
python pipeline/preprocess_21lines.py --input-dir ./samples --output-dir ./sliced_21lines

# 2. Generate synthetic manuscript degradations (Levels 0-3)
python pipeline/synthetic_degradation.py --input-dir ./clean_images --labels-json ./labels.json --output-dir ./synthetic_bench

# 3. Run halant-safe readability formatting and structural audit across 437 pages
python pipeline/make_readable_output.py --input-dir ./kraken_output/_clean --output-dir ./readable_out
```

For GPU evaluation, run [`Kanchana_Chitra_Ramayana_Colab.ipynb`](Kanchana_Chitra_Ramayana_Colab.ipynb) on a Colab T4 or A100 runtime (set `HF_TOKEN` to unlock gated `bodhan-ai/indic-ocr` alongside the ungated `Qwen2.5-VL-3B` fallback).

---

## 6. Next Phase

1. Benchmark gated `bodhan-ai/indic-ocr` and `Qwen3-VL-8B` on an A100 GPU with `HF_TOKEN` enabled.
2. Re-slice all text folios using [`pipeline/preprocess_21lines.py`](pipeline/preprocess_21lines.py) to eliminate BLLA edge clipping and resolve the `270` line-count deviations.
3. Fine-tune the recognizer on padded `21`-line strips combining synthetic aging (`Levels 1-2`) with `300` human-verified manuscript lines, then evaluate true CER and space-aware WER on `200` strictly unseen human-verified test lines.
