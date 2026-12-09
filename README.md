# Kanchana Chitra Ramayana — Historical Devanagari OCR & Readability Pipeline

**IIT (BHU) Varanasi Internship** · Mentored by **Dr. Indra Deep Mastan**  
Author: **Dakshan Karthic**

This repository contains the complete OCR audit, preprocessing, synthetic degradation benchmarking, readability post-processing pipeline, presentation deliverables, and 437 processed manuscript pages for the **Kanchana Chitra Ramayana** (`DIGITAL FLIPBOOK`, 1,048 scanned folios).

## Repository Structure

- [`pipeline/`](pipeline/README.md) — Core Python pipeline scripts:
  - `preprocess_21lines.py` — Row Sobel-X FFT page classifier, inner-frame border/stamp cropper, color-safe CLAHE, and padded 21-line slicer.
  - `synthetic_degradation.py` — Zero-human-expert synthetic manuscript aging (Levels 0–3: ink fade, dropouts, bleed-through, Gaussian defocus, foxing stains, colored ruling bands).
  - `run_indicocr_sota_benchmark.py` — Benchmark runner comparing `bodhan-ai/indic-ocr` (with ungated VLM fallback), Surya OCR, and Kraken.
  - `make_readable_output.py` — Unicode NFC normalization, artifact cleanup, danda spacing, and halant-safe DP lexicon word segmentation.
- [`Kanchana_Chitra_Ramayana_Colab.ipynb`](Kanchana_Chitra_Ramayana_Colab.ipynb) — End-to-end Google Colab Tesla T4 notebook with saved cell outputs and plotted degradation curve.
- [`readable_output/`](readable_output/viewer.html) — Readability deliverables across all **437** Kraken-processed folios (`pages/`, `Kanchana_Chitra_Ramayana_OCR_Compiled.md`, `readability_audit.json`, and interactive `viewer.html`).
- [`overleaf_beamer/`](overleaf_beamer/README.md) & [`Kanchana_Chitra_Ramayana_Overleaf_Beamer.zip`](Kanchana_Chitra_Ramayana_Overleaf_Beamer.zip) — 39-slide 16:9 `pdfLaTeX`-native Overleaf Beamer deck (`Madrid` High-Contrast Blue) and bundled images.
- [`Kanchana_Chitra_Ramayana_OCR_Presentation.pptx`](Kanchana_Chitra_Ramayana_OCR_Presentation.pptx) — 10-slide PowerPoint summary deck.
- [`assets/`](assets/) — Generated Colab degradation plots, synthetic degradation panels (L0–L3), inner crops, and padded line strips.
- [`samples/`](samples/) — 15 representative manuscript folio scans (`page_001.jpg`–`page_040.jpg`).
- [`batch_output/`](batch_output/) & [`kraken_output/`](kraken_output/) — Audited baseline OCR outputs (Surya 4-page fine-tune & Kraken 7.2 `ppocrv6`).

## Key Verified Results

| Model / Setup | Char Acc | No-Space CER | Notes |
| --- | ---: | ---: | --- |
| **Kraken 7.2 `ppocrv6`** (395 train pgs) | **83.21%** | **16.79%** | Mean across 4 GT pages (`16.82%` pooled); `270/437` pages deviate from 21 lines |
| **Surya OCR** (4-pg / 84-crop fine-tune) | 62.80% | 37.20% | Unseen 3-page avg (`0.00%` memorized on training crops) |
| **Qwen2.5-VL-3B** (Inner-Cropped, T4) | 27.68% | 72.32% | Stripping borders cut CER by **20.4 pts** vs. raw scans (`92.72%` CER) |
| **Synthetic Stress Test (L0 → L3, T4)** | — | `3.91%` → `91.02%` | Measured on `NotoSansDevanagari` + `RAQM` with `Qwen2.5-VL-3B` |
