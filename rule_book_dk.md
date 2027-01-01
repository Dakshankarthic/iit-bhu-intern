# 📜 Kanchana Chitra Ramayana — Historical Devanagari OCR (DevaCTC-HTR)

> **Project Owner:** Dakshan  
> **Mentor & Institution:** Dr. Indra Deep Mastan, IIT (BHU) Varanasi  
> **Start Date:** September 2026  
> **Last Updated:** 2027-01-02 00:40 IST\
> **Previous Updates:** 2027-01-02 00:25 IST | 2027-01-02 00:00 IST | 2027-01-01 23:50 IST | 2027-01-01 23:39 IST | 2027-01-01 21:07 IST | 2027-01-01 21:00 IST | 2027-01-01 17:20 IST | 2027-01-01 14:53 IST | 2027-01-01 14:21 IST | 2027-01-01 11:46 IST | 2027-01-01 11:42 IST | 2027-01-01 00:43 IST | 2026-12-31 17:45 IST | 2026-12-31 15:49 IST | 2026-12-31 15:46 IST | 2026-12-31 15:44 IST | 2026-12-31 15:35 IST | 2026-12-31 15:21 IST | 2026-12-31 15:11 IST | 2026-12-31 14:23 IST | 2026-12-31 14:15 IST | 2026-12-31 12:45 IST | 2026-12-30 23:15 IST | 2026-12-30 23:00 IST | 2026-12-30 22:40 IST | 2026-12-30 22:15 IST | 2026-12-30 12:33 IST | 2026-12-30 12:25 IST | 2026-12-30 12:22 IST | 2026-12-30 00:13 IST | 2026-12-29 23:46 IST | 2026-12-29 23:38 IST | 2026-12-29 23:25 IST | 2026-12-29 23:00 IST | 2026-12-29 22:47 IST | 2026-12-29 22:32 IST | 2026-12-29 22:29 IST | 2026-12-29 15:46 IST | 2026-12-29 15:32 IST | 2026-12-28 18:06 IST | 2026-12-28 17:59 IST | 2026-12-27 15:46 IST | 2026-12-11 13:29 IST | 2026-12-11 12:23 IST | 2026-12-11 12:19 IST | 2026-12-11 10:30 IST | 2026-12-10 22:08 IST | 2026-12-09 17:23 IST | 2026-12-09 13:28 IST | 2026-12-07 12:27 IST | 2026-12-07 01:51 IST | 2026-12-06 23:29 IST
> **Phase 1 Status:** Finished on 2026-12-07 — Dataset Audit, 4-Stage Pipeline & 437-Folio Readable Output Verified
> **Phase 2 Status:** Finished on 2026-12-11 — GitHub Repository, Beamer/PPTX Decks & Coforge AI Lab Open-Day Abstract Finalized
> **Current Status:** Phase 3 — SOTA VLM Benchmarking (IndicOCR & CUDA Surya 2.5), Full 1,048-Folio Degradation-Category Confidence Audit & IGCNN/IJCNN 2027 Paper Draft (Jan 31, 2027 Deadline)

---

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Design Evolution & Decisions](#design-evolution--decisions)
- [Dataset, Compute & Software Stack](#dataset-compute--software-stack)
- [Pipeline Architecture & Formulation](#pipeline-architecture--formulation)
- [Benchmark Results & Calibration Telemetry](#benchmark-results--calibration-telemetry)
- [Software & Repository Structure](#software--repository-structure)
- [Current Progress](#current-progress)
- [Main To-Do List](#main-to-do-list)
- [Known Issues & Solutions](#known-issues--solutions)
- [Research & Build Phases](#research--build-phases)
- [Information Log (Chronological)](#information-log-chronological)
- [Rules for AI Assistant](#-rules-for-ai-assistant)
- [Reference Links](#reference-links)
- [How to Continue in a New Chat Session](#how-to-continue-in-a-new-chat-session)

---

## Project Overview

An end-to-end **auto-annotated historical Devanagari OCR/HTR, synthetic paleographic aging, degradation-category confidence scoring, and readability reconstruction pipeline** for the ***Kanchana Chitra Ramayana*** (Tulsidas's *Ramcharitmanas*).

Commissioned by **Maharaja Udit Narayan Singh** at **Ramnagar Fort, Banaras (1796–1814)**, photographed by the **American Institute of Indian Studies (AIIS, 1977)**, and preserved digitally by **MEAP** and **MAP Bengaluru**, the collection spans **1,048 scanned folios** (`~1700x2200 px`). Its weathered pages combine ornate gold floral borders, full-page miniature paintings, alternating green/orange/yellow ruling lines, margin folio stamps, faded ink, bleed-through, stains, archaic Awadhi-Sanskrit orthography, and unspaced *scriptio continua* Devanagari.

### Key Specs

| Parameter | Value |
| --- | --- |
| Manuscript | *Kanchana Chitra Ramayana* (*Ramcharitmanas*, Banaras, `1796–1814`) |
| Total digitized scans | `1,048` (`~1700x2200 px`, Drive folder `DIGITAL FLIPBOOK`, ID `1yDZHgDjJNwNhnTJo__yB_942ZnCiPwGC`) |
| Transcribed & readable text folios | `437` (`page_006` to `page_1045`; `166` clean 21-line, `271` flagged in `readability_audit.json`) |
| Primary recognizer (`DevaCTC-HTR`) | `12.7M`-parameter `Kraken 7.2 ppocrv6` (`3.0M` CNN-BiLSTM encoder + `9.7M` transformer attention decoder; monotonic CTC decoding) |
| Round 1 training | `5,099` candidate crops → `780` kept (`741` train / `39` val), `30` ep `BS=16` Colab T4 (`1m 08s/ep`), **54.7%** val char acc (ep 9) |
| Round 2 training | `8,448` candidates (`415` pgs) → `6,829` kept (`6,502` train / `395` pgs; `327` val / `20` held-out pgs), `12` ep `BS=4` Kaggle T4 (`10m 20s/ep`), **86.2%** val char acc (auto-labels, ep 9) |
| Checked GT evaluation (`84` lines / `4,143` non-space chars) | `DevaCTC-HTR`: **16.79% mean CER / 83.21% mean Char Acc** (pooled: `16.82%` CER / `83.18%` Acc, `697/4,143` errs) |
| GitHub repository | https://github.com/Dakshankarthic/iit-bhu-intern.git (branch `main`, synced at `840512d`) |
| Paper target deadline | **IGCNN / IJCNN 2027 — Jan 31, 2027** (Methodology + Experimental Results draft first) |

---

## Design Evolution & Decisions

### 1. Auto-Annotated CTC (`DevaCTC-HTR`) vs. Small-Sample Surya FT vs. VLMs
- **Surya (`4`-pg / `84`-crop fine-tune):** Memorized training crops (`0.00%` CER on crops; `9.12%` no-space / `14.22%` with-space on shifted full-page `page_024` with `<b>` HTML and Latin `u` hallucinations) and degraded to **`37.20%` pooled CER (`62.80%` Acc)** on the 3 unseen folios.
- **Zero-shot `Qwen2.5-VL-3B-Instruct`:** High border sensitivity (`92.72%` raw CER vs. `72.32%` inner-cropped CER) and severe repetition loops on narrow line strips (`422.14%` CER).
- **Final decision:** Position **end-to-end auto-annotated pipeline** (`DevaCTC-HTR` via two-stage canonical *Ramcharitmanas* alignment + layout normalization + degradation confidence + halant-safe spacing) as the core novelty — **never** sell Kraken/LSTM alone as the novelty (per Dr. Mastan).

### 2. Layout-First Spectral-Geometric Preprocessing *(decided 2026-12-07)*
- Ornate floral borders and margin folio stamps cause false detections; green/orange ruling lines break BLLA (`26` lines on `page_012`).
- **Solution (`pipeline/preprocess_21lines.py`):** Canny (`50/150`) innermost rectangular frame cropper + Sobel-X row DFT band-power classifier (`f ∈ [19, 23]`, threshold `>= 0.20`) + LAB-space CLAHE (`clipLimit=2.0`, `8x8` tiles) + valley-snapped 21-line slicer (`+14%` vertical padding, `+12 px` horizontal `BORDER_REPLICATE`).

### 3. Parametric Synthetic Paleographic Aging *(decided 2026-12-07)*
- Instead of paying for hundreds of manual transcriptions, corrupt clean `NotoSansDevanagari` + `libraqm0` renders across `Levels 0–3` (parchment tint, `31x31` ink fade, dropout, mirrored `5x5` bleed-through, alternating green/orange rules, `21x21` foxing stains, radial vignette, blur, Gaussian grain) while preserving exact labels.

### 4. Virama-Constrained (`U+094D`) Viterbi Word Segmentation *(decided 2026-12-07)*
- Raw manuscript Devanagari is *scriptio continua* (no word spaces).
- **Solution (`pipeline/make_readable_output.py`):** Unicode NFC normalization + HTML/ASCII cleanup + unigram log-likelihood Viterbi DP disallowing cuts after virama/halant (`U+094D`) or before dependent vowel signs (`U+093E..U+094D`, anusvara, chandrabindu, visarga, nukta) so conjuncts stay intact and recognized characters are never rewritten.

### 5. Layout-Aware Degradation-Category Confidence Scoring *(decided 2026-12-29)*
- Per Dr. Mastan's Dec 7 meeting summary: categorize challenging page types (wide margins, golden tones, closely spaced text, stains/fade/blur) and report category-wise reliability scores alongside OCR outputs.
- **Key fix (user catch, 2026-12-29):** Never penalize `line_count != 21` on **`Mixed (Image + Text)`** (`10–12` lines + miniature painting) or **`Sparse / Closing Text`** pages! Classify `layout_type` first, then score `Full-Text` against 21-line regularity and `Mixed`/`Sparse` purely on active text-band spacing regularity.
- Implemented in pure `numpy` + `PIL` (`pipeline/degradation_confidence.py`) with standalone Colab runner (`Run_1048_Degradation_Audit.ipynb`).

---

## Dataset, Compute & Software Stack

### Dataset & Evaluation Assets

| Asset | Count / Size | Location | Notes |
| --- | --- | --- | --- |
| Full raw manuscript scans (`DIGITAL FLIPBOOK`) | `1,048` JPGs (`~1700x2200 px`) | Google Drive (`1yDZHgDjJNwNhnTJo__yB_942ZnCiPwGC`, owner: Medwin Manuel) | In *Shared with me*; add shortcut to *My Drive* for Colab `drive.mount` |
| Local representative sample scans | `15` JPGs (`3` non-text, `8` grayscale text, `4` color text) | `samples/` | `page_001, 005, 006, 008, 010, 012, 016, 020, 022, 024, 025, 026, 030, 036, 040` |
| Checked ground-truth transcriptions | `4` pages / `84` lines / `4,143` non-space chars | `batch_output/batch_output/final_model_inference/page_*_training_fit_ocr.txt` | `page_010, 012, 022, 024` (from alignment candidate pool; strictly unseen test set still needed) |
| Kraken baseline outputs | `437` `.txt` pages | `kraken_output/_clean/` (`kraken_output.zip`, `445K`) | Raw Devanagari transcriptions (`page_006` to `page_1045`) |
| Readable formatted outputs & viewer | `437` `.txt` + MD + JSON + HTML | `readable_output/` | Includes `readability_audit.json` (`166` clean, `271` flagged) & `viewer.html` |
| Team screening test pack (images only) | `10` JPGs (`16M`) | `ocr_test_10pages/` & `ocr_test_10pages.zip` | Untracked locally; no `.txt` ground truth leaked |
| Candidate team member submission | `9` `.txt` + `NOTES.md` (`10.5K`) + `suryaOCR.ipynb` | `ocr_output.zip` | `datalab-to/surya-ocr-2.5` GGUF via CPU-only `llama.cpp`; manual `SKIP`/`CROPS`, auto 21-line |
| Local degradation audit test run | `15` scans + `425` text-only + `4` synthetic | `degradation_audit_local/` | CSV, JSON, MD summary, `confidence_dashboard.png` |

### Compute Environments

| Environment | Hardware | Measured Speed / Constraint |
| --- | --- | --- |
| Local Mac (current workspace) | Intel Core i9-9980HK (`64 GB` RAM), `Python 3.9.6` | `numpy 2.0.2` + `PIL 11.3.0` only (no `cv2`/`scipy`/`matplotlib`, no CUDA/MPS, `torch` NumPy 2.0 ABI mismatch) |
| Google Colab Tesla `T4` | `15 GB` VRAM (`CUDA sm_75`) | Kraken R1: `1m 08s/ep`; `Qwen2.5-VL-3B FP16`: `~3–4 min/page` (`bfloat16` unbounded hit `22.15 GiB` OOM); official `bodhan-ai/indic-ocr` ran cleanly (slower without `causal_conv1d` / `flash-linear-attention`) |
| Kaggle Tesla `T4` | `15 GB` VRAM (`BS=4`) | Kraken R2 (`6,502` lines): `10m 20s/ep` (`12` ep in `~2h`; `BS=16` OOM) |
| Laptop CPU (`Ryzen 5 3550H`) | CPU only | Kraken inference: `42s/page` (`4.9h` for `437` pgs); training `>37m/ep` |
| Candidate Colab CPU `llama.cpp` | Missing `-DGGML_CUDA=ON`, `PARALLEL=1` | `18–21s/line` (`6.2–7.2 min/page` → `~110+ h` projected for `1,048` pgs) |

---

## Pipeline Architecture & Formulation

```text
1,048 Raw Scans (~1700x2200 px)
   │
   ├──► [Stage 1] Canny (50/150) Inner-Frame Cropper + Sobel-X FFT Classifier (f in 19..23)
   │       ├── Non-Text / Artwork (covers, miniatures) ──► Skip OCR (N/A)
   │       ├── Mixed (Image + Text) / Sparse Closing  ──► No <21-line penalty; sub-window band check
   │       └── Full-Text Ruled Folio                  ──► LAB-CLAHE + Padded 21-Line Valley Slicer
   │
   ├──► [Stage 2] DevaCTC-HTR (Kraken 7.2 ppocrv6, 12.7M, 2-Round Auto-Aligned CTC)
   │       └── Benchmarked vs. IndicOCR, Surya 2.5, Surya 84-crop FT, Qwen2.5-VL-3B
   │
   ├──► [Stage 3] Synthetic Paleographic Aging (L0..L3, exact labels)
   │       └── Degradation-Category Classifier + Confidence Scorer (High / Med / Low / N/A)
   │
   └──► [Stage 4] Unicode NFC + Virama-Safe (U+094D) Viterbi Word Segmentation
           └── 437 Searchable Folios + readability_audit.json + viewer.html
```

---

## Benchmark Results & Calibration Telemetry

### Table 1: Manuscript Ground-Truth Evaluation (`84` Checked Lines, `4,143` Non-Space Characters)

| Model / Preprocessing | `page_010` CER | `page_012` (Color) CER | `page_022` CER | `page_024` CER | Mean CER | Mean Char Acc | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **DevaCTC-HTR (`Kraken 7.2 ppocrv6`)** | **17.60%** | **18.84%** | 15.48% | **15.23%** | **16.79%** | **83.21%** | Pooled `16.82%` CER (`697/4,143`); best overall |
| **IndicOCR (`bodhan-ai/indic-ocr`, Raw Page)** | 18.17% | 26.52% | **14.61%** | 18.84% | **19.54%**† | **80.46%**† | Official gated model ran 2026-12-29; †re-score with `\u2581`→space pending |
| **IndicOCR (`bodhan-ai/indic-ocr`, Inner-Cropped)** | 18.36% | 29.99% | **14.61%** | 18.94% | **20.48%**† | **79.53%**† | Beats Qwen2.5-VL by `~52` pts CER |
| **Surya OCR 2.5** (GGUF, candidate manual crop + auto 21-line) | 27.40% | 28.96% | 22.01% | 29.36% | **26.93%** | **73.07%** | Zero-shot; pooled `26.94%` (`1,116/4,143`); clean 21/21 lines |
| **Surya OCR** (`4`-pg / `84`-crop fine-tune) | 35.78% | 42.74% | 32.91% | 9.12%* | 30.14%* | 69.86%* | Unseen 3-pg pooled: `37.20%` CER / `62.80%` Acc; `<b>` & Latin `u` errors |
| **Qwen2.5-VL-3B** (Inner-Cropped, T4 FP16) | 68.32% | 91.47% | 65.14% | 64.33% | 72.32% | 27.68% | `-20.40 pts` CER vs. raw page |
| **Qwen2.5-VL-3B** (Raw Page, T4 FP16) | 91.72% | 107.31% | 96.59% | 75.25% | 92.72% | 7.28% | Floral borders & stamps break full-page attention |
| **IndicOCR** (21-Line Padded Strips) | 33.78% | 44.05% | 21.62% | 452.61% | 138.02%† | -38.02%† | Repetition loop on `page_024` line strip |
| **Qwen2.5-VL-3B** (21-Line Padded Strips) | 415.51% | 322.77% | 518.31% | 431.96% | 422.14% | -322.14% | Severe repetition loops without page context |

*\*`page_024` was inside Surya's `84`-crop training set (`0.00%` memorized on crops).*  
*†Note: `bodhan-ai/indic-ocr` emits SentencePiece `▁` (`U+2581`) instead of ASCII space `' '`. Run the `\u2581` cleanup snippet to obtain exact stripped manuscript CER (see Known Issue #10).*

### Table 2: Synthetic Paleographic Degradation Curve (`L0–L3`, `5` Shaped `page_010` Lines)

| Level | Profile | `Qwen2.5-VL-3B` CER (Acc) | `IndicOCR` Raw CER | `IndicOCR` True CER (`▁`→space) |
| ---: | --- | ---: | ---: | ---: |
| **0** | Clean | `3.91%` (`96.09%`) | `28.52%` | **`0.00%` (`100.00%`, WER `0.0%`)** |
| **1** | Mild | `13.28%` (`86.72%`) | `28.52%` | **`0.00%` (`100.00%`, WER `0.0%`)** |
| **2** | Moderate | `24.61%` (`75.39%`) | `28.52%` | **`0.00%` (`100.00%`, WER `0.0%`)** |
| **3** | Severe | `91.02%` (`8.98%`) | `3034.38%` | **`2675.39%` (loop collapse)** |

### Table 3: Local Degradation-Category Audit (`15` Scans + `425` Text-Only Corpus Pages)

| Primary Category | Pages | High / Med / Low / N/A | Mean Confidence | Mean Img Quality | Measured `DevaCTC` GT Acc |
| --- | ---: | --- | ---: | ---: | ---: |
| Standard / Clean | 5 | `5 / 0 / 0 / 0` | `90.73%` | `93.16` | `82.40%` (`page_010`) |
| Golden / Color-Ruled | 4 | `1 / 3 / 0 / 0` | `78.63%` | `67.22` | `81.16%` (`page_012`) |
| Non-Text / Artwork | 3 | `0 / 0 / 0 / 3` | `N/A` | `N/A` | `N/A` |
| Wide Margins / Stamps | 2 | `2 / 0 / 0 / 0` | `92.05%` | `91.19` | `84.52%` (`page_022`) |
| Tightly Spaced / Dense | 1 | `1 / 0 / 0 / 0` | `87.58%` | `88.47` | `84.77%` (`page_024`) |

*Text-only remaining `425` pages (`readability_audit.json` total `437`: `166` clean 21-line, `271` flagged): `147` clean 21-line (`87.50%`), `274` line-split/flagged (`80.18%`), `3` outlier line count (`44.72%`), `1` sparse closing (`51.92%`).*

---

## Software & Repository Structure

```text
/Volumes/W/intern/
├── abstract/
│   └── DevaCTC-HTR_Open_Day_2026_Abstract.pdf   # [Git] Final 1-page abstract PDF
├── assets/                                      # [Git] Comparison charts, L0-L3 renders, sample crops
├── batch_output/ & batch_output.zip             # [Git] Surya FT outputs + 4 checked GT files (84 lines)
├── kraken_output/_clean/ & kraken_output.zip    # [Git] 437 raw baseline Devanagari pages
├── overleaf_beamer/                             # [Git] 39-slide pdfLaTeX Beamer deck + 49 images
├── pipeline/
│   ├── preprocess_21lines.py                    # [Git] Comment-free FFT + inner crop + 21-line slicer
│   ├── synthetic_degradation.py                 # [Git] Comment-free L0-L3 degradation generator
│   ├── run_indicocr_sota_benchmark.py           # [Git/Mod] Fixed dict .markdown handling for indic-ocr
│   ├── make_readable_output.py                  # [Git] Comment-free U+094D halant-safe Viterbi spacer
│   └── degradation_confidence.py                # [Local] Pure numpy+PIL layout-aware category scorer
├── readable_output/                             # [Git] 437 formatted pages, compiled MD, audit JSON, viewer.html
├── samples/                                     # [Git] 15 representative manuscript scans
├── Kanchana_Chitra_Ramayana_Colab.ipynb         # [Git/Mod] Executed official bodhan-ai/indic-ocr run (2026-12-29)
├── Kanchana_Chitra_Ramayana_OCR_Presentation.pptx
├── Kanchana_Chitra_Ramayana_Overleaf_Beamer.zip
├── README.md                                    # [Git] Public high-level repo README (MathJax fixed in 840512d)
├── Run_1048_Degradation_Audit.ipynb             # [Local] Standalone CPU Colab notebook (being run by friend)
├── Run_Surya25_Benchmark_Colab.ipynb            # [Local] CUDA llama.cpp Surya 2.5 benchmark notebook
├── degradation_audit_local/                     # [Local] 15-scan + 425 text-only outputs & dashboard PNG
├── ocr_test_10pages/ & ocr_test_10pages.zip     # [Local] Images-only 10-page team screening test pack
├── ocr_output.zip                               # [Local] Team member's Surya 2.5 GGUF output
└── rule_book_dk.md                              # [Local] This file (master project log & AI rules)
```

### Key CLI Commands

```bash
python3 /Volumes/W/intern/pipeline/degradation_confidence.py \
  --images-dir "<PATH_TO_1048_IMAGES>" \
  --ocr-dir /Volumes/W/intern/kraken_output/_clean \
  --alt-ocr-zip /Volumes/W/intern/ocr_output.zip \
  --gt-dir /Volumes/W/intern/batch_output/batch_output/final_model_inference \
  --audit-json /Volumes/W/intern/readable_output/readability_audit.json \
  --synthetic-dir /Volumes/W/intern/assets \
  --output-dir /Volumes/W/intern/degradation_audit_1048
```

### IDE-Connected Colab Workflow Rules
- The agent's shell runs locally on the Mac, **not** inside the IDE's attached Colab kernel.
- After any Colab run finishes, press **`Cmd + S`** so cell outputs persist on disk in the `.ipynb` file.
- When shutting down a Colab VM: **`Cmd + Shift + P` → `Colab: Remove Server`** (or `from google.colab import runtime; runtime.unassign()`) and verify via **colab.research.google.com → Runtime → Manage sessions**.

---

## Current Progress

### What's Working ✅

- [x] Full `1,048`-folio dataset inspected and provenance verified (`1796–1814` Banaras, AIIS `1977`, MEAP/MAP)
- [x] 4-stage pipeline scripts built and stripped of `#` comments (`preprocess_21lines.py`, `synthetic_degradation.py`, `run_indicocr_sota_benchmark.py`, `make_readable_output.py`)
- [x] `DevaCTC-HTR` (`Kraken 7.2 ppocrv6`) Round 1 & Round 2 complete — **`83.21%` mean Char Acc / `16.79%` CER** on `84` checked GT lines
- [x] `437` readable, conjunct-preserving Devanagari folios + `readability_audit.json` + browser `viewer.html` generated
- [x] `39`-slide Overleaf Beamer deck (`pdfLaTeX`-compatible, blue theme) + PPTX deck + speaker script completed
- [x] GitHub repo (`main`) synced at `840512d` with fixed GitHub MathJax equations and `84`-line framing
- [x] Final 1-page Coforge AI Lab Open-Day abstract PDF committed (`abstract/DevaCTC-HTR_Open_Day_2026_Abstract.pdf`)
- [x] `10`-page images-only team screening pack created (`ocr_test_10pages.zip`), candidate `ocr_output.zip` (`26.93%` CER) & `suryaOCR.ipynb` reviewed
- [x] Layout-aware `pipeline/degradation_confidence.py` + local `15`-scan dashboard built & `Run_1048_Degradation_Audit.ipynb` handed to friend
- [x] Official gated **`bodhan-ai/indic-ocr`** loaded & executed on Colab GPU (`19.54%` raw / `20.48%` cropped CER before `\u2581` cleanup; `0.00%` L0–L2 synthetic CER after `\u2581` cleanup)
- [x] CUDA-accelerated **`Run_Surya25_Benchmark_Colab.ipynb`** created (`-DGGML_CUDA=ON`, `PARALLEL=4`, automated crop + 21-line slicer)

### Main To-Do List

**Dr. Mastan & IGCNN/IJCNN 2027 priorities (Jan 31, 2027 deadline):**

- [x] **Collect `degradation_audit_1048.zip`** (received `2026-12-30`; fixed Fourier Mixed-folio trap, painting FPs, modern front-matter, colophons & re-ran locally on all `1,046` restored scans with GT attached)
- [x] **Add horizontal character-spacing density metric** (`horiz_char_density` added in `pipeline/degradation_confidence.py`)
- [x] **Calibrate degradation-category confidence scores** against real measured CER per category on `KCR-Eval-20` (`Empirical Bayes` shrinkage `λ=2.0`, LOPO CV cuts MAE `38%–75%` across all 4 systems; see [paper_draft/DEGRADATION_CATEGORIZATION_AND_CONFIDENCE.md](paper_draft/DEGRADATION_CATEGORIZATION_AND_CONFIDENCE.md))
- [x] **Draft paper Section 3 (Methodology) & Section 4 (Experimental Results) in LaTeX** first ([paper_draft/methodology_and_results.tex](paper_draft/methodology_and_results.tex) + Markdown preview; Abstract/Intro/Related Work/Discussion/Conclusion deferred per Dr. Mastan); confirm `IJCNN 2027` (`IEEEtran`) vs. `IGCNN 2027` template
- [ ] **Paste exact Dec 7 Google Doc paragraph** on confidence scores (original doc returned `404` on connected Drive account) to verify every requirement word-for-word

**Pending experiments & engineering tasks:**

- [ ] Run **`Run_Surya25_Benchmark_Colab.ipynb`** on Colab GPU (`T4`/`L4`/`A100`), press `Cmd+S`, and collect CUDA speed + automated-crop accuracy
- [ ] Re-score saved **`bodhan-ai/indic-ocr`** manuscript outputs (`page_010..024`) with `\u2581` (`U+2581`) replaced by `' '`
- [ ] Confirm **Coforge AI Lab Open-Day abstract** is submitted on the portal
- [ ] Create a **strictly unseen held-out test set** (`8–10` folios stratified across categories, zero overlap with training/alignment pool) for peer review (good task to split with new team member)
- [ ] Benchmark fast open baselines on the same held-out pages: **`Tesseract 5 (hin+san)`** and **`buddhist-nlp/mitra-sanskrit-ocr-htr`** (Hugging Face open-weight historical Sanskrit/Devanagari LoRA Surya-2 model)
- [ ] Re-slice all text folios via `pipeline/preprocess_21lines.py` and run Round 3 fine-tuning (padded 21-line strips + `L1–L2` synthetic aging + `300` human-verified lines)
- [ ] Set `DIGITAL FLIPBOOK` Drive link sharing back to **`Viewer`** (not `Editor`) to protect original `1,048` scans
- [ ] Decide whether to commit updated `Kanchana_Chitra_Ramayana_Colab.ipynb`, `pipeline/run_indicocr_sota_benchmark.py`, `pipeline/degradation_confidence.py`, and new notebooks to GitHub (keep `ocr_test_10pages*` untracked if sharing repo with candidates)

---

## Known Issues & Solutions

| # | Problem | Solution | Status |
| --- | --- | --- | --- |
| 1 | Surya (`84`-crop fine-tune) overfit training crops (`0.00%` train vs. `37.20%` unseen pooled CER) | Use two-stage auto-annotated `DevaCTC-HTR` (`6,502` lines / `395` pgs); document memorization separately | ✅ Diagnosed & Documented |
| 2 | Kraken BLLA clips `1–3` chars at edges & flags `271/437` pages (`!=21` lines or short fragments) | Use `pipeline/preprocess_21lines.py` (`+14%` vertical, `+12 px` horizontal `BORDER_REPLICATE`) | ✅ Script Ready (Full re-slice pending) |
| 3 | Color ruling bands split `page_012` into `26` BLLA lines & hurt VLM CER (`91.47%` Qwen) | LAB-CLAHE equalization + valley-snapped 21-line slicer | ✅ Resolved in script |
| 4 | Floral borders & margin folio stamps ruin zero-shot VLM (`92.72%` raw Qwen CER) | Canny inner-frame cropper drops Qwen CER by `-20.40 pts` to `72.32%` | ✅ Resolved |
| 5 | Narrow 21-line strips trigger VLM repetition loops (`422.14%` Qwen, `452.61%` IndicOCR on `page_024`) | Use monotonic CTC (`DevaCTC-HTR`) on line strips; feed full/cropped pages to VLMs | ✅ Diagnosed & Verified |
| 6 | Overleaf `fontspec` fatal error under `pdflatex` | Rebuilt 39-slide deck cleanly for `pdfLaTeX` in blue readable theme (`overleaf_beamer/`) | ✅ Resolved |
| 7 | Git `.git/index.lock` sandbox block & HTTPS auth push failure | Activated PAT/`osxkeychain` credentials; pushed `840512d` to `origin/main` | ✅ Resolved |
| 8 | GitHub CommonMark stripped `_` and `\{` inside `$...$`/`$$...$$` (`Missing delimiter for \left`) | Converted inline math to `` $`...`$ `` and display math to fenced ```` ```math ```` blocks (`840512d`) | ✅ Resolved |
| 9 | `bodhan-ai/indic-ocr` HF gating fallback & `AttributeError: 'dict' object has no attribute 'markdown'` | Obtained HF Read token + fixed `page.get("markdown")` with `blocks` fallback in Cell 4 & `run_indicocr_sota_benchmark.py` | ✅ Resolved |
| 10 | `bodhan-ai/indic-ocr` emits SentencePiece `▁` (`U+2581`) instead of `' '`, inflating CER (`28.52% → 0.00%` on L0–L2) | Normalize `.replace("\u2581", " ")` before `score_ocr()`; already applied in `Run_Surya25_Benchmark_Colab.ipynb`; pending re-score on manuscript outputs | ⏳ Re-score Pending |
| 11 | Candidate `suryaOCR.ipynb` hardcoded `SKIP`/`CROPS` & compiled CPU-only `llama.cpp` (`~6.5 min/page`) | Built `Run_Surya25_Benchmark_Colab.ipynb` with `-DGGML_CUDA=ON`, `PARALLEL=4`, and automated crop/21-line slicer | ✅ Notebook Ready |
| 12 | `surya-ocr-2.5` returned `check: []` despite `26.93%` CER (overconfident probabilities) | Replace raw confidence thresholding with multi-signal degradation + layout + text-health + cross-model audit | ✅ Pipeline Built |
| 13 | Rigid 21-line penalty unfairly punishes `Mixed (Image + Text)` (`10–12` lines) & `Sparse` pages | Classify `layout_type` first; zero `<21`-line penalty on `Mixed`/`Sparse` pages | ✅ Resolved |
| 14 | `DIGITAL FLIPBOOK` invisible in Colab `drive.mount` (*Shared with me*) & `403 rateLimitExceeded` on Drive CLI | Add shortcut to *My Drive* (`Organize → Add shortcut → My Drive`); updated Cell 1 to search shortcut paths | ✅ Fix Documented |
| 15 | `degradation_confidence.py` uses hand-picked heuristic weights (`L2`: `40.37%` pred vs `75.39%` actual) & lacks horizontal char-spacing metric | Measure real CER per category on checked sample pages + fit calibrated curve + add horizontal density feature | Open — calibrate after 1,048-page audit |
| 16 | All `4` checked GT pages (`84` lines) sit inside the alignment candidate pool | Verify `8–10` strictly unseen human-verified test pages across categories before final paper submission | Open — required for peer review |

---

## Research & Build Phases

### Phase 1: Dataset Audit, Baseline Pipeline & 437-Folio Output ✅ *(Finished: 2026-12-07)*
- [x] Inspect Google Drive `DIGITAL FLIPBOOK` (`1,048` scans) and sample representative folios
- [x] Audit Surya FT (`batch_output.zip`) and Kraken Round 2 (`kraken.zip`, `437` pages)
- [x] Build `preprocess_21lines.py`, `synthetic_degradation.py`, `run_indicocr_sota_benchmark.py`, `make_readable_output.py`
- [x] Run initial Colab T4 notebook (`Qwen2.5-VL-3B` fallback + L0–L3 curve)
- [x] Generate `437` readable `.txt` pages, `readability_audit.json`, and `viewer.html`

### Phase 2: Documentation, Presentations & Competition Abstract ✅ *(Finished: 2026-12-11)*
- [x] Build PPTX and `39`-slide `pdfLaTeX` Overleaf Beamer deck (`Kanchana_Chitra_Ramayana_Overleaf_Beamer.zip`)
- [x] Push repository to GitHub (`https://github.com/Dakshankarthic/iit-bhu-intern.git`)
- [x] Strip `#` comments from `pipeline/*.py` and notebook code cells; separate char vs. word metric plots
- [x] Replace abstract markdown with final PDF (`abstract/DevaCTC-HTR_Open_Day_2026_Abstract.pdf`)
- [x] Fix GitHub MathJax rendering (`840512d`)

### Phase 3: SOTA Benchmarking, 1,048-Page Degradation Audit & First Paper Draft *(In Progress)*
- [x] Create `10`-page team screening pack (`ocr_test_10pages.zip`) & evaluate candidate (`ocr_output.zip`, `suryaOCR.ipynb`)
- [x] Build layout-aware `degradation_confidence.py` + `Run_1048_Degradation_Audit.ipynb` & collect/upgrade `degradation_audit_1048.zip` (`1,046` scans)
- [x] Run official gated `bodhan-ai/indic-ocr` on Colab GPU (`19.54%` raw CER)
- [x] Build CUDA `Run_Surya25_Benchmark_Colab.ipynb`
- [ ] Run `Run_Surya25_Benchmark_Colab.ipynb` and re-score `IndicOCR` `\u2581` outputs
- [ ] Draft **Methodology** + **Experimental Results** in LaTeX for IGCNN/IJCNN 2027

### Phase 4: Unseen Ground-Truth Calibration & Extra Baselines *(Upcoming)*
- [ ] Annotate/verify `8–10` strictly unseen test pages across degradation categories
- [ ] Benchmark `Tesseract 5 (hin+san)` and `buddhist-nlp/mitra-sanskrit-ocr-htr`
- [ ] Replace heuristic confidence weights with empirically calibrated category-wise reliability scores

### Phase 5: Final Corpus Re-Slicing, Round 3 Training & Submission *(Upcoming — Target Jan 31, 2027)*
- [ ] Re-slice all text folios via `preprocess_21lines.py` and train Round 3 (padded 21-line + L1–L2 synthetic + verified lines)
- [ ] Complete full paper (Abstract, Intro, Related Work, Conclusion) and submit

---

## Information Log (Chronological)

| Date & Time (IST) | Topic | Key Information |
| --- | --- | --- |
| 2026-09-19 11:02 IST | Internship project kick-off | Mentor Dr. Indra Deep Mastan (IIT BHU Varanasi) assigned *Kanchana Chitra Ramayana* OCR task and synthetic degradation research direction |
| 2026-12-03 15:25 IST | Team outputs received | Vishagan emailed `kraken.zip` (`437` raw Devanagari pages from Kraken Round 2) |
| 2026-12-06 23:29 IST | Local workspace setup | Connected Google Drive plugin, inspected `DIGITAL FLIPBOOK` (`1,048` scans), downloaded sample folios and `batch_output.zip` (`84` checked GT lines) |
| 2026-12-07 00:03 IST | Baseline accuracy audit | Audited `Kraken 7.2 ppocrv6` (`16.79%` mean CER / `83.21%` Acc on `84` GT lines) vs. `Surya` `84`-crop fine-tune (`0.00%` memorized; `37.20%` unseen 3-pg pooled CER) |
| 2026-12-07 00:30 IST | 4-stage pipeline & viewer built | Created `pipeline/*.py`, processed `437` pages into `readable_output/` (`166` clean 21-line, `271` flagged) with halant-safe (`U+094D`) spacing and `viewer.html` |
| 2026-12-07 01:51 IST | First Colab T4 benchmark | `bodhan-ai/indic-ocr` fell back to `Qwen2.5-VL-3B-Instruct` FP16 (`92.72%` raw → `72.32%` inner-cropped → `422.14%` 21-line strip CER; synthetic `L0–L3`: `3.91% → 13.28% → 24.61% → 91.02%`) |
| 2026-12-07 12:27 IST | Beamer & PPTX decks ready | Fixed Overleaf `fontspec`/`pdflatex` error, redesigned 39-slide blue `pdfLaTeX` Beamer zip (`41 MB`) + PPTX + Q&A prep |
| 2026-12-07 *(meeting)* | Dr. Mastan meeting feedback | Requested (1) degradation-category-wise confidence scores, (2) IGCNN/IJCNN 2027 paper draft (`Jan 31` deadline, Methodology + Results first), (3) pipeline novelty framing + extra baselines, (4) Open-Day abstract |
| 2026-12-09 13:28 IST | Initial GitHub push | Committed project to `https://github.com/Dakshankarthic/iit-bhu-intern.git` (`45e18ec`) |
| 2026-12-09 17:23 IST | README & SOTA filtering | Updated `README.md` with graphs, outputs, and filtered SOTA baselines (`<= 83.21%`) (`1ee8c21`) |
| 2026-12-10 22:08 IST | Open-Day abstract drafting | Drafted `DevaCTC-HTR` abstract for Coforge AI Lab Open Day 2026; addressed 15 reviewer critique points |
| 2026-12-11 10:30 IST | Abstract PDF committed | Removed abstract `.md`, copied final `DevaCTC-HTR_Open_Day_2026_Abstract.pdf` (`002af9a`) |
| 2026-12-11 12:19 IST | Comment-free code & high-tech README | Stripped all `#` comments from `pipeline/*.py` & Colab code cells; upgraded README equations (`97d916b`) |
| 2026-12-11 12:23 IST | Metrics cleanup | Removed `100.00% raw WER` notes and framed evaluation around `84` checked GT lines (`80ff9f0`) |
| 2026-12-11 13:29 IST | GitHub MathJax fix | Converted inline `$...$` to `` $`...`$ `` and display `$$...$$` to ```` ```math ```` blocks (`840512d`); working tree synced |
| 2026-12-27 15:46 IST | 10-page team test pack created | Packaged `ocr_test_10pages.zip` (`16M`, images only: `page_005` painting + `9` diverse text pages); suggested Tesseract / Surya / Qwen2.5-VL |
| 2026-12-28 17:59 IST | Candidate `ocr_output.zip` scored | `datalab-to/surya-ocr-2.5` GGUF achieved **`26.93%` mean CER (`73.07%` Acc)** on `84` GT lines, exact `21/21` lines on all `9` pages, skipped `page_005` |
| 2026-12-28 18:06 IST | Candidate `suryaOCR.ipynb` reviewed | Verified authentic OCR; caught manual `SKIP`/`CROPS`, CPU-only `llama.cpp` (`~6.5 min/page`), fixed `<80` threshold, and `check: []` overconfidence; prepared 4 interview questions |
| 2026-12-29 15:32 IST | Dec 7 meeting priorities reviewed | Confirmed original Drive doc returned `403`/`404` on connected account; planned degradation-category confidence & paper draft |
| 2026-12-29 15:46 IST | Degradation classifier designed | Explained multi-label categories, 3-signal confidence, and honest local vs. 1,048-page coverage |
| 2026-12-29 22:29 IST | Mixed image+text layout fix | User caught unfair penalty on `10–12` line illustrated pages; updated design to classify `layout_type` first with zero `<21`-line penalty on `Mixed`/`Sparse` pages |
| 2026-12-29 22:42 IST | Degradation script & Colab NB built | Built comment-free pure `numpy`+`PIL` `pipeline/degradation_confidence.py`, tuned borders (`15/15` local scans exact), generated `degradation_audit_local/` & `Run_1048_Degradation_Audit.ipynb` |
| 2026-12-29 22:47 IST | Honest calibration audit | Flagged heuristic weights (`L2`: `40.37%` pred vs. `75.39%` actual) and missing horizontal char-spacing metric |
| 2026-12-29 22:55 IST | Top-10 OCR benchmarks surveyed | Surveyed general, historical manuscript (`CHURRO-3B`, `UniLipi`, `Transkribus`), and Devanagari (`Mitra-Sanskrit-OCR-HTR`, `IndicOCR`, `Sarvam Vision`) benchmarks |
| 2026-12-29 23:00 IST | IDE Colab prep | Added `userdata` + `getpass` `HF_TOKEN` lookup & CSV stdout prints to `Kanchana_Chitra_Ramayana_Colab.ipynb` and `MyDrive` backup to `Run_1048_Degradation_Audit.ipynb` |
| 2026-12-29 23:25 IST | Official `bodhan-ai/indic-ocr` loaded | Fixed `AttributeError: 'dict' object has no attribute 'markdown'` in Cell 4 & `pipeline/run_indicocr_sota_benchmark.py` |
| 2026-12-29 23:38 IST | Shared Drive shortcut diagnosed | Identified `DIGITAL FLIPBOOK` (`1yDZHgDjJNwNhnTJo__yB_942ZnCiPwGC`, owner Medwin Manuel) is in *Shared with me*; updated Cell 1 to search `.shortcut-targets-by-id` |
| 2026-12-29 23:41 IST | Drive sharing safety warning | User set sharing to Editor; advised switching link sharing back to `Viewer` and adding a Drive shortcut instead |
| 2026-12-29 23:46 IST | Official `IndicOCR` run saved | `Kanchana_Chitra_Ramayana_Colab.ipynb` finished Cells 1–9: `IndicOCR` raw **`19.54%` CER (`80.46%` Acc)**, crop `20.48%`, 21-line `138.02%` (`452.61%` loop on `page_024`); spotted **`U+2581` (`▁`) space bug** (`L0–L2` true CER **`0.00%`**, `L3` `2675.39%` loop) |
| 2026-12-30 12:22 IST | Category run delegated & Surya 2.5 NB built | User reported friend is running the category-wise `1,048`-page code; built CUDA-accelerated `Run_Surya25_Benchmark_Colab.ipynb` (`-DGGML_CUDA=ON`, `PARALLEL=4`, automated crop + 21-line slicer, `0` `#` comments) |
| 2026-12-30 12:25 IST | Master `rule_book_dk.md` created | Created this full project log, architecture reference, benchmark ledger, and AI assistant rulebook modeled on Dakshan's hexapod template |
| 2026-12-30 12:33 IST | Pushed updates to GitHub | Committed and pushed `rule_book_dk.md`, `degradation_confidence.py`, local degradation audit dashboard, official `bodhan-ai/indic-ocr` Colab benchmark outputs, `Run_1048_Degradation_Audit.ipynb`, and CUDA `Run_Surya25_Benchmark_Colab.ipynb` to `origin/main` (kept candidate screening zips local) |
| 2026-12-30 22:15 IST | `1,046`-scan audit fixed, `PP-OCRv6` verified & `83.18%` ceiling diagnosed | Received `degradation_audit_1048.zip` (preserved in `local_data/degradation_audit_1048_friend_raw/`). Visually caught & fixed Fourier Mixed-folio trap (`page_004, 320, 597, 599, 602, 664, 695, 754, 890, 894, 1041` now `Mixed`), painting FPs (`page_247, 345, 621, 639` now `Non-Text`; 2 multi-story palace FPs `page_387, 469` remain `Low` `Mixed`), blank/English front-matter (`page_002, 003, 319, 892`), and colophons (`page_1044, 1045`). Added `horiz_char_density`, fixed Panel 1 dashboard overlap, and re-ran all `1,046` scans with `--gt-dir` (`525` Artwork, `505` Full-Text, `13` Mixed, `3` Sparse). Verified `PP-OCRv6 small` weights are **`LCNetV4` + `LightSVTR` + `CTC` (`3.06M` inference, NO BiLSTM; LSTMs are in `BLLA` `1.26M`)** with `81`-char Sanskrit codec missing `ँ`, `।`, `॥`, `़`. Diagnosed `83.18%` pooled accuracy ceiling: (1) `।।` vs `॥` danda mismatch (`106` fake errs = `+2.55%` Acc → `85.73%`), (2) BLLA border-clipping (`95/243 = 39.1%` of all deletions on `page_010/022/024` occur in outer 2 chars/side, only `8.2%` of positions!), (3) diplomatic Awadhi orthography vs modern auto-labels (`+1.07%` Acc → `86.80%` on `ब↔व, ष↔ख, श↔स, ँ↔ं`), (4) `preprocess_21lines.py` fixed top fraction (`0.12–0.19`) clips/skips `L1` on `page_010` and `L1–L2` on `page_012` while `max(R,G,B)` improved `page_012` over RGB (`44.70%` vs `46.20%`, `21/21` lines vs BLLA `33/27`). |
| 2026-12-30 22:40 IST | `KCR-Eval-11` solo diplomatic GT studio built | Audited `all_data_training_fit_batch.csv` and confirmed all 84 existing GT lines are training-set fit (`Balakanda` only) with modern Gita Press spelling. Built local zero-loss browser studio (`local_data/gt_studio/`, launcher `START_GT_ANNOTATOR.bat`, output `local_data/verified_gt_v1/`) covering **11 stratified pages / 188 exact lines** across all 7 Kandas & all 8 degradation/layout categories: Tier-1 strictly unseen (`page_896, 858, 904, 898, 862, 004, 695` = `119` lines) + Tier-2 multi-Kanda/DevaCTC (`page_502, 636, 680, 1045` = `69` lines, `dc_match=True` on `502, 636, 680`). All `11/11` pages verified at exact line counts (`21/21`, `7/7`, `7/7`, `6/6`) with border-flush padded boxes, `max(R,G,B)` color-rule erasure toggle, 1-click Devanagari palette, and live diplomatic + allograph-tolerant scorer (`score_gt.py`). |
| 2026-12-30 23:00 IST | `KCR-Eval-20` 5-member studio deployed to Vercel + Blob | Expanded benchmark to **20 stratified pages / 340 lines** (`186` Tier-1 unseen, `154` Tier-2; all 7 Kandas & 8 categories) evenly split across 5 customizable team slots (`M1..M5`, 4 pages each). Deployed live to **https://kcr-gt-studio.vercel.app** (`dkj/kcr-gt-studio`, Vercel Blob `kcr-gt-blob`, open non-blocking editing with full per-line edit history, Team Leaderboard, 20-page attribution, global activity feed, CSV/JSON export, live CER, and local sync script `local_data/gt_studio/pull_vercel_gt.py`). |
| 2026-12-30 23:15 IST | Removed guest access; added 5 named password accounts | Removed `M6 Guest` across API and UI. Set 5 named accounts: `M1` **Dakshan**, `M2` **Vishagan** (`kraken.zip`), `M3` **Medwin** (`DIGITAL FLIPBOOK` owner / `glof`), `M4` **Pranav** (user-confirmed), and `M5` **Uma Mam** (`P Uma Maheswari Pandyan`, Overleaf owner / Professor — **0 assigned pages**, auto-opens Team Tracker dashboard). Pages redistributed evenly across `M1..M4` (**5 pages each**: `M1` `81` lines, `M2` `78` lines, `M3` `90` lines, `M4` `91` lines). Added server-side password checks via `/api/auth`, `/api/save`, and `/api/roster` (`1` for Dakshan, `2` for Uma Mam, first letter of name case-insensitive for Vishagan/Medwin/Pranav). Team Tracker restricted exclusively to `M1` (Dakshan) and `M5` (Uma Mam); hidden and blocked for `M2..M4`. |
| 2026-12-31 12:45 IST | Deployed 10s Verify confirmation modal & `Unchanged OCR` tracker | Syntax-checked (`node --check`), redeployed (`dpl_CKgmQvFAS1qhcif8kW26ufwBFDMy`), and verified live on **https://kcr-gt-studio.vercel.app**. Clicking Verify or pressing `Enter` in `#txInput` now opens `#verifyModal` showing the cloned line crop image (`#confirmCropCanvas`), exact text preview, letter/matra/danda (`ष`, `व`, `॥`) double-check instruction, an amber warning banner when the text matches the OCR prefill unchanged, and a **10-second disabled countdown** (`Confirm & Save (10s)` → `Confirm & Save ✓`; `Enter` blocked during countdown, `Esc` cancels and refocuses input). Added **`Unchanged OCR`** column to the Team Tracker leaderboard (visible only to `M1` Dakshan and `M5` Uma Mam). Existing Blob roster and `42` saved lines were preserved intact. |
| 2026-12-31 14:15 IST | Migrated `kcr-gt-studio` from paused Vercel Blob to free Neon Postgres | Vercel Blob (`kcr-gt-blob`, `143` files / `151.71 KB` preserved — NOT deleted) hit its Hobby `2,000` Advanced Operations/mo cap due to `12s` `list()` polling and paused for 30 days. Provisioned free **Neon Postgres** (`kcr-gt-db`, `free_v3`, `store_UBSpKn2zg3gfTEY7`) on Vercel Marketplace, added `api/_db.js`, migrated `api/state.js`, `api/auth.js`, `api/save.js`, and `api/roster.js` to atomic SQL (`kcr_roster`, `kcr_lines`, `kcr_box_ops`), uninstalled `@vercel/blob`, lowered polling from `12s` → **`60s` visible-only** (`visibilitychange`), and added `localStorage` offline backup (`kcr20_backup_v2`). Deployed live (`dpl_F44MbzmtNJ7vgsf11bzRBB6psVrK`) at the exact same URL **https://kcr-gt-studio.vercel.app** and verified `storage: neon-postgres`, all `M1–M5` auth checks, round-trip save/readback, and clean table state (`0` test rows left). Noted `page_896` paleographic sub-dot `व़` for `/v/` (`अव़धि`, `पव़नसुत`, `देव़`, `गाव़त`, `आव़त`, `तपाव़त`, `श्रव़त`, `तव़`). |
| 2026-12-31 14:23 IST | Restored all `81` `M1` lines into Neon Postgres (`M3` paused in Blob) | Restored Dakshan's `M1` pages into `kcr-gt-db`: **`60` `verified`** (`page_004` `7`, `page_502` `21`, `page_858` `21`, `page_894` `11`) + **`21` `uncertain` drafts** (`page_896` `21`, pending human check). Verified live on `https://kcr-gt-studio.vercel.app/api/state` (`81` total). Medwin's `78` exact lines (`page_342` `21`, `page_602` `7`, `page_680` `8`, `page_862` `21`, `page_904` `21`) remain safely inside paused `kcr-gt-blob` (`HTTP 403 Your store is blocked` until Jan 30, 2027 or Pro upgrade, unless recovered from Medwin's open browser tab). |
| 2026-12-31 15:11 IST | Set 2-min visible-only sync & removed 10s Verify timer | Updated [index.html](local_data/vercel_gt_app/public/index.html) to sync every **2 minutes (`120000 ms`)** while visible (`visibilitychange` threshold `120000 ms`) and removed the **10-second cooldown** from `#verifyModal` (button enabled immediately, keeps confirmation popup + OCR-unchanged warning + `Unchanged OCR` column). Deployed live (`dpl_AH3P26JCU3bDmCi3XERi49jweLaq`) on **https://kcr-gt-studio.vercel.app**; `81` lines intact in Neon Postgres. |
| 2026-12-31 15:21 IST | Restored 10s Verify timer, added subtle credit & 15-min GitHub Actions backup | Re-added the **10-second cooldown** (`Confirm & Save (10s)`, `Enter` blocked while counting down) and subtle bottom-right `"Developed by Dakshan Karthic"` credit in [index.html](local_data/vercel_gt_app/public/index.html); deployed & verified live (`dpl_vYWKDEA6UCPPHD47iHDoRGPAfWpv`) alongside `120000 ms` visible-only sync, `kcr20_backup_v2` offline backup, and `Unchanged OCR` column. Downloaded live Neon Postgres snapshot (**`85` verified lines**: `M1` Dakshan `81/81` across `page_004, 502, 858, 894, 896`, `M3` Medwin `4` on `page_904`; `M2`/`M4` `0` so far) into [kcr_eval_20_backups/](kcr_eval_20_backups/) via comment-free [fetch_backup.py](kcr_eval_20_backups/fetch_backup.py) and pushed automated **every-15-min** cloud backup workflow [.github/workflows/backup_gt.yml](.github/workflows/backup_gt.yml) to `origin/main` (`1045503`, zero local PC background processes). |
| 2026-12-31 15:35 IST | Backed up `87` live lines & deployed hardened auth/bot/header security stack | Pulled & pushed **`87` verified lines** (`M1` `81/81`, `M3` `6` on `page_904`) to GitHub (`cd9ee9f`) before locking `/api/state`. Added `SESSION_SECRET` & `KCR_BACKUP_TOKEN` (Vercel Secret envs, prod/preview), [api/_security.js](local_data/vercel_gt_app/api/_security.js), [api/logout.js](local_data/vercel_gt_app/api/logout.js), HMAC-SHA256 `HttpOnly; Secure; SameSite=Strict` cookies (removed `kcr_editor_pin` from `localStorage`), Postgres `kcr_rate_limits` lockout (`5` fails→`30 min`, honeypot→`60 min`, `350 ms` tarpit), strict `Origin`/`Sec-Fetch-Site` CSRF & bot-UA guards (zero Neon wakeup for unauthenticated `GET /api/auth` or bots), `M1`/`M5`-only `/api/roster`, decoupled password lookup (`PIN_M1..M5` / `PIN_HASH_M1..M5` ready), payload/bbox/allowlist caps, `esc()` hardening, [robots.txt](local_data/vercel_gt_app/public/robots.txt), and strict security headers in [vercel.json](local_data/vercel_gt_app/vercel.json) (kept `/scans/*` CDN-cached `public`). Updated [fetch_backup.py](kcr_eval_20_backups/fetch_backup.py) & [backup_gt.yml](.github/workflows/backup_gt.yml) (`e3d478a`) to use `KCR_BACKUP_TOKEN`. Caught critical Git-integration bug (`git push` auto-built empty repo root → `404` & `2 CPU min`/push); promoted working `dpl_9CVGhPZyA9EKb74tUMBjkAkUTpVE` back live and verified all `21` security checks (`401`/`403`/`200`). Pending user approval: `vercel git disconnect`, `vercel firewall publish` (`5` staged rules), GitHub Secret `KCR_BACKUP_TOKEN`, and stronger passphrases. |
| 2026-12-31 15:44 IST | Published 5 Vercel Edge Firewall rules (free Hobby) | With user approval, published: `Block Scanner Paths` (`Deny`), `Rate Limit Auth API` (`15 req / 60s -> deny 15m`), `AI Assistants: Deny`, `AI Crawlers: Deny`, `Bot Protection: Log`. Verified live: `GET /` `200`, `/.env` `403`, `/.git/config` `403`, `/wp-login.php` `403`, `GPTBot` `403`, `KCR-Backup-Bot/1.0` + Bearer token `200`. Awaiting user approval for `vercel git disconnect` (to prevent future `git push`es from overwriting prod with `404`). |
| 2026-12-31 15:46 IST | Disconnected Vercel Git auto-deploy & audited free-tier limits | With user approval, ran `vercel git disconnect --confirm-name kcr-gt-studio` (`Git Repository: Not connected`), stopping empty repo-root `404` overwrites and `2 CPU min`/push build waste. Verified live `GET /` `200` (`72,187` bytes). Flagged Neon Free (`100 CU-h/mo`, `0.25 CU`, `5 min` scale-to-zero) math: `24/7` visible tab = `~180 CU-h/mo`, `24/7` `15-min` backup = `~60 CU-h/mo`; recommended hourly or daytime-only backup + closing idle tabs. |
| 2026-12-31 15:49 IST | Backup updated to `90` verified lines & local token path fixed | Fixed [fetch_backup.py](kcr_eval_20_backups/fetch_backup.py) to resolve local `.backup_token.txt` relative to `__file__` (`48622d9`), pulled & pushed **`90` verified lines** (`M1` `81/81`, `M3` `9` on `page_904`, `b032092`). Verified live site stayed `200` after `git push` (confirming Vercel Git disconnect). Noted `RECENT_RUNS=0` on GitHub Actions yet (awaiting manual first run or cron tick) and advised rotating `KCR_BACKUP_TOKEN` since it was pasted in chat. |
| 2026-12-31 17:45 IST | Full local PC backup saved (`184` lines, `216` history entries, `4` box ops) | Pulled live Neon Postgres state into both [kcr_eval_20_backups/](kcr_eval_20_backups/) (local, not yet pushed) and full self-contained snapshot [snapshot_20261231_1745_IST](local_data/website_backups/snapshot_20261231_1745_IST) (`raw_state.json`, `all_lines.csv`, `all_edit_history.csv`, `box_ops.csv`, `base_benchmark_20.json`, `pages/*_diplomatic_gt.txt`, `SUMMARY.md`). Progress: **`183` verified + `1` excluded = `184` total** (`M1` `80`, `M3` `70`+`1` excl across `page_342, 602, 862, 904`, `M4` `32` across `page_916, 636`, `M5` `1`, `M2` `0`). Confirmed `GH_ACTIONS_RUNS=0` still. |
| 2027-01-01 00:43 IST | Full PC + GitHub backup saved (`275` lines, `309` history, `6` box ops) | Pulled live Neon Postgres state into [snapshot_20270101_0043_IST](local_data/website_backups/snapshot_20270101_0043_IST) and pushed [kcr_eval_20_backups/](kcr_eval_20_backups/) to `origin/main` (`1c019f6`). Progress: **`274` verified + `1` excluded = `275` total** (`M1` `81/81` incl. `1` edited by `M5`, `M3` `91`+`1` excl across all `5/5` pages, `M4` `91/91` across all `5/5` pages, `M2` `11` so far across `page_898, 1045, 320`). Noted `1` failed GitHub Actions scheduled run (`2026-12-31T17:41:41Z`). |
| 2027-01-01 11:42 IST | **All 20/20 `KCR-Eval-20` pages downloaded** (`342` lines: `335` verified, `5` uncertain, `2` excluded) | Pulled full live state into [snapshot_20270101_1141_IST](local_data/website_backups/snapshot_20270101_1141_IST) (`389` history entries, `8` box ops: `page_1045, 320, 602, 862, 894, 896, 898, 904`) and pushed all 20 page `.txt` files + CSV/JSON to `origin/main` (`133ebd0`). Final split: `M1` `80`+`1` (`M5`), `M3` `91`+`1` excl, `M4` `91`, `M2` `72`+`5` uncertain (`page_1045`)+`1` excl (`page_320`). Ready for `score_gt.py` quality audit & true unseen CER/Acc scoring. |
| 2027-01-01 11:46 IST | **Scored all available OCRs on `KCR-Eval-20` (`335` verified lines, `15,990` chars)** | Saved [ocr_benchmark_report.md](local_data/website_backups/snapshot_20270101_1141_IST/ocr_benchmark_report.md). **`DevaCTC-HTR R2`** (Tier-2, `7` full pgs / `147` lines / `6,990` chars): **`80.13%` DipAcc (`CER 19.87%`) / `83.95%` AlloAcc** (`+10.55 pts` Dip / `+14.02 pts` Allo over `PP-OCRv6 small` `69.58% / 69.93%`); full `8`-pg incl. `page_1045` (`2.60%` colophon collapse): **`79.30%`** DipAcc vs `76.40%` raw (`+2.90 pts` danda fix); Viterbi spacing = `79.30%` (`0.00%` loss). **`PP-OCRv6 small` zero-shot**: **`66.37%` DipAcc (`CER 33.63%`)** overall (`63.82%` Tier-1 unseen, `69.58%` Tier-2). **`Surya Random-50`** (`page_904, 916` Tier-1 overlap, `1,971` chars): **`55.10%` DipAcc**. Quality audit: **`334/335` (`99.7%`) genuinely edited** (`M2`: `54.8s/line`, `M3`: `93.2s/line`, `M4`: `91.0s/line`, `M5`: `306.2s`, `0`–`1.1%` unchanged OCR). Next: run `DevaCTC-HTR R2`, `IndicOCR`, `Surya 2.5`, `Qwen2.5-VL`, `Tesseract`, & `Mitra` on all `12` Tier-1 unseen pages. |
| 2027-01-01 14:21 IST | **Category-wise split & root-cause diagnosis (`1,046` scans + `335` GT lines)** | Saved [CATEGORY_DIAGNOSIS.md](local_data/category_split_kcr20/CATEGORY_DIAGNOSIS.md) + category CSV splits in [category_split_kcr20/](local_data/category_split_kcr20/). **`20/20` category match** (`Man==Auto`). Identified **`84` text folios missing `DevaCTC-HTR` OCR** (`39` Golden, `17` Tightly Spaced, `13/13` Mixed, `12` Stained, `1` Wide Margin, `1` Standard, `1` Sparse). **Root causes on `DevaCTC-HTR R2` (`6,990` ch):** (1) **BLLA horizontal edge-clipping = `343/684` (`50.1%`) of all deletions (`+4.91 pts`)** (`Tightly Spaced` `63.4%`, `Standard` `59.7%`, `Golden` `57.7%` vs padded `PP-OCRv6` `13.6%`!), (2) **`व→ब` (`199`) + `॥→।`/`॥`-del (`237`) + `ष→ख` (`46`) = `482` errors (`+6.90 pts`)** → **`~91.9%` fixable ceiling**. **Confidence calibration proven broken:** heuristic `confidence_score` gives `r=+0.245` vs `PP-OCRv6` (`n=20`) and **`r=-0.444` vs `DevaCTC-R2` (`n=7`)** (`Golden` beat `Faded`/`Stained`/`Wide`). |
| 2027-01-01 14:53 IST | **Generated & visually verified 4 IEEE-style paper figures + exact disjoint waterfall** | Created comment-free [generate_paper_figures.py](pipeline/generate_paper_figures.py) generating 300 DPI `.png` + vector `.pdf` in [paper_figures/](paper_figures/) (`fig1_model_comparison`, `fig2_category_and_corpus`, `fig3_error_waterfall_and_calibration`, `fig4_edge_clipping_and_synthetic`) plus full narrative [PAPER_EXPLANATION.md](paper_figures/PAPER_EXPLANATION.md). Corrected double-counting in `edge_del` vs `danda` overlap: exact disjoint `DevaCTC-R2` waterfall is **`80.13%` → `+4.91` edge clip → `+2.53` non-edge danda → `+2.85` `va/ba` → `+0.73` `ssa/kha+sha/sa+candra` = `91.14%` ceiling** (`8.86%` residual true errors, `619` edits). Visually inspected all 4 PNGs and fixed legend/label placements. |
| 2027-01-01 17:20 IST | **Added IEEE architecture flowchart (`fig5`)** | Created comment-free [generate_architecture_flowchart.py](pipeline/generate_architecture_flowchart.py) generating visually verified [fig5_architecture_flowchart.png](paper_figures/fig5_architecture_flowchart.png) + `.pdf` covering all 4 stages (`Canny` + `Sobel-X FFT` router → `BLLA 1.26M` / `LCNetV4` / `LightSVTR` / `CTC ~3.06M recog.` → `L0–L3` aging + `39`-signal audit + `KCR-Eval-20` calibration loop → `U+094D` Viterbi spacer). Updated [PAPER_EXPLANATION.md](paper_figures/PAPER_EXPLANATION.md). |
| 2027-01-01 21:00 IST | **Removed ALL 21-line penalties, built post-processor, clean model-only `fig5` & multi-SOTA Colab NB** | Deleted hardcoded `abs(n-21)` penalties & `!=21` flags from [degradation_confidence.py](pipeline/degradation_confidence.py), [make_readable_output.py](pipeline/make_readable_output.py), and upgraded [preprocess_21lines.py](pipeline/preprocess_21lines.py) to adaptive peak-count slicing (`--lines 0`). Built comment-free [postprocess_ocr.py](pipeline/postprocess_ocr.py) and ran on all `437` pages (`0` 21-line flags): full 8-pg Tier-2 Raw **`76.40%` → `79.02%` diplomatic (`readable_output_v2`) → `82.60%` scribe-aligned (`readable_output_v2_scribe`, `+6.20 pts`, `438` errors fixed)**; 7-pg matched **`80.13%` → `83.75%`** *(honestly noted `90%+` requires padded re-inference + Round-3 retraining, not post-processing alone)*. Redesigned clean proposed-model-only [fig5_architecture_flowchart.png](paper_figures/fig5_architecture_flowchart.png) (zero external baselines, zero 21-line cap). Built comment-free [Run_KCR_Eval20_SOTA_Benchmark_Colab.ipynb](Run_KCR_Eval20_SOTA_Benchmark_Colab.ipynb) (`15` cells) covering `Tesseract 5`, `IndicOCR`, `Mitra-Sanskrit`, `Qwen2.5-VL-Sanskrit`, & `Gemma-3-4B-Sanskrit`. |
| 2027-01-01 21:07 IST | **Upgraded `Run_KCR_Eval20_SOTA_Benchmark_Colab.ipynb` for Colab `L4` (24 GB `bf16`)** | Verified live repos (`dharmamitra/mitra-sanskrit-ocr-htr`, `buddhist-nlp/mitra-sanskrit-ocr`, `snskrt/gemma-3-4b-it-sanskrit-ocr`, `snskrt/qwen2-5-vl-sanskrit-ocr`), switched `Gemma-3-4B-Sanskrit` & `Qwen2.5-VL-Sanskrit` to **native `bfloat16`** on `L4` (auto-4-bit fallback on `<20 GB`), enabled all `5` core OCRs by default + optional Kraken padded cell, added auto-backup to `/content/drive/MyDrive/kcr_sota_eval20_backup/` + CSV/ZIP export, AST-verified (`18` cells, `0` `#` comments). |
| 2027-01-01 23:39 IST | **Completed `L4` 5-model `KCR-Eval-20` SOTA benchmark (`100` page runs, `15,990` chars)** | Executed [Run_KCR_Eval20_SOTA_L4_v3.ipynb](Run_KCR_Eval20_SOTA_L4_v3.ipynb) (`+26 px` safe inner crop, `U+2581` cleanup, `bf16`); saved [l4_sota_summary.json](kcr_eval_20_backups/analysis/l4_sota_summary.json) & [l4_sota_per_page.csv](kcr_eval_20_backups/analysis/l4_sota_per_page.csv). **`bodhan-ai/indic-ocr` (zero-shot)** hit **`83.59%` Dip / `84.09%` ScribePost / `84.33%` Allo on `18/20` non-loop pages** (`82.96%` on `11/12` Tier-1 unseen; peaked **`91.60%`** `page_320`, **`90.75%`** `page_695`, **`90.17%`** `page_916`, **`88.81%`** `page_502`) and **beat `DevaCTC-HTR R2` on `6/7` exact Tier-2 pages (`84.35%` vs `80.13%`, `+4.22 pts` pooled; `+11.40 pts` on Faded `page_502`!)**. **Loop-collapse discovery:** `IndicOCR` looped on `page_004` (`-737.2%`) & `page_1045` (`-2733.8%`), pulling raw `20/20` down to `48.77%` → **Hybrid Loop-Guard Router (`IndicOCR` + monotonic `CTC` fallback) reaches `83.36%` Dip / `84.08%` Allo across ALL `20/20` pages (`+34.59 pts` over `IndicOCR` alone!)**. Others (`20/20` raw): `Tesseract 5` `26.56%`, `Mitra` `14.85%` (`14/20` empty due to `eos_token_id=248044` vs vocab `65424`; `61.48%` pooled on `5` normal non-empty pgs), `Qwen2.5-VL-Sanskrit` `14.23%`, `Gemma-3-4B-Sanskrit` `-6.44%`. |
| 2027-01-01 23:50 IST | **Prepared both Jan 2 Dr. Mastan meeting deliverables** | Built [DEGRADATION_CATEGORIZATION_AND_CONFIDENCE.md](paper_draft/DEGRADATION_CATEGORIZATION_AND_CONFIDENCE.md) (layout-first thresholds, `1,046`-folio distribution, LOPO calibration showing heuristic error vs Empirical Bayes shrinkage `λ=2.0`: `Hybrid20` MAE `10.44→6.47`, `IndicNL18` `11.03→5.36`, `PP-OCRv6` `19.41→11.64`, `DevaCTC-R2` `9.92→2.48`; `2/6=33.3%` loop rate on `Mixed+Sparse` vs `0/14=0.0%` on `Full-Text`) and [methodology_and_results.tex](paper_draft/methodology_and_results.tex) + [METHODOLOGY_AND_RESULTS_PREVIEW.md](paper_draft/METHODOLOGY_AND_RESULTS_PREVIEW.md) (**strictly Methodology + Experimental Results only**, IEEEtran draft, verified exact `postprocess_ocr.py` scores `76.40%→79.02%→82.60%` & GT scribe counts `व=707/ब=18, ष=187/ख=4, ॥=710/।=22`). |
| 2027-01-02 00:00 IST | **Built updated Overleaf Madrid Beamer deck + matching PPTX (old Dec 7 archived)** | Archived old Dec 7 PPTX & Beamer ZIP untouched in `paper_draft/reference_old_presentation/` (local). Created exact `Madrid` academic-blue `pdfLaTeX`-native 20-slide Overleaf deck [overleaf_beamer_jan2/main.tex](overleaf_beamer_jan2/main.tex) + [Kanchana_Chitra_Ramayana_Overleaf_Beamer_Jan2.zip](Kanchana_Chitra_Ramayana_Overleaf_Beamer_Jan2.zip) (`6.15 MB`, `0` missing images, `0` non-ASCII chars, balanced braces/envs) and visually verified matching 14-slide PPTX [Jan2_Meeting_Degradation_Confidence_and_Results.pptx](paper_draft/Jan2_Meeting_Degradation_Confidence_and_Results.pptx) (`6.2 MB`). Both decks explicitly include **What Is Updated (Dec 7 → Jan 2)** and the **Honest Path to `90%+` Accuracy** (3 unseen pgs already `>90%`; why post-processing alone stops at `82.60%–83.75%`; exact disjoint waterfall to `91.14%`; 3-step roadmap via padded crops + Round-3 / `IndicOCR` fine-tuning). |
| 2027-01-02 00:25 IST | **Rebuilt all Jan 2 drafts & decks on pure `DevaCTC-HTR` in exact old texture/flow** | Per user correction, removed the off-track "Hybrid `IndicOCR` + CTC" framing across [DEGRADATION_CATEGORIZATION_AND_CONFIDENCE.md](paper_draft/DEGRADATION_CATEGORIZATION_AND_CONFIDENCE.md), [methodology_and_results.tex](paper_draft/methodology_and_results.tex) (`5` tables, balanced), [METHODOLOGY_AND_RESULTS_PREVIEW.md](paper_draft/METHODOLOGY_AND_RESULTS_PREVIEW.md), **26-slide `Madrid` Overleaf Beamer** [overleaf_beamer_jan2/main.tex](overleaf_beamer_jan2/main.tex) + [Kanchana_Chitra_Ramayana_Overleaf_Beamer_Jan2.zip](Kanchana_Chitra_Ramayana_Overleaf_Beamer_Jan2.zip) (`18.37 MB`, `24` images, `0` missing, `0` non-ASCII), and **18-slide old-texture `#FAF8F5`/`#0F172A`/`#D97706` PPTX** [Jan2_Meeting_Degradation_Confidence_and_Results.pptx](paper_draft/Jan2_Meeting_Degradation_Confidence_and_Results.pptx) (`14.0 MB`, visually verified all `18/18` slides: zero table overlaps, minimal boxes, full math equations, exact `BLLA` `1.26M` + `PP-OCRv6 small` `3.06M` tensor output shapes, unpadded `R2` `19.87%` CER vs padded+`R3` `<=8.86%` CER / `91.14%` Acc breakdown, and visual output slides at the back). `bodhan-ai/indic-ocr` (`48.77%` raw on `20/20`, `2` loops; `83.59%` on `18/20` NL) is strictly an external baseline. |
| 2027-01-02 00:40 IST | **Polished Jan 2 decks: Main Focus first, bold page pills, strict grid & diverse outputs** | Re-ordered both **19-slide PPTX** [Jan2_Meeting_Degradation_Confidence_and_Results.pptx](paper_draft/Jan2_Meeting_Degradation_Confidence_and_Results.pptx) (`16.9 MB`) and **28-slide `Madrid` Overleaf Beamer** [overleaf_beamer_jan2/main.tex](overleaf_beamer_jan2/main.tex) + [Kanchana_Chitra_Ramayana_Overleaf_Beamer_Jan2.zip](Kanchana_Chitra_Ramayana_Overleaf_Beamer_Jan2.zip) (`21.09 MB`, `33` images, `0` missing, `0` non-ASCII) to lead with **Page-Specific Degradation Categorization & Category-Wise Confidence Scoring** as the centerpiece. Added high-contrast rounded page-number pills (`1 / 19`–`19 / 19`) on every PPTX slide and bold footline page numbers in Beamer, framed every image on a strict grid, added concise definitions of `DevaCTC-HTR` & Monotonic CTC, and added diverse visual outputs (`page_016/op_016`, `page_020/op_020`, `model_diff_024`, `op_300/500/854/1036`). |

---

## 📐 Rules for AI Assistant

> **MANDATORY: Any AI assistant working on this project MUST follow these rules.**  
> **Read this entire `rule_book_dk.md` before editing files, drafting papers, or running experiments.**

### Rule 1 — Read Before You Act
- **Always read this full `rule_book_dk.md`** at the start of every new chat session.
- Do NOT ask the user to re-explain facts, decisions, or numbers already documented here.
- Check the **Information Log**, **Known Issues**, and **Main To-Do List** before starting work.

### Rule 2 — Log Everything with Timestamps
- **Every time the user shares new info, run results, or decisions**, add a new row to the **Information Log (Chronological)** table at the bottom.
- Format: `| YYYY-MM-DD HH:MM IST | Topic | Key Information |` (local time IST, UTC+5:30).

### Rule 3 — Update Progress as You Go
- Check off completed tasks in **Current Progress** and **Research & Build Phases**.
- When a Phase finishes, add the finished date to its header and move old `**Current Status**` lines up as `**Phase X Status:** Finished on YYYY-MM-DD`. Never delete history.
- Update `**Last Updated**` at the top and prepend the previous timestamp to `**Previous Updates**`.

### Rule 4 — Respect Confirmed Decisions & Framing Rules
| Decision | Value | Status |
| --- | --- | --- |
| Core novelty framing | End-to-end auto-annotated pipeline (NOT Kraken/LSTM alone) | ✅ Confirmed |
| Ground-truth anchor wording | `84` checked GT lines / `4,143` non-space chars (`page_010, 012, 022, 024`) | ✅ Confirmed |
| Metric separation | Never directly mix Character Accuracy (`Char Acc` / `CRR`) with Word Accuracy (`IndicOCR-HW`) | ✅ Confirmed |
| Public README filter | Exclude external baselines `> 83.21%`, omit `100.00% raw WER` notes, zero AI clichés / em-dashes | ✅ Confirmed |
| Mixed/sparse layout rule | Zero `<21`-line penalty for `Mixed (Image + Text)` or `Sparse / Closing Text` pages | ✅ Confirmed (2026-12-29) |
| Paper draft priority | Write **Methodology** + **Experimental Results** first; hold off Intro, Abstract, Related Work, Conclusion | ✅ Confirmed (Dec 7 meeting) |
| Code comments | Keep `0` `#` comment lines in `pipeline/*.py` and `.ipynb` code cells | ✅ Confirmed (2026-12-11) |
| GitHub MathJax syntax | Use `` $`...`$ `` for inline math and fenced ```` ```math ```` blocks for display equations | ✅ Confirmed (2026-12-11) |
| Git repo hygiene | Do NOT commit/push or expose `ocr_test_10pages*` unless the user explicitly asks | ✅ Confirmed |

### Rule 5 — Code & Evaluation Conventions
- **Local Python:** `python3` (`3.9.6`) has `numpy` and `PIL` only — avoid `cv2`/`scipy`/`matplotlib` in local scripts, and avoid backslashes inside f-string expressions (`{...}`) for Python 3.9 compatibility.
- **Unicode normalization:** Always apply NFC and `.replace("\u2581", " ")` before Levenshtein CER/WER scoring (critical for `bodhan-ai/indic-ocr` and SentencePiece models).
- **Exact provenance:** Distinguish *auto-labeled validation* (`86.2%` on `20` held-out folios), *alignment candidate pool checked GT* (`83.21%` on `84` lines), and *strictly unseen human-verified test sets* (pending). Never present heuristic scores as calibrated probabilities without stating how they were derived.

### Rule 6 — Current Model & Artifact State
| Component | Status | Headline Metric |
| --- | --- | --- |
| `DevaCTC-HTR` (Kraken 7.2 Round 2) | ✅ Done (`437` pgs) | `16.79%` mean CER / `83.21%` Char Acc (`84` GT lines) |
| `bodhan-ai/indic-ocr` (Official HF) | ✅ Ran (`2026-12-29`) | `19.54%` raw / `20.48%` crop CER (`▁` cleanup pending); `0.00%` L0–L2 synthetic |
| `Surya OCR 2.5` (Candidate CPU GGUF) | ✅ Scored (`ocr_output.zip`) | `26.93%` mean CER / `73.07%` Acc (`84` GT lines) |
| `Surya OCR 2.5` (CUDA + Auto-Crop NB) | ⏳ Ready to run | `Run_Surya25_Benchmark_Colab.ipynb` |
| `Surya` (`84`-crop FT) | ✅ Audited | `0.00%` memorized; `37.20%` unseen 3-pg pooled CER |
| `Qwen2.5-VL-3B-Instruct` | ✅ Done (T4 FP16) | `72.32%` crop / `92.72%` raw CER; L0–L3 `3.91% → 91.02%` |
| `degradation_confidence.py` (1,048 scans) | ⏳ Running with friend | Local `15`-scan test: `15/15` exact layout tags |

### Rule 7 — Security & Data Safety Reminders
- **Never ask for or echo `HF_TOKEN`** or GitHub PATs in chat; load via env var, Colab Secrets, or `getpass`.
- **Google Drive `DIGITAL FLIPBOOK`:** keep link sharing set to **`Viewer`**, never `"Anyone with the link: Editor"`.
- **Colab GPU quota:** Always shut down idle sessions (`Colab: Remove Server` or `runtime.unassign()`).

### Rule 8 — When User Gives New Info
Whenever the user supplies new outputs, files, meeting notes, or decisions:
1. **Acknowledge** the update concisely.
2. **Append a timestamped IST row** to the **Information Log**.
3. **Update** affected tables (**Benchmark Results**, **Current Progress**, **Main To-Do List**, **Known Issues**, **Rule 6**).
4. **Bump `Last Updated`** and move the old timestamp into `Previous Updates`.
5. Add finalized choices to **Rule 4 (Confirmed Decisions)**.

---

## Reference Links

- **GitHub Repository:** https://github.com/Dakshankarthic/iit-bhu-intern.git
- **Dataset Folder (`DIGITAL FLIPBOOK`):** https://drive.google.com/drive/folders/1yDZHgDjJNwNhnTJo__yB_942ZnCiPwGC
- **Official IndicOCR:** https://huggingface.co/bodhan-ai/indic-ocr
- **Historical Sanskrit Devanagari Model (next baseline):** https://huggingface.co/buddhist-nlp/mitra-sanskrit-ocr-htr
- **Coforge AI Lab Open Day 2026:** https://coforgelab.netlify.app/events/open-day-2026/index.html
- **Main README:** [`README.md`](README.md) · **Submitted Abstract:** [`abstract/DevaCTC-HTR_Open_Day_2026_Abstract.pdf`](abstract/DevaCTC-HTR_Open_Day_2026_Abstract.pdf)

---

## How to Continue in a New Chat Session

Copy and paste this into any new AI chat to provide full context:

> **Project:** Kanchana Chitra Ramayana — Historical Devanagari OCR (`DevaCTC-HTR`)  
> **Workspace:** `/Volumes/W/intern` (GitHub: `https://github.com/Dakshankarthic/iit-bhu-intern.git`)  
> **Rulebook:** `/Volumes/W/intern/rule_book_dk.md` — contains full project history, benchmark ledger, known issues, build phases, AND rules for the AI to follow.  
> **Current phase:** Phase 3 — SOTA benchmarking (`IndicOCR` ran, CUDA `Surya 2.5` ready), full `1,048`-folio degradation-category audit running with teammate, and **IGCNN/IJCNN 2027 paper draft (`Jan 31, 2027` deadline)**.  
> **Next milestone:** Collect `degradation_audit_1048.zip`, run `Run_Surya25_Benchmark_Colab.ipynb`, and draft Methodology + Experimental Results in LaTeX.  
> **⚠️ Read the ENTIRE `rule_book_dk.md` first — especially the "Rules for AI Assistant" section — before editing any code or making changes.**
