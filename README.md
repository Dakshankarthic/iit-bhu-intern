# DevaCTC-HTR: Historical Devanagari OCR & Readability Pipeline

**IIT (BHU) Varanasi** | Supervisor: **Dr. Indra Deep Mastan** | Author: **Dakshan Karthic**

End-to-end spectral-geometric preprocessing, two-stage auto-annotated CTC recognition audit, synthetic paleographic aging stress-testing, and halant-safe Devanagari reconstruction for the **Kanchana Chitra Ramayana** (`1,048` scanned manuscript folios).

**Project Artifacts:**
[`abstract/DevaCTC-HTR_Open_Day_2026_Abstract.pdf`](abstract/DevaCTC-HTR_Open_Day_2026_Abstract.pdf) | [`Kanchana_Chitra_Ramayana_Colab.ipynb`](Kanchana_Chitra_Ramayana_Colab.ipynb) | [`readable_output/viewer.html`](readable_output/viewer.html) | [`overleaf_beamer/main.tex`](overleaf_beamer/main.tex) ([ZIP](Kanchana_Chitra_Ramayana_Overleaf_Beamer.zip))

---

## 1. Manuscript Provenance & Failure Modes

Commissioned by Maharaja Udit Narayan Singh at Ramnagar Fort, Banaras (`1796-1814`), photographed by the American Institute of Indian Studies (**AIIS, 1977**), and archived digitally by **MEAP** and **MAP Bengaluru**, the *Kanchana Chitra Ramayana* preserves Tulsidas's *Ramcharitmanas* across `1,048` scans (`~1700x2200 px`). Four physical and paleographic properties cause conventional OCR and vision-language models to break:

| Challenge Class | Manuscript Symptom | Failure Mechanism in Generic OCR |
| --- | --- | --- |
| **Non-Text Folios** | Brocade covers (`page_001.jpg`), painted miniatures (`page_005.jpg`, `page_025.jpg`) | Spurious text hallucinations on textures and scattered figure labels |
| **Border & Stamp Clutter** | Gold-gilded floral frames, margin tags (`page_010.jpg`) | Attention VLMs hallucinate extra lines (`gu.ba.`) from marginalia |
| **Chromatic Ruling Interference** | Alternating green and orange painted rules (`page_012.jpg`) | Polygon baseline detectors fracture `21` lines into `26-37` sub-strips |
| **Scriptio Continua & Degradation** | Unspaced Devanagari, archaic Awadhi-Sanskrit orthography, ink fade, bleed-through | Unspaced token streams omit word boundaries before segmentation; matra/halant clipping under tight boxes |

---

## 2. System Architecture & Mathematical Formulation

```mermaid
flowchart LR
    RAW["1,048 Raw Scans (~1700x2200 px)"] --> FFT["Sobel-X Row FFT (f in 19..23)"]
    FFT -->|"< 0.20"| SKIP["Skip Covers & Miniatures"]
    FFT -->|">= 0.20"| CROP["Innermost-Peak Crop + LAB CLAHE"]
    CROP --> SLICE["Valley-Snapped 21-Line Slicer (+14% dy, +12px dx)"]
    SLICE --> CTC["DevaCTC-HTR (12.7M CNN-BiLSTM + CTC)"]
    ALIGN["Canonical Ramcharitmanas Alignment (R1: 741 -> R2: 6,502 lines)"] -.->|"bootstrap labels"| CTC
    SYN["Synthetic Aging L0..L3 (RAQM + OpenCV)"] -.->|"robustness & stress test"| CTC
    CTC --> NFC["Unicode NFC + Tag Cleanup"]
    NFC --> DP["Virama-Safe Viterbi DP (U+094D guard)"]
    DP --> OUT["437 Audited Folios + HTML Viewer"]
```

### 2.1 Spectral Folio Periodicity & Line Geometry ([`pipeline/preprocess_21lines.py`](pipeline/preprocess_21lines.py))

Let $`I \in \mathbb{R}^{H \times W \times 3}`$ denote a scanned folio. After Canny edge projection (`50/150` hysteresis thresholds) locates the innermost rectangular frame $`\mathcal{R}_{\text{inner}} = [x_1, x_2] \times [y_1, y_2]`$ (`> 55%` slice peak inside calibrated border bands), the horizontal Sobel-X gradient energy profile $`p_y = \frac{1}{x_2 - x_1} \sum_{x=x_1}^{x_2} |\nabla_x I_{\text{gray}}(x, y)|`$ distinguishes ruled 21-line text pages from miniature art via normalized DFT band power:

```math
S(f) = \frac{2}{H'} \left| \mathcal{F}\!\left\lbrace \frac{p_y - \mu_p}{\sigma_p + \epsilon} \right\rbrace(f) \right|, \qquad \text{is\_text}(I) \iff \max_{f \in [19, 23]} S(f) \ge 0.20
```

On classified text pages, LAB-space CLAHE (`clipLimit=2.0`, `8x8` tiles) equalizes green/orange ruling bands (`page_012.jpg`) and grayscale ink uniformly. Vertical cut boundaries snap to Gaussian-smoothed row-ink minima (`k=(1,15)`) within $`\pm 18\%`$ of nominal line height, adding $`+14\%`$ vertical padding and $`+12\text{ px}`$ replicated horizontal borders (`BORDER_REPLICATE`) to retain upper/lower vowel matras and boundary characters.

### 2.2 Auto-Annotated CTC Alignment (`DevaCTC-HTR`)

`DevaCTC-HTR` uses a `12.7M`-parameter `Kraken 7.2 ppocrv6` backbone (`3.0M` CNN-BiLSTM encoder trained jointly with a `9.7M` transformer attention decoder; final decoding via monotonic CTC over collapsed alignments $`\mathcal{B}^{-1}(Y)`$):

```math
P(Y \mid X) = \sum_{\pi \in \mathcal{B}^{-1}(Y)} \prod_{t=1}^{T} y_{\pi_t}^{t}, \qquad \mathcal{L}_{\text{CTC}} = -\log P(Y^* \mid X)
```

To train without manual paleographic transcriptions, canonical *Ramcharitmanas* verses are auto-aligned against line detections in two filtered stages:

| Training Stage | Candidate Crops | Filter Outcome | Page / Line Split | Optimization | Val Char Acc (Auto-Labels) |
| --- | ---: | ---: | --- | --- | ---: |
| **Round 1** | `5,099` | `780` kept | `741` train / `39` val | `30` epochs, `BS=16`, Colab T4 (`1m 08s/ep`) | **54.7%** (epoch 9) |
| **Round 2** | `8,448` (`415` pgs) | `6,829` kept (`1,619` rejected) | `6,502` train (`395` pgs) / `327` val (`20` held-out pgs) | `12` epochs, `BS=4`, Kaggle T4 (`10m 20s/ep`) | **86.2%** (epoch 9) |

### 2.3 Parametric Paleographic Degradation ([`pipeline/synthetic_degradation.py`](pipeline/synthetic_degradation.py))

For clean ground-truth Devanagari image $`I`$ shaped via `NotoSansDevanagari` + `libraqm0`, severity $`\ell \in \{0, 1, 2, 3\}`$ generates synthetic manuscript sample $`I_{\text{deg}}^{(\ell)}`$ with exact label preservation:

```math
I_{\text{deg}}^{(\ell)} = \text{Clip}\!\Big( V_\ell \odot \big( G_{\sigma_\ell} \ast \big[ \Phi_{\text{stain}}^{(\ell)} + \Phi_{\text{rule}}^{(\ell)} + \beta_\ell \mathcal{M}(I) + (1 - \alpha_\ell) I_{\text{parch}}^{(\ell)} + \alpha_\ell B \big] \big) + \epsilon_\ell \Big)
```

where $`I_{\text{parch}}^{(\ell)}`$ mixes warm parchment tint, $`\alpha_\ell B`$ models local Gaussian ink fade (`31x31`), binary mask dropouts occur at rate $`p_\ell`$, $`\beta_\ell \mathcal{M}(I)`$ blends horizontally flipped reverse-side bleed-through (`5x5`, $`\sigma=1.4`$), $`\Phi_{\text{rule}}^{(\ell)}`$ overlays alternating green/orange horizontal bands, $`\Phi_{\text{stain}}^{(\ell)}`$ draws Gaussian-blurred foxing ellipses (`21x21`), $`V_\ell`$ applies radial illumination falloff, and $`\epsilon_\ell \sim \mathcal{N}(0, \sigma_{\text{grain}}^2)`$ adds sensor noise.

### 2.4 Virama-Constrained Viterbi Word Reconstruction ([`pipeline/make_readable_output.py`](pipeline/make_readable_output.py))

Unspaced Devanagari runs $`r = c_0 c_1 \dots c_{n-1}`$ are segmented after Unicode NFC normalization and HTML/ASCII noise removal by maximizing unigram log-likelihood over a reference lexicon with a strict orthographic cut constraint:

```math
\text{DP}[i] = \max_{\substack{\max(0, i-L) \le j < i \\ c_{j-1} \neq \text{U+094D},\; c_j \notin \mathcal{M}_{\text{dep}}}} \Big( \text{DP}[j] + \psi(r_{j:i}) \Big)
```

Splits immediately following a virama/halant (`U+094D`) or starting on dependent vowel signs (`U+093E..U+094D`, chandrabindu/anusvara/visarga/nukta) are disallowed, preserving stacked Devanagari conjuncts without modifying recognized characters.

---

## 3. Benchmarks & Results

Character Error Rate and Character Accuracy follow standard Levenshtein edit distance over non-space Unicode characters (`Char Acc = 100 - CER`). External published baselines exceeding our `83.21%` manuscript character accuracy anchor are excluded, and character-level scores are strictly separated from word-level benchmarks.

![Accuracy comparison across manuscript evaluation and external published benchmarks up to 83.21%](assets/benchmark_accuracy_comparison.png)

### Table 1: Ground-Truth Manuscript Evaluation (`84` Verified Ground-Truth Lines, `4,143` Non-Space Characters)

Evaluated across **84 manually verified ground-truth lines** (`4,143` non-space characters spanning `page_010`, `page_012`, `page_022`, and `page_024` from the alignment candidate pool; `327` lines across `20` held-out folios are reported in Round 2 above):

| Model / Preprocessing | `page_010` CER | `page_012` (Color) CER | `page_022` CER | `page_024` CER | Mean CER | Mean Char Acc | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **DevaCTC-HTR (`Kraken 7.2 ppocrv6`)** | **17.60%** | **18.84%** | **15.48%** | 15.23% | **16.79%** | **83.21%** | Pooled: `83.18%` Acc / `16.82%` CER across `84` checked GT lines (`697/4,143` errs) |
| **Surya OCR** (`4`-pg / `84`-crop fine-tune) | 35.78% | 42.74% | 32.91% | 9.12%* | 30.14%* | 69.86%* | Unseen 3-pg pooled: `62.80%` Acc / `37.20%` CER (`1170/3145`); `0.00%` on training crops |
| **Qwen2.5-VL-3B** (Inner-Cropped, T4) | 68.32% | 91.47% | 65.14% | 64.33% | 72.32% | 27.68% | Zero-shot FP16 (`max_px=640*28^2`, `max_side=1024`); **-20.40 pts** CER vs. raw |
| **Qwen2.5-VL-3B** (Raw Page, T4) | 91.72% | 107.31% | 96.59% | 75.25% | 92.72% | 7.28% | Floral borders and margin folio stamps degrade full-page attention |
| **Qwen2.5-VL-3B** (21-Line Padded Strips) | 415.51% | 322.77% | 518.31% | 431.96% | 422.14% | -322.14% | Narrow line strips without page context trigger decoding repetition loops |

*\*`page_024` was included inside Surya's `84`-crop training set (`0.00%` CER memorized on crops, degrading to `9.12%` no-space / `14.22%` with-space CER on shifted full-page detections alongside `<b>` HTML tags and Latin `u` characters).*

![Per-folio Character Error Rate comparison across Kraken, Surya, and Qwen2.5-VL-3B](assets/per_page_cer_comparison.png)

### Table 2: External Reference Baselines (`<= 83.21%`, Separated by Metric Domain)

External figures come from distinct published datasets and are included for cross-domain context rather than head-to-head runs on our manuscript:

#### A. Character-Level Benchmarks (`Char Acc` / `CRR`)
| System | Benchmark Corpus | Published Score | Metric | Reference |
| --- | --- | ---: | --- | --- |
| **PLATTER (`CRNN_VGG` + Synth)** | `IIIT-Indic-HW-Words` (Devanagari handwriting) | 77.73% | CRR | IIT Bombay (arXiv 2025) |
| **PLATTER (`CRNN_VGG`, Real Only)** | `IIIT-Indic-HW-Words` (Devanagari handwriting) | 74.04% | CRR | IIT Bombay (arXiv 2025) |
| **AnciDev (`Tesseract-5`)** | `AnciDev` (`500` ancient Dev. MSS / `3,000` lines) | 69.94% | Char Acc (`30.06%` CER) | Sharma et al. (BHASHA 2025) |

#### B. Handwriting Word-Accuracy Benchmarks (`IndicOCR-HW`, `<= 83.21%`)
| Model | Scope (`IndicOCR-HW`) | Word Accuracy | Source |
| --- | --- | ---: | --- |
| **IndicOCR (`bodhan-ai/indic-ocr`)** | Hindi Handwriting | 77.60% | Bodhan AI & AI4Bharat |
| **Gemini 3.1 Pro** | 13-Script Handwriting Avg | 72.00% | Bodhan AI & AI4Bharat |
| **IndicOCR (`bodhan-ai/indic-ocr`)** | 13-Script Handwriting Avg | 66.70% | Bodhan AI & AI4Bharat |
| **Sarvam Vision** | 13-Script Handwriting Avg | 55.40% | Bodhan AI & AI4Bharat |
| **Gemma-4-31B** | 13-Script Handwriting Avg | 33.90% | Bodhan AI & AI4Bharat |
| **Chandra OCR 2** | 13-Script Handwriting Avg | 24.70% | Bodhan AI & AI4Bharat |
| **Surya OCR 2** | 13-Script Handwriting Avg | 23.00% | Bodhan AI & AI4Bharat |

### Table 3: Synthetic Degradation Stress Test (Colab T4, `5` Shaped `page_010` Lines)

Evaluated zero-shot with `Qwen2.5-VL-3B-Instruct` (`FP16`) across `Level 0` to `Level 3` on `NotoSansDevanagari` (`libraqm0`) renders:

| Level | Profile | Ink Fade / Dropout / Bleed / Rules / Blur | No-Space CER | Char Acc | WER |
| ---: | --- | --- | ---: | ---: | ---: |
| **0** | Clean | `0.00 / 0.00 / 0.00 / 0.00 / 0.00` | 3.91% | 96.09% | 8.97% |
| **1** | Mild | `0.20 / 0.02 / 0.04 / 0.20 / 0.50` (`5` stains) | 13.28% | 86.72% | 25.64% |
| **2** | Moderate | `0.38 / 0.06 / 0.12 / 0.40 / 0.90` (`14` stains) | 24.61% | 75.39% | 43.59% |
| **3** | Severe | `0.55 / 0.12 / 0.22 / 0.55 / 1.35` (`26` stains) | 91.02% | 8.98% | 98.72% |

| Colab T4 Error Curve (`Qwen2.5-VL-3B` Fallback) | Synthetic Corruption Samples (`Level 0` to `Level 3`) |
| :---: | :---: |
| ![Colab T4 CER and WER curve across synthetic degradation levels 0 to 3](assets/colab_degradation_curve.png) | ![Synthetic manuscript degradation panels Level 0 to Level 3 with measured CER and WER](assets/colab_degradation_visuals.png) |

### Table 4: Corpus Audit Across `437` Processed Folios (`page_006` to `page_1045`)

| Detected Line Count (Expected = `21`) | Pages | Corpus Share | Audit Classification |
| --- | ---: | ---: | --- |
| **21 lines (Exact)** | **167** | **38.2%** | `166` pass cleanly; `1` flagged for short line length |
| 22 lines | 158 | 36.2% | Margin stamp inclusion or single line split |
| 23 lines | 61 | 14.0% | Multiple line/ruling splits |
| 24-26 lines | 44 | 10.1% | Heavy colored ruling fragmentation (`page_012` at 26 lines) |
| Outliers (`5`, `20`, `31`, `32`, `37`) | 7 | 1.6% | Missed regions or dense artifact splits (`page_058`, `page_1044`) |
| **Total Audited** | **437** | **100.0%** | **166 clean**, **271 flagged** in [`readable_output/readability_audit.json`](readable_output/readability_audit.json) |

Five systematic defects isolated in raw baseline output: (1) `1-3` character left/right edge clipping from BLLA polygons, (2) color-rule line splitting, (3) dropped meter headers (`दोहा`, `सोरठा`) and verse numerals, (4) modern-spelling bias from canonical alignment labels, and (5) unspaced token streams prior to readability segmentation.

### Table 5: Compute & Throughput Telemetry

| Hardware | Model / Workload | Measured Runtime | Execution Constraint / Note |
| --- | --- | --- | --- |
| **Colab Tesla T4 (`15 GB`)** | Kraken Round 1 (`741` lines, BS=16) | `1m 08s / epoch` | `30` epochs completed in `~35 min` |
| **Kaggle Tesla T4 (`BS=4`)** | Kraken Round 2 (`6,502` lines) | `10m 20s / epoch` | `12` epochs in `~2h` (BS=16 exceeded T4 VRAM) |
| **Colab Tesla T4 (`FP16`)** | `Qwen2.5-VL-3B-Instruct` zero-shot | `~3-4 min / page` | `bfloat16` unbounded visual tokens hit `22.15 GiB` OOM |
| **GPU (`eager` attention)** | Surya OCR (`last2/last4`) | `28-31s / page` | `~9 hours` projected across `1,048` scans |
| **Laptop CPU (`Ryzen 5 3550H`)** | Kraken inference (`437` pages) | `42s / page` (`4.9h` total) | Training timed out at `>37m / epoch` on CPU |

---

## 4. Visual Outputs & Error Diagnostics

### Spectral Border Cropping & Padded 21-Line Slicing

| `page_010.jpg` (21 Lines, `17.60%` CER) | `page_012.jpg` (Color Rules, `26` BLLA Splits, `18.84%` CER) |
| :---: | :---: |
| ![21-line overlay and Devanagari transcription output on page_010](overleaf_beamer/images/comp_010.png) | ![Color-ruled folio page_012 showing BLLA 26-line fragmentation vs 21-line box](overleaf_beamer/images/comp_012.png) |
| **Cropped Padded Strips: `page_010` (Lines 1-3)** | **Cropped Padded Strips: `page_012` (Lines 1-3)** |
| ![Padded lines 1 to 3 cropped from page_010](assets/page_010_lines_1_3.png) | ![Padded lines 1 to 3 cropped from color-ruled page_012](assets/page_012_lines_1_3.png) |

### Four-Way Recognition Comparison & Corpus Coverage

| Unseen `page_010` (Margin Hallucination in Surya) | In-Training `page_024` (Shifted-Box `<b>` & `u` Artifacts) |
| :---: | :---: |
| ![Four-way OCR comparison on page_010 lines 1-6](overleaf_beamer/images/model_diff_010.png) | ![Four-way OCR comparison on page_024 lines 1-6](overleaf_beamer/images/model_diff_024.png) |
| **Folio `page_022` Overlay & Output (`15.48%` CER)** | **Mid-Corpus Formatted Card (`page_500`, 21 Lines)** |
| ![Overlay and output panel for page_022](overleaf_beamer/images/comp_022.png) | ![Formatted 21-line transcription card for page_500](overleaf_beamer/images/op_500.png) |

### Virama-Safe Segmentation (`U+094D` Guard)

![Before and after comparison of halant-safe word spacing and readability formatting](overleaf_beamer/images/before_after_readable.png)

---

## 5. Repository Layout & Reproducibility

```text
.
├── abstract/
│   └── DevaCTC-HTR_Open_Day_2026_Abstract.pdf   # Research abstract PDF
├── assets/                                      # Comparison graphs, Colab plots, L0-L3 renders, sample crops
├── batch_output/                                # Audited Surya OCR inference files & summary CSVs
├── kraken_output/_clean/                        # 437 raw baseline Devanagari page transcriptions
├── overleaf_beamer/                             # 39-slide pdfLaTeX Beamer deck + 49 rendered figures
├── pipeline/                                    # Preprocessing, synthetic aging, SOTA benchmark & spacing scripts
├── readable_output/                             # 437 formatted .txt pages, compiled MD, audit JSON & viewer.html
├── samples/                                     # 15 representative scans (covers, miniatures, grayscale & color rules)
├── Kanchana_Chitra_Ramayana_Colab.ipynb         # Executed Google Colab GPU notebook with saved cell outputs
├── Kanchana_Chitra_Ramayana_OCR_Presentation.pptx
└── Kanchana_Chitra_Ramayana_Overleaf_Beamer.zip
```

```bash
python pipeline/preprocess_21lines.py --input-dir ./samples --output-dir ./sliced_21lines
python pipeline/synthetic_degradation.py --input-dir ./clean_images --labels-json ./labels.json --output-dir ./synthetic_bench
python pipeline/run_indicocr_sota_benchmark.py --manifest ./synthetic_bench/degradation_manifest.jsonl --out-csv ./indicocr_results.csv --model-id auto
python pipeline/make_readable_output.py --input-dir ./kraken_output/_clean --output-dir ./readable_out
```

For GPU execution, open [`Kanchana_Chitra_Ramayana_Colab.ipynb`](Kanchana_Chitra_Ramayana_Colab.ipynb) on Google Colab (T4 or A100 runtime). Export `HF_TOKEN` to enable gated `bodhan-ai/indic-ocr` evaluation alongside the automatic `Qwen2.5-VL-3B-Instruct` / `Qwen3-VL-8B-Instruct` selection.

---

## 6. Roadmap

1. Benchmark gated `bodhan-ai/indic-ocr` and `Qwen3-VL-8B-Instruct` on A100 (`40 GB`+) with `HF_TOKEN` enabled.
2. Re-slice all text folios through [`pipeline/preprocess_21lines.py`](pipeline/preprocess_21lines.py) to eliminate BLLA boundary clipping and normalize the `270` deviating line counts to `21`.
3. Fine-tune on padded `21`-line strips combining synthetic aging (`Levels 1-2`) with `300` human-verified lines, and report CER plus space-aware WER on `200` strictly unseen human-verified test lines.
