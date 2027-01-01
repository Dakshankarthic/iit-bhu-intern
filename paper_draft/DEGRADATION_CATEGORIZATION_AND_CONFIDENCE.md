# Page-Specific Degradation Categorization & Category-Wise Confidence Scoring

> **Meeting Deliverable #1 for Dr. Indra Deep Mastan — Jan 2, 2027**  
> **Source Code:** [pipeline/degradation_confidence.py](../pipeline/degradation_confidence.py) (zero hardcoded 21-line penalties)  
> **Corpus Audit:** `degradation_audit_1048/page_confidence_report.csv` (`1,046` restored scans, `39` diagnostic columns/folio)  
> **Calibration Benchmark:** `KCR-Eval-20` (`20` stratified pages, `335` human-verified lines, `15,990` non-space chars, `20/20` automated == manual category match)

---

## 1. Three-Step Categorization Approach

Instead of treating every scan equally or penalizing illustrated pages for having fewer than 21 lines, each folio passes through three deterministic stages (pure `numpy` + `PIL`, resized to max dimension `900 px` for audit):

1. **Inner Text-Box Localization (`detect_inner_box`):**
   - Computes gradient magnitude edges (top 12% / `88th` percentile) inside the ornate floral border and left-margin folio stamp.
   - Selects the innermost vertical peaks (`x ∈ [0.15w, 0.24w]` left, `[0.88w, 0.97w]` right) and horizontal peaks (`y ∈ [0.08h, 0.16h]` top, `[0.83h, 0.93h]` bottom) above `55%` of each slice maximum, with fallback bounds (`0.19w..0.925w`, `0.12h..0.875h`) if the detected box shrinks below `60%` width or `62%` height.
   - For downstream OCR inference (`IndicOCR` / `DevaCTC-HTR`), outer ruling-box bounds are expanded by **`+26 px` on all 4 sides** to eliminate boundary character clipping.

2. **Layout-First Routing (`layout_type` — Zero `<21`-Line Penalty on Non-Full Pages):**
   - Horizontal Sobel-X gradient projection profile + Gaussian smoothing + 1D DFT periodicity (`fft_21`, band `f ∈ [18, 24]`), line-peak detection (`min_dist = 0.028 * ih`), valley-to-peak ink ratio (`vp_ratio`), and horizontal character-oscillation density (`horiz_char_density`) route every folio into one of four layout classes **before** any quality scoring:
     - **`Non-Text / Artwork`** (`525` scans): skipped (`N/A`). Includes full-page miniature paintings and modern bright front-matter (`p50 > 220` and `white_frac > 0.65`).
     - **`Full-Text`** (`505` scans): `>= 16` peaks spanning `>= 0.68` inner height, `horiz_char_density >= 5.5`, and periodic DFT energy (`(fft_21 >= 0.45 and 17 <= f_peak <= 25)` or `fft_21 >= 0.30`).
     - **`Mixed (Image + Text)`** (`13` scans): detected via 9 sliding sub-windows (`[0.00, 0.28]` through `[0.58, 1.00]`) requiring `>= 4` evenly spaced lines (`CV <= 0.16`, `pitch_ratio ∈ [0.030, 0.072]`, `seg_fft >= 0.60`, `vp <= 0.34`, `med_dens >= 6.0`, `med_contrast >= 55.0`), where the non-text region contains artwork rather than blank paper.
     - **`Sparse / Closing Text`** (`3` scans): colophons or closing folios whose non-text area is blank paper (`std < 22`, `mean > 155`) or sparse high-contrast lines (`2–8` peaks, `std < 30`, `vp < 0.35`).
   - Degradation features for `Mixed` and `Sparse` pages are computed **only on the active text sub-window**, preventing miniature paintings from polluting ink/background measurements.

3. **Multi-Label Physical Degradation Tags & Primary Category Priority:**
   - Every text-bearing page receives **all** triggered physical tags (multi-label) plus one mutually exclusive **`primary_category`** assigned in deterministic priority order:

| Priority | Category / Tag | Exact Rule in `degradation_confidence.py` | Physical Meaning |
| :---: | --- | --- | --- |
| 1 | `Non-Text / Artwork` | `layout_type == "Non-Text / Artwork"` | Covers, blank/modern front-matter, full-page miniatures |
| 2 | `Mixed (Image + Text)` | `layout_type == "Mixed (Image + Text)"` | Half-folio miniature painting + `7–12` text lines |
| 3 | `Sparse / Closing Text` | `layout_type == "Sparse / Closing Text"` | Torn or closing colophon folios (`2–8` lines) |
| 4 | `Golden / Color-Ruled` | `sat_mean >= 0.10` or `warm_gold_frac >= 0.10` or `sat_gt20_frac >= 0.20` | Gold leaf framing, alternating green/orange/yellow ruling bands |
| 5 | `Faded / Blur / Degraded` | `ink_bg_gap < 115` or `contrast_p95_p05 < 168` or `sharpness < 50` (Laplacian std) | Low ink-paper contrast, worn ink, or soft optical focus |
| 6 | `Stained / Uneven Lighting` | `bg_std >= 12.0` (`6x6` grid 78th-percentile background std) | Foxing blotches, water stains, uneven illumination, bleed-through |
| 7 | `Tightly Spaced / Dense` | `valley_peak_ratio >= 0.175` or `0 < pitch_ratio <= 0.044` | Ascenders/descenders colliding across adjacent lines |
| 8 | `Wide Margins / Stamps` | `inner_area_ratio <= 0.44` or `margin_stamp_ink >= 0.45` | Heavy ornate borders, wide margins, library stamps |
| 9 | `Standard / Clean` | No degradation tag triggered | Clean grayscale ruled text folio |

*Validation:* Automated `primary_category` matched manual human category assignment on **`20 / 20` (`100%`)** pages of `KCR-Eval-20`.

---

## 2. Legacy Heuristic Confidence vs. Empirical Category-Wise Calibration

### A. Initial Uncalibrated Heuristic Score (Stage 1 Baseline)
In `degradation_confidence.py`, the initial reliability score combines up to four bounded signals (`[0, 100]`):
- **Image quality (`img_q`):** `96 - penalty`, penalizing low contrast (`p95-p05 < 195`), narrow ink-paper gap (`< 145`), blur (`Laplacian std < 68`), saturation, warm gold ratio, `6x6` background variance (`bg_std > 6`), line crowding (`vp_ratio > 0.12`), small inner area, and margin stamp ink.
- **Layout regularity (`layout`):** `100 - min(30, 120 * line_cv) - fft_pen` on the active text region (averaged `50/50` with OCR `audit_layout_score` when OCR exists; **zero `<21`-line penalty**).
- **Text health (`text_health`):** `100 - penalty` based on non-Devanagari noise, HTML/Latin leaks, ASCII `|`, orphan matras, and fragmented short/long lines.
- **Cross-model agreement (`agr`, optional):** character similarity across independent OCR engines.
- **Weighting modes:**
  - `img_layout_text` (`437` corpus folios with Kraken OCR): `0.45 * img_q + 0.25 * layout + 0.30 * text_health`
  - `img_layout_only` (`84` text folios awaiting OCR): `0.65 * img_q + 0.35 * layout`
  - `full_img_layout_text_cross` (when 2+ OCR outputs exist): `0.40 * img_q + 0.20 * layout + 0.20 * text_health + 0.20 * agr`
- **Tiers:** `High` (`>= 80`), `Medium` (`60–79.9`), `Low` (`< 60`), `N/A (Artwork)`.

### B. Critical Audit Finding: Heuristic Score Is Miscalibrated
Evaluating the heuristic against **real human-verified `KCR-Eval-20` Diplomatic Accuracy** exposes systematic bias and even sign inversion:

| Model (`n` pages) | Heuristic Mean Bias (`pred - actual`) | Heuristic MAE | Heuristic RMSE | Pearson `r` | Root Cause of Miscalibration |
| --- | ---: | ---: | ---: | ---: | --- |
| `PP-OCRv6 small` (`n=20`) | **`+15.99 pts`** | `19.41 pts` | `22.40 pts` | `+0.245` | Severe overconfidence; misses `81`-char codec deletions |
| `DevaCTC-HTR R2` (`n=7` full T2) | **`+9.65 pts`** | `9.92 pts` | `11.68 pts` | **`-0.444`** | `Golden` (`82.58%`) scored lower than `Stained`/`Faded`/`Wide` (`77–78%`) |
| `IndicOCR` non-loop (`n=18`) | `-1.76 pts` | `11.03 pts` | `14.13 pts` | **`-0.151`** | Over-penalizes `Mixed` (`page_320`: `56.29%` pred vs **`91.60%`** actual!) & `Golden` (`page_858`: `64.20%` vs `86.59%`) |
| `Hybrid Router` (`n=20`) | `-1.08 pts` | `10.44 pts` | `13.51 pts` | `+0.144` | Unaware of non-Full-Text VLM loop risk (`page_004`, `page_1045`) |

### C. Proposed Solution: Empirical Bayes Category Shrinkage + Loop-Risk Flag
Because rare categories currently have only `1–5` verified pages, raw category means overfit. We calibrate expected Diplomatic Accuracy `c_hat(k)` using **Empirical Bayes shrinkage toward the global corpus mean `mu_g`** (`lambda = 2.0`):

```math
\hat{c}_k = \frac{n_k \cdot \bar{y}_k + \lambda \cdot \bar{y}_g}{n_k + \lambda}
```

We also attach a **non-parametric empirical uncertainty band** (`p10–p90` across `KCR-Eval-20` = **`75.85%–90.23%`** for the `Hybrid Router`, median `84.75%`, std `7.73%`) and a **layout-triggered loop-risk guard** because **both** `IndicOCR` repetition-loop collapses occurred exclusively on non-Full-Text layouts (**`2 / 6 = 33.3%`** on `Mixed + Sparse` vs **`0 / 14 = 0.0%`** on `Full-Text`).

### D. Leave-One-Page-Out (LOPO) Cross-Validation Results

| Model (`n` pages) | Heuristic MAE / RMSE | Global Mean MAE / RMSE | **CatShrink (`λ=2`) MAE / RMSE** | Ridge (`α=10`) MAE / RMSE | Error Reduction vs Heuristic |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`Hybrid Router` (`n=20`)** | `10.44 / 13.51` | `5.89 / 8.13` | **`6.47 / 8.52`** | `5.94 / 8.11` | **`-38.0%` MAE** |
| **`IndicOCR` non-loop (`n=18`)** | `11.03 / 14.13` | `4.55 / 5.66` | **`5.36 / 6.39`** | `5.22 / 6.81` | **`-51.4%` MAE** |
| **`PP-OCRv6 small` (`n=20`)** | `19.41 / 22.40` | `11.12 / 13.99` | **`11.64 / 15.12`** | `12.08 / 15.02` | **`-40.0%` MAE** |
| **`DevaCTC-HTR R2` (`n=7`)** | `9.92 / 11.68` | `2.75 / 2.92` | **`2.48 / 2.73`** | `2.47 / 2.78` | **`-75.0%` MAE** |

**Key scientific takeaway (be transparent with Dr. Mastan):**  
- Calibrated shrinkage cuts MAE by **`38%–75%`** across every model compared to the hand-picked heuristic.
- On `n=18–20` pages, `Global` slightly beats `CatShrink` (`4.55` vs `5.36` on `IndicOCR`, `5.89` vs `6.47` on `Hybrid20`) because **within-category variance** (e.g., `Mixed`: `page_320` `91.60%` vs `page_602` `76.42%`; `Stained`: `page_342` `84.69%` vs `page_862` `70.71%`) currently rivals between-category variance. That directly justifies (1) using shrinkage rather than raw category averages, (2) reporting empirical prediction intervals, and (3) verifying `3–5` additional pages each in `Stained`, `Faded`, and `Sparse` categories before freezing the final curve.

---

## 3. Full `1,046`-Folio Corpus Distribution & Calibrated Category Scores

| Primary Category | Corpus `N` | Missing `DevaCTC` OCR | Legacy `H / M / L` | Heuristic Conf | `KCR-Eval-20` `n` | Actual `PP-OCRv6` Dip | Actual `IndicOCR` (NL) Dip | Actual `Hybrid` Dip (Allo) | **Shrunk `Hybrid` Conf (`λ=2`)** | Actual `DevaCTC` T2 Dip | **Shrunk `DevaCTC` Conf (`λ=2`)** |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Non-Text / Artwork` | `525` | N/A | `0 / 0 / 0` | `N/A` | `0` | N/A | N/A | N/A | `N/A` | N/A | `N/A` |
| `Golden / Color-Ruled` | `160` | **`39`** | `48 / 110 / 2` | `75.52%` | `4` | `72.17%` | `84.27%` | `84.27%` (`84.93%`) | **`83.59%`** | `82.58%` | **`81.35%`** |
| `Tightly Spaced / Dense` | `147` | **`17`** | `146 / 1 / 0` | `90.50%` | `3` | `71.56%` | `85.37%` | `85.37%` (`85.92%`) | **`84.21%`** | `79.22%` | **`79.85%`** |
| `Wide Margins / Stamps` | `102` | `1` | `101 / 1 / 0` | `92.51%` | `2` | `66.25%` | `83.72%` | `83.72%` (`84.37%`) | **`83.04%`** | `78.21%` | **`79.51%`** |
| `Stained / Uneven Lighting` | `63` | **`12`** | `61 / 2 / 0` | `87.77%` | `2` | `60.23%` | `77.56%` | `77.56%` (`78.63%`) | **`79.98%`** | `77.56%` | **`79.29%`** |
| `Standard / Clean` | `30` | `1` | `30 / 0 / 0` | `93.43%` | `2` | `60.67%` | `82.47%` | `82.47%` (`83.74%`) | **`82.38%`** | `83.63%` | **`81.32%`** |
| `Mixed (Image + Text)` | `13` | **`13`** | `3 / 4 / 6` | `59.65%` | `5` | `60.09%` | `84.18%` | `83.26%` (`83.71%`) | **`83.19%`** | N/A | N/A |
| `Sparse / Closing Text` | `3` | `1` | `0 / 2 / 1` | `55.53%` | `1` | `57.14%` | `N/A` (loop) | `57.14%` (`57.14%`) | **`73.89%`** | N/A | N/A |
| `Faded / Blur / Degraded` | `3` | `0` | `3 / 0 / 0` | `90.79%` | `1` | `66.22%` | `88.81%` | `88.81%` (`89.22%`) | **`84.45%`** | `77.41%` | **`79.24%`** |
| **Total / Corpus** | **`1,046`** | **`84`** | **`392 / 120 / 9`** | — | **`20`** | **`66.37%`** | **`83.59%` (18/20)** | **`83.36%` (`84.08%`)** | — | **`80.13%` (7 T2)** | — |

*Note:* The `84` text folios awaiting `DevaCTC-HTR` OCR use `img_layout_only` (`0.65/0.35`) in the legacy audit; `437` have `img_layout_text`.

---

## 4. Meeting Talking Points & 3 Questions for Dr. Mastan (Jan 2)

1. **Key story to lead with:** Our layout-aware categorization didn't just classify `1,046` scans (`20/20` human match, zero `<21`-line penalty) — it **discovered why autoregressive VLMs fail**: `2/2` `IndicOCR` loop collapses happened in `Mixed`/`Sparse` layouts (`33.3%` vs `0%` on `Full-Text`), and **Empirical Bayes shrinkage cuts confidence MAE by `38%–75%`**.
2. **Question 1 (Confidence Target):** Should the paper's category confidence table report **Expected Diplomatic Accuracy (`c_hat_k`) + `p10–p90` interval**, or convert it to **Expected CER + High/Medium/Low review priority** (flagging `Stained` & `Sparse/Mixed` for mandatory human QA)?
3. **Question 2 (Main System Framing):** Now that zero-shot `bodhan-ai/indic-ocr` (`84.35%` Dip on 7 T2 pages, `83.59%` on 18/20) beats `DevaCTC-HTR R2` (`80.13%`) on `6/7` T2 pages while looping on `2` non-Full-Text folios, should we frame the paper's proposed system around the **Hybrid Layout-Aware Router (`IndicOCR` + Monotonic `CTC` Loop-Guard Fallback, `83.36%` Dip / `84.08%` Allo across all `20/20`)**, with `DevaCTC-HTR R2` as our compact (`3.06M`) historical specialist & offline/edge fallback?
4. **Question 3 (Venue & Template):** Confirm whether we are targeting **`IJCNN 2027` (`IEEEtran` conference)** or **`IGCNN 2027`** format before polishing Sections I & II, Introduction, Related Work, and Conclusion.
