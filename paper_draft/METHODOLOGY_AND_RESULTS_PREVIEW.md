# First Draft Preview: Methodology & Experimental Results

> **Meeting Deliverable #2 for Dr. Indra Deep Mastan — Jan 2, 2027**  
> **LaTeX Source:** [methodology_and_results.tex](methodology_and_results.tex) (`IEEEtran` conference format)  
> **Scope:** Strictly **Methodology** (future Sec. III) + **Experimental Results** (future Sec. IV). Abstract, Introduction, Related Work, Discussion, and Conclusion intentionally deferred per Dr. Mastan's instructions.

---

## I. Methodology *(Future Section III)*

### A. Manuscript Corpus & Preprocessing
- ***Kanchana Chitra Ramayana*** (Banaras, 1796–1814; AIIS 1977; MEAP/MAP Bengaluru): **`1,046` restored scans** (`1,048` archive total, `~1700x2200 px`, all 7 *Kandas*).
- **Inner-frame localization:** `88th`-percentile gradient magnitude edge map, innermost horizontal/vertical peaks (`>55%` slice max) inside calibrated border search bands, fallback if `<60%` width or `<62%` height.
- **OCR padding:** **`+26 px` margin on all 4 sides** outside the ruling box for page-level recognition; **LAB-CLAHE** (`clipLimit=2.0`, `8x8`) + adaptive valley-snapped line slicer (`+16%` vertical, `+18 px` horizontal replicate padding) — **zero fixed `21`-line cap or penalty**.

### B. Layout-First Degradation Categorization
- Routes scans **before** quality scoring using horizontal Sobel-X FFT periodicity (`F_21`, band `18..24`), valley-to-peak ink ratio (`v_p`), peak count, pitch ratio, and horizontal character-oscillation density (`d_horiz`):
  - **`Non-Text / Artwork` (`525`):** miniatures, blank/modern front-matter (skipped).
  - **`Full-Text` (`505`):** `>=16` peaks, span `>=68%`, `d_horiz >= 5.5`, periodic energy `F_21 >= 0.30` (or `>=0.45` with `f* ∈ [17,25]`).
  - **`Mixed (Image + Text)` (`13`):** 9 sliding vertical sub-windows (`>=4` regular lines, `CV <= 0.16`, `pitch_ratio ∈ [0.030,0.072]`, `seg_fft >= 0.60`, `v_p <= 0.34`, `d_horiz >= 6.0`, contrast `>=55`).
  - **`Sparse / Closing Text` (`3`):** blank non-text area (`std < 22, mean > 155`) or sparse high-contrast lines (`2–8` peaks).
- Multi-label degradation tags (evaluated on the active text sub-window only) map via deterministic priority into 9 `primary_category` buckets (`Golden/Color-Ruled`, `Faded/Blur`, `Stained/Uneven`, `Tightly Spaced`, `Wide Margins/Stamps`, `Standard/Clean`, plus the 3 layout classes above).

### C. Category-Wise Confidence Scoring & Empirical Calibration
- Initial three-signal heuristic: `0.45 img_q + 0.25 layout + 0.30 text_health` (`0.65 / 0.35` if OCR pending; tiers `High >= 80`, `Medium 60–79.9`, `Low < 60`).
- Replaced with **Empirical Bayes category shrinkage** toward the global mean (`lambda = 2.0`): `c_hat_k = (n_k * y_bar_k + lambda * y_bar_g) / (n_k + lambda)`, paired with `p10–p90` empirical intervals and layout-conditioned loop-risk flagging.

### D. Multi-Engine Recognition & Hybrid Loop-Guard Routing
1. **`DevaCTC-HTR R2` (Compact Specialist):** Fine-tuned Kraken 7.2 `ppocrv6` small (`LCNetV4 + LightSVTR + CTC`, `~3.06M` recog. params, no BiLSTM in recognition; BiLSTM only in `BLLA` `1.26M` segmenter), trained via 2-round canonical auto-alignment (`741` R1 → `6,502` R2 lines), `437` folios transcribed.
2. **Hybrid Loop-Guard Router (`IndicOCR` + Monotonic `CTC` Fallback):** Native `bfloat16` zero-shot `bodhan-ai/indic-ocr` on `+26 px` RGB crops (`U+2581` → ASCII space), guarded by output-length and repetition detection that automatically falls back to monotonic CTC (`PP-OCRv6 small`; `DevaCTC-HTR R2` pluggable) upon loop collapse.

### E. Diplomatic Post-Processing & Synthetic Paleographic Aging
- `postprocess_ocr.py`: Unicode `NFC` + `U+2581` cleanup + HTML/Latin removal + duplicate-matra collapse + verse double-danda repair (`।। → ॥`) + optional Banaras scribe rules (`ब→व, ख→ष`) + **halant-safe (`U+094D`) Viterbi word segmentation** (zero character loss).
- Synthetic `L0–L3` aging generator (`NotoSansDevanagari + libraqm0`) with exact labels.

---

## II. Experimental Results *(Future Section IV)*

### A. `KCR-Eval-20` Benchmark & Metrics
- **`20` stratified pages, `335` verified lines, `15,990` non-space chars** across all `7` *Kandas* and `8` text categories (`5` uncertain on torn `page_1045`, `2` excluded).
- `12` **Tier-1 Strictly Unseen** pages (`186` lines, `8,923` chars) + `8` **Tier-2 In-Corpus** pages (`149` lines, `7,067` chars; `7` full `21`-line = `6,990` chars).
- **`99.7%` (`334/335`) genuinely edited** by 5 team annotators (`M1..M5`), **`20/20` (`100%`)** automated == manual category match.
- Three strictly separated metrics: **Diplomatic Acc**, **Scribe-Post Acc**, and **Allograph-Tolerant Acc** (`ब≡व, ष≡ख, श≡स, ँ≡ं`).

### B. Main `L4` Benchmark & Head-to-Head Results
- **Winner across ALL `20/20` pages:** **Hybrid Router (`IndicOCR` + `PP-OCRv6` fallback)** = **`83.36%` Dip (`16.64%` CER) / `84.08%` Allo** (`+34.59 pts` over unguarded `IndicOCR` `48.77%`, `+16.99 pts` over `PP-OCRv6` `66.37%`).
- **`IndicOCR` non-loop (`18/20`, `15,499` ch):** **`83.59%` Dip | `84.09%` Scribe-Post | `84.33%` Allo** (`11/12` T1 unseen: `82.96%` Dip; `page_320` `91.60%`, `page_695` `90.75%`, `page_916` `90.17%`).
- **Loop-collapse discovery:** `2/6` (`33.3%`) on `Mixed+Sparse` (`page_004` `-737.2%`, `page_1045` `-2733.77%`) vs **`0/14` (`0.0%`)** on `Full-Text`.
- **`IndicOCR` vs `DevaCTC-HTR R2` (`7` full T2, `6,990` ch):** **`IndicOCR` wins `6/7` (`84.35%` vs `80.13%`, `+4.22 pts` pooled; `+11.40 pts` on Faded `page_502`, `+7.03 pts` on Stained `page_342`; `DevaCTC-R2` wins `page_732` `81.69%` vs `80.39%`)**.
- **Other baselines (`20/20` raw):** `Tesseract 5` `26.56%`, `Mitra-Sanskrit` `14.85%` (`14/20` empty `eos_token_id` bug; `61.48%` pooled on `5` normal non-empty pgs), `Qwen2.5-VL-Sanskrit` `14.23%`, `Gemma-3-4B-Sanskrit` `-6.44%`.

### C. Confidence Calibration (LOPO CV)
- Heuristic score is miscalibrated (`DevaCTC-R2` `r = -0.444`, `IndicOCR` NL `r = -0.151`, `PP-OCRv6` `bias = +15.99`).
- **Empirical Bayes shrinkage (`λ=2`) cuts MAE by `38%–75%`:** `Hybrid20` `10.44 → 6.47`, `IndicNL18` `11.03 → 5.36`, `PP-OCRv6` `19.41 → 11.64`, `DevaCTC-R2` `9.92 → 2.48`. Full table & shrunk category scores in [DEGRADATION_CATEGORIZATION_AND_CONFIDENCE.md](DEGRADATION_CATEGORIZATION_AND_CONFIDENCE.md).

### D. Error Anatomy, Post-Processing & Synthetic Aging
- **Exact disjoint `DevaCTC-R2` waterfall (`147` T2 lines, `6,990` ch):** `80.13%` → `+4.91` BLLA edge clip (`343/684 = 50.1%` of dels vs `13.6%` padded `PP-OCRv6`) → `+2.53` non-edge danda → `+2.85` `व↔ब` → `+0.73` `ष↔ख/श↔स/ँ↔ं` = **`91.14%` fixable ceiling** (`8.86%` residual true errors).
- **Banaras scribe counts (`335` verified lines):** `व=707` vs `ब=18`, `ष=187` vs `ख=4`, `॥=710` vs `।=22`, `व़=10`.
- **Post-processing (`postprocess_ocr.py`, `8` T2 pgs, `7,067` ch):** `76.40%` raw → **`79.02%` diplomatic (`+2.62`)** → **`82.60%` scribe-aligned (`+6.20`)**; Viterbi spacing `79.30% → 79.30%` (`0.00%` loss).
- **Synthetic `L0–L3` (`page_010`):** `Qwen2.5-VL-3B` `96.09% → 86.72% → 75.39% → 8.98%`; `IndicOCR` `100.00%` (`L0–L2`) → `2675.39%` CER loop collapse (`L3`).

### E. Pending Experiments
1. `DevaCTC-HTR R2` padded-crop inference on `12` Tier-1 unseen pages & `84` missing corpus folios.
2. `Mitra-Sanskrit-OCR-HTR` re-run via `vLLM` (fixed `eos_token_id`).
3. Extra verified pages in `Stained`, `Faded`, and `Sparse` categories for tighter confidence bounds.
