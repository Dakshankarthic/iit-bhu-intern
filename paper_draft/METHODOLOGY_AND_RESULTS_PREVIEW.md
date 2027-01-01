# First Draft Preview: Methodology & Experimental Results (Pure `DevaCTC-HTR`)

> **Meeting Deliverable #2 for Dr. Indra Deep Mastan — Jan 2, 2027**  
> **LaTeX Source:** [methodology_and_results.tex](methodology_and_results.tex) (`IEEEtran` conference format)  
> **Scope:** Strictly **Methodology** (future Sec. III) + **Experimental Results** (future Sec. IV). Abstract, Introduction, Related Work, Discussion, and Conclusion intentionally deferred per Dr. Mastan's instructions.

---

## I. Methodology *(Future Section III)*

### A. Manuscript Corpus & Preprocessing
- ***Kanchana Chitra Ramayana*** (Banaras, 1796–1814; AIIS 1977; MEAP/MAP Bengaluru): **`1,046` restored scans** (`1,048` archive total, `~1700x2200 px`, all 7 *Kandas*).
- **Inner-frame localization:** `88th`-percentile gradient magnitude edge map, innermost horizontal/vertical peaks (`>55%` slice max), fallback if `<60%` width or `<62%` height.
- **OCR padding:** **`+26 px` margin** on page crops; **LAB-CLAHE** (`clipLimit=2.0`, `8x8`) + adaptive valley-snapped line slicer (`+16%` vertical, `+18 px` horizontal replicate padding) — **zero fixed `21`-line cap or penalty**.

### B. Layout-First Degradation Categorization
- Routes scans **before** quality scoring using Sobel-X FFT (`F_21`, band `18..24`), valley-to-peak ink ratio (`v_p`), peak count, pitch ratio, and horizontal character-oscillation density (`d_horiz`):
  - **`Non-Text / Artwork` (`525`)**, **`Full-Text` (`505`)**, **`Mixed (Image + Text)` (`13`)**, **`Sparse / Closing Text` (`3`)**.
- Multi-label degradation tags (evaluated on active text sub-window only) map via deterministic priority into 9 `primary_category` buckets (**`20/20 = 100%`** match vs. manual human labels).

### C. Category-Wise Confidence Scoring & Empirical Calibration
- Legacy heuristic: `0.45 img_q + 0.25 layout + 0.30 text_health` (`0.65 / 0.35` if OCR pending; tiers `High >= 80`, `Medium 60–79.9`, `Low < 60`).
- Calibrated via **Empirical Bayes category shrinkage** (`lambda = 2.0`): `c_hat_k = (n_k * y_bar_k + lambda * y_bar_g) / (n_k + lambda)`.

### D. Proposed Architecture: Pure `DevaCTC-HTR` (`4.32M` Total)
1. **Line Extraction (`BLLA`, `1,261,605` params):** `(3, 1800, W)` → CNN+GroupNorm (`64→128→256`) + bidirectional 2D LSTMs (`Lbx`/`Lby`) → `(5, H/4, W/4)` heatmaps. Replaced at clipping sites by adaptive padded valley slicing (`+18 px` X / `+16%` Y).
2. **`LCNetV4` Backbone (`2,718,703` params, `89.0%`):** `(3, 96, W)` → `conv1` stem `(48, 48, W/2) → (96, 24, W/4)` → `blocks2..5` (depthwise `3x3` + pointwise `1x1` + SE) → `(384, 3, W/4)`.
3. **`EncoderWithLightSVTR` Neck (`327,723` params, `10.7%`):** `(120, W/4)` → `1x7` depthwise conv (thin matras) → `2x` LightSVTR self-attention blocks.
4. **Monotonic `CTC` Head (`9,922` params, `0.3%`):** `(W/4, 120) → (W/4, 82+)` (`--resize union`). Training-only `NRTR` decoder (`~9.7M`) dropped at inference. Trained via 2-round canonical auto-alignment (`741` R1 → `6,502` R2 lines; `437` folios).

### E. Diplomatic Post-Processing & Synthetic Aging
- `postprocess_ocr.py`: Unicode `NFC` + HTML/Latin removal + duplicate-matra collapse + verse double-danda repair (`।। → ॥`) + optional Banaras scribe rules (`ब→व, ख→ष`) + **halant-safe (`U+094D`) Viterbi DP** (`0.00%` character loss).
- Synthetic `L0–L3` aging generator (`NotoSansDevanagari + libraqm0`) + random margin jitter for Round-3 data augmentation.

---

## II. Experimental Results *(Future Section IV)*

### A. `KCR-Eval-20` Benchmark & SOTA Table (`20` Pages, `335` Lines, `15,990` Chars)
- **`99.7%` (`334/335`) genuinely edited** by 5 team annotators (`M1..M5`); `12` Tier-1 unseen (`8,923` ch) + `8` Tier-2 (`7,067` ch; `7` full `21`-line = `6,990` ch).
- **Ours — `DevaCTC-HTR R2` (`3.06M`, `0` loops):** **`80.13%` Dip → `83.75%` Scribe-Post / `83.95%` Allo** (`7` T2 matched lines); **`76.40%` raw → `79.02%` Dip → `82.60%` Scribe-Post** (`8` T2 full pgs, `7,067` ch).
- **External Baselines (`20/20` raw unless noted):** `PP-OCRv6 small` zero-shot `66.37%` | `Surya Random-50` `55.10%` (`2` T1 pgs) | `bodhan-ai/indic-ocr` **`48.77%`** (`83.59%` on `18/20` non-loop; loops on `page_004` `-737.2%` & `page_1045` `-2733.8%`) | `Tesseract 5` `26.56%` | `Mitra-Sanskrit` `14.85%` (`14/20` empty `eos_token_id` bug; `61.48%` on `5` non-empty) | `Qwen2.5-VL-Sanskrit` `14.23%` | `Gemma-3-4B-Sanskrit` `-6.44%`.

### B. Confidence Calibration (LOPO CV)
- Legacy heuristic miscalibrated (`DevaCTC-R2`: `r = -0.444`; `PP-OCRv6`: `bias = +15.99`).
- **Empirical Bayes shrinkage (`λ=2`) cuts MAE by `40%–75%`:** **`DevaCTC-R2` `9.92 → 2.48 pts` (`-75.0%`)**, `PP-OCRv6` `19.41 → 11.64 pts` (`-40.0%`), `IndicOCR NL` `11.03 → 5.36 pts` (`-51.4%`).

### C. Unpadded `R2` vs. Padded Layout + `R3` CER Progression (`147` T2 Lines, `6,990` Chars)
- **Unpadded `BLLA` + `R2` (measured):** `19.87%` CER (`80.13%` Acc, `1,389` edits).
- **Unpadded + `postprocess_ocr.py`:** `16.25%` CER (`83.75%` Acc, `1,136` edits).
- **Padded crop only (`+18 px` X / `+16%` Y, preprocessing):** `~14.96%` CER (`~85.04%` Acc; `343/684 = 50.1%` edge deletions eliminated vs `13.6%` padded `PP-OCRv6`).
- **Padded + `R3` (diplomatic labels `−6.10%` + `L1–L2` synthetic aging & margin jitter):** **`<= 8.86%` CER (`>= 91.14%` Acc, `<= 619` residual errors)**.
- **Banaras scribe counts (`335` verified lines):** `व=707` vs `ब=18` (`97.5%`), `ष=187` vs `ख=4` (`97.9%`), `॥=710` vs `।=22`, `व़=10`.
- **Synthetic `L0–L3` (`page_010`):** `Qwen2.5-VL-3B` `96.09% → 86.72% → 75.39% → 8.98%`; external `IndicOCR` `100.00%` (`L0–L2`) → `2675.39%` CER loop collapse (`L3`).

### D. Pending Experiments
1. `DevaCTC-HTR R2` padded-crop inference on `12` Tier-1 unseen pages & `84` missing corpus folios.
2. Round-3 (`R3`) diplomatic fine-tuning (`+18 px` X / `+16%` Y + `L1–L2` synthetic aging + margin jitter).
3. `Mitra-Sanskrit-OCR-HTR` re-run via `vLLM` (fixed `eos_token_id`) + extra GT pages in `Stained`, `Faded`, and `Sparse`.
