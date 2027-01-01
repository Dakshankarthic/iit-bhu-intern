# Category-Wise Split & Root-Cause Error Diagnosis (`1,046` Scans + `KCR-Eval-20`)

- **Generated:** `2027-01-01 14:21 IST`
- **Full Audit Source:** `degradation_audit_1048/page_confidence_report.csv` (`1,046` scans)
- **GT Source:** `snapshot_20270101_1141_IST` (`335` verified lines, `15,990` chars, `20/20` category match)

## 1. Full `1,046`-Folio Corpus Split

| Primary Category | Total Scans | Have DevaCTC OCR | Missing OCR | Mean Pred Conf | Real PP-OCRv6 Dip | Real DevaCTC R2 Dip (Allo) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Non-Text / Artwork | 525 | 0 | N/A | N/A | N/A | N/A |
| Golden / Color-Ruled | 160 | 121 | **39** | 75.5% | 72.17% | **82.58% (86.12%)** |
| Tightly Spaced / Dense | 147 | 130 | **17** | 90.5% | 71.57% | 79.22% (83.12%) |
| Wide Margins / Stamps | 102 | 101 | 1 | 92.5% | 66.25% | 78.21% (80.94%) |
| Stained / Uneven Lighting | 63 | 51 | **12** | 87.8% | 60.23% | 77.66% (80.87%) |
| Standard / Clean | 30 | 29 | 1 | 93.4% | 60.68% | **83.63% (88.07%)** |
| Mixed (Image + Text) | 13 | **0** | **13** | 59.6% | 60.09% | — *(not run)* |
| Sparse / Closing Text | 3 | 2 | 1 | 55.5% | 57.14% | 2.60% (2.60%) |
| Faded / Blur / Degraded | 3 | 3 | 0 | 90.8% | 66.22% | 77.41% (82.96%) |

*Total text-bearing folios missing `DevaCTC-HTR` OCR: **`84` pages** (`39` Golden, `17` Tightly Spaced, `13` Mixed, `12` Stained, `1` Wide Margin, `1` Standard, `1` Sparse).*

## 2. Biggest Root Causes Found

### A. `DevaCTC-HTR R2` (`147` Tier-2 lines, `6,990` chars — `80.13%` DipAcc / `1,389` edits)
1. **BLLA horizontal edge-clipping = `343 / 684` (`50.1%`) of ALL deletions (`4.91 pts` CER!)**
   - `Tightly Spaced`: **`63.4%`** of deletions at line edges
   - `Standard / Clean`: **`59.7%`**
   - `Golden / Color-Ruled`: **`57.7%`**
   - `Faded / Blur`: **`46.6%`**
   - `Wide Margins`: **`46.2%`**
   - `Stained`: **`35.4%`**
   - *Fix:* Pad line crops left/right (vs `PP-OCRv6` padded crops, which only had **`13.6%`** edge deletions!).
2. **3 orthographic/danda mismatches = `482` errors (`6.90 pts` CER!)**
   - `व → ब`: **`199`** substitutions (Awadhi scribe vs modernized auto-labels)
   - `॥ → ।` (`130`) + deleted `॥` (`107`) = **`237`** danda errors
   - `ष → ख`: **`46`** substitutions (historical allograph)
3. **Theoretical ceiling** if BLLA edge-padding + diplomatic orthography labels are fixed: **`~91.9%` DipAcc** (before even adding Round-3 retraining!).

### B. `PP-OCRv6 small` (`335` lines, `15,990` chars — `66.37%` DipAcc)
- Huge **deletion spikes** (`D = 2,823`, e.g., `page_896`: `393 D`, `page_862`: `353 D`, `page_602`: `221 D`, `page_894`: `205 D`) because its `81`-char Sanskrit codec lacks `ँ`, `।`, `॥`, `़` and skips unspaced chunks.
- Top substitutions: `ो→ी` (`133`), `॥→।` (`93`), `े→ि` (`80`), `ह→द` (`63`), `व→ल` (`57`), `॥→द` (`54`), `॥` deleted (`390`).

### C. Confidence Calibration Gap (For Dr. Mastan)
- Heuristic `confidence_score` vs `PP-OCRv6` (`n=20`): **`r = +0.245`**
- Heuristic `confidence_score` vs `DevaCTC-HTR R2` (`n=7`): **`r = -0.444`** (inverted because `Golden / Color-Ruled` scored `82.58%` despite lower `PredC ~82%`, while `Faded`/`Wide Margins`/`Stained` scored `77–78%` despite `PredC ~90–95%`!).
- **Action:** Replace heuristic formula with an empirically fitted category-wise model using `KCR-Eval-20` GT once `DevaCTC-HTR R2` runs on all `12` Tier-1 unseen pages.

## 3. Exported Category CSVs
- Full `1,046` corpus split: `full_1046_by_category/*.csv`
- Verified `KCR-Eval-20` GT split: `by_category/*.csv`
- Per-page diagnostic JSON: `page_diagnosis.json`
