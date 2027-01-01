# KCR-Eval-20 Multi-OCR Benchmark & Quality Audit

- **Snapshot:** `snapshot_20270101_1141_IST` (`2027-01-01 11:45 IST`)
- **Verified Lines:** `335` (`15,990` non-space chars, `20/20` pages across all `7` Kandas & `8` categories)
- **Other Lines:** `5` `uncertain` (all on `page_1045`, torn colophon), `2` `excluded` (`page_320`, `page_862`)

## 1. Overall Model Comparison (Available Local Outputs)

| Model | Scope | Units / Lines | Ref Chars | Raw Acc | Diplomatic Acc (CER) | Allograph Acc | No-Nukta + Allo Acc |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **DevaCTC-HTR R2 (matched lines)** | Tier-2 (`7` full pgs, excl. `page_1045`) | 147 lines | 6,990 | 80.13% | **80.13% (19.87%)** | **83.95%** | **84.09%** |
| **DevaCTC-HTR R2 (full page)** | Tier-2 (`8` pgs, incl. `page_1045`) | 8 pages | 7,067 | 76.40% | **79.30% (20.70%)** | **83.08%** | **83.25%** |
| **DevaCTC-HTR R2 + Viterbi** | Tier-2 (`8` pgs, readable output) | 8 pages | 7,067 | 79.30% | **79.30% (20.70%)** | **83.08%** | **83.25%** |
| **PP-OCRv6 small (line crop, zero-shot)** | All `20` pages | 335 lines | 15,990 | 66.37% | **66.37% (33.63%)** | **66.62%** | **66.68%** |
| **PP-OCRv6 small (line crop, zero-shot)** | Tier-1 Strictly Unseen (`12` pgs) | 186 lines | 8,923 | — | **63.82% (36.18%)** | **64.00%** | — |
| **PP-OCRv6 small (line crop, zero-shot)** | Tier-2 In-Corpus (`8` pgs) | 149 lines | 7,067 | — | **69.58% (30.42%)** | **69.93%** | — |
| **Surya Random-50 (full page)** | Tier-1 overlap (`page_904`, `page_916`) | 2 pages | 1,971 | 55.10% | **55.10% (44.90%)** | **55.30%** | **55.52%** |

*Notes:*
- `DevaCTC-HTR R2` beats `PP-OCRv6 small` by **+10.55 pts Diplomatic / +14.02 pts Allograph** on Tier-2 matched lines (`80.13% / 83.95%` vs `69.58% / 69.93%`).
- `U+094D`-safe Viterbi word segmentation preserves **100% of characters** (`79.30% → 79.30%`, zero loss).
- `।।` vs `॥` danda mismatch accounts for **+2.90 pts** raw penalty on `DevaCTC-HTR R2` full pages (`76.40% → 79.30%`).
- **Pending OCR runs on `KCR-Eval-20`:** `DevaCTC-HTR R2` on the `12` Tier-1 unseen pages, `bodhan-ai/indic-ocr`, `Surya OCR 2.5` GGUF, `Qwen2.5-VL-3B`, `Tesseract 5 (hin+san)`, and `Mitra-Sanskrit-OCR-HTR`.

## 2. Per-Page Breakdown

| Page | Member | Split | Kanda | Category | Lines | Chars | PP-OCRv6 Dip (Allo) | DevaCTC R2 Dip (Allo) | Surya-50 Dip |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `page_896` | M1 | T1 | Uttarakanda | Standard / Clean | 21 | 1,028 | 48.25% (48.35%) | — | — |
| `page_858` | M1 | T1 | Lankakanda | Golden / Color-Ruled | 21 | 910 | 77.47% (77.58%) | — | — |
| `page_502` | M1 | T2 | Ayodhyakanda | Faded / Blur / Degraded | 21 | 974 | 66.22% (66.74%) | 77.41% (82.96%) | — |
| `page_004` | M1 | T1 | Balakanda | Mixed (Image + Text) | 7 | 414 | 79.71% (79.71%) | — | — |
| `page_894` | M1 | T1 | Uttarakanda | Mixed (Image + Text) | 11 | 478 | 48.54% (48.74%) | — | — |
| `page_898` | M2 | T1 | Uttarakanda | Wide Margins / Stamps | 21 | 993 | 68.18% (68.18%) | — | — |
| `page_880` | M2 | T1 | Lankakanda | Golden / Color-Ruled | 21 | 1,007 | 71.70% (71.90%) | — | — |
| `page_016` | M2 | T2 | Balakanda | Standard / Clean | 21 | 1,014 | 73.27% (73.47%) | **83.63% (88.07%)** | — |
| `page_320` | M2 | T1 | Ayodhyakanda | Mixed (Image + Text) | 7 | 357 | 53.22% (53.22%) | — | — |
| `page_1045` | M2 | T2 | Uttarakanda | Sparse / Closing Text | 2 | 77 | 57.14% (57.14%) | 2.60% (2.60%) | — |
| `page_904` | M3 | T1 | Uttarakanda | Tightly Spaced / Dense | 21 | 1,096 | 64.23% (64.42%) | — | 58.21% |
| `page_862` | M3 | T1 | Lankakanda | Stained / Uneven Light | 21 | 1,007 | 49.06% (49.35%) | — | — |
| `page_342` | M3 | T2 | Ayodhyakanda | Stained / Uneven Light | 21 | 967 | 71.87% (71.98%) | 77.66% (80.87%) | — |
| `page_602` | M3 | T1 | Aranyakanda | Mixed (Image + Text) | 7 | 369 | 30.89% (30.89%) | — | — |
| `page_680` | M3 | T2 | Kishkindhakanda | Wide Margins / Stamps | 21 | 1,170 | 64.62% (64.87%) | 78.21% (80.94%) | — |
| `page_916` | M4 | T1 | Uttarakanda | Tightly Spaced / Dense | 21 | 875 | 78.97% (79.54%) | — | 51.20% |
| `page_636` | M4 | T2 | Aranyakanda | Tightly Spaced / Dense | 21 | 948 | 73.21% (73.95%) | 79.22% (83.12%) | — |
| `page_020` | M4 | T2 | Balakanda | Golden / Color-Ruled | 21 | 994 | 68.41% (68.91%) | **83.40% (87.22%)** | — |
| `page_695` | M4 | T1 | Sundarakanda | Mixed (Image + Text) | 7 | 389 | **87.40% (87.66%)** | — | — |
| `page_732` | M4 | T2 | Sundarakanda | Golden / Color-Ruled | 21 | 923 | 71.51% (71.72%) | 81.69% (84.94%) | — |

## 3. By Degradation Category

| Category | PP-OCRv6 Dip (Allo) | DevaCTC-HTR R2 Dip (Allo) |
| --- | ---: | ---: |
| Standard / Clean | 60.68% (60.82%) | **83.63% (88.07%)** |
| Golden / Color-Ruled | 72.17% (72.43%) | **82.58% (86.12%)** |
| Tightly Spaced / Dense | 71.57% (72.05%) | **79.22% (83.12%)** |
| Wide Margins / Stamps | 66.25% (66.39%) | **78.21% (80.94%)** |
| Stained / Uneven Lighting | 60.23% (60.44%) | **77.66% (80.87%)** |
| Faded / Blur / Degraded | 66.22% (66.74%) | **77.41% (82.96%)** |
| Mixed (Image + Text) | 60.09% (60.19%) | — *(not yet run)* |
| Sparse / Closing Text | 57.14% (57.14%) | 2.60% (2.60%) |

## 4. Annotator Quality Audit

| Member | Verified | Unchanged vs PP-OCRv6 | Unchanged vs DevaCTC | Avg Sec/Line | Lines `<5s` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `M1` (Dakshan) | 80 | 0 (0.0%) | 0 | 4.4s* | 60* |
| `M2` (Vishagan) | 72 | 0 (0.0%) | 0 | 54.8s | 0 |
| `M3` (Medwin) | 91 | 0 (0.0%) | 0 | 93.2s | 0 |
| `M4` (Pranav) | 91 | 1 (1.1%) | 0 | 91.0s | 1 |
| `M5` (Uma Mam) | 1 | 0 (0.0%) | 0 | 306.2s | 0 |

*\*`M1`'s 60 lines `<5s` were restored pre-verified vision drafts reloaded during the Neon Postgres migration.*
