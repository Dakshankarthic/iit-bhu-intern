# Degradation-Category Confidence Audit

- Image-analyzed pages: `15`
- Text/layout-only corpus pages (no local scan): `425`

## 1. Category-Wise Confidence (Image-Analyzed Pages)

| Primary Category | Pages | High | Med | Low | N/A | Mean Confidence | Mean Img Quality | Mean Layout | Mean Text Health | Measured GT Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard / Clean | 5 | 5 | 0 | 0 | 0 | 90.73% | 93.16 | 91.89 | 98.37 | 82.40% |
| Golden / Color-Ruled | 4 | 1 | 3 | 0 | 0 | 78.63% | 67.22 | 87.12 | 96.06 | 81.16% |
| Non-Text / Artwork | 3 | 0 | 0 | 0 | 3 | N/A | N/A | N/A | N/A | N/A |
| Wide Margins / Stamps | 2 | 2 | 0 | 0 | 0 | 92.05% | 91.19 | 88.73 | 99.47 | 84.52% |
| Tightly Spaced / Dense | 1 | 1 | 0 | 0 | 0 | 87.58% | 88.47 | 90.49 | 100.00 | 84.77% |

## 2. Corpus Text & Layout Audit (No Local Scans Yet)

| Group | Pages | High | Med | Low | Mean Confidence | Mean Layout | Mean Text Health |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Line-Split / Flagged (Text-Only) | 274 | 176 | 97 | 1 | 80.18% | 88.01 | 93.65 |
| 21-Line Clean (Text-Only) | 147 | 147 | 0 | 0 | 87.50% | 100.00 | 98.97 |
| Outlier Line Count (Text-Only) | 3 | 0 | 0 | 3 | 44.72% | 26.17 | 70.98 |
| Sparse / Closing Text (Text-Only) | 1 | 0 | 0 | 1 | 51.92% | 70.00 | 50.00 |

## 3. Synthetic Degradation Calibration (L0-L3)

| Sample | Predicted Image Quality | Actual Qwen2.5-VL-3B Char Acc | Sharpness | Ink-BG Gap | Warm Gold | BG Std |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| degrad_level_0_clean.png | 95.66% | 96.09% | 51.39 | 221.25 | 0.00 | 0.00 |
| degrad_level_1_mild.png | 74.12% | 86.72% | 33.23 | 144.53 | 0.06 | 2.53 |
| degrad_level_2_moderate.png | 40.37% | 75.39% | 26.39 | 105.60 | 0.58 | 7.57 |
| degrad_level_3_severe.png | 17.32% | 8.98% | 25.38 | 121.41 | 1.00 | 11.27 |

## 4. Checked Ground-Truth Calibration (84 Lines)

| Page | Primary Category | Predicted Confidence | Tier | DevaCTC Char Acc | Surya 2.5 Char Acc | Cross-Model Agreement |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| page_010 | Standard / Clean | 89.28% | High | 82.40% | 72.60% | 66.83% |
| page_012 | Golden / Color-Ruled | 75.54% | Medium | 81.16% | 71.04% | 66.79% |
| page_022 | Wide Margins / Stamps | 90.60% | High | 84.52% | 77.99% | 72.83% |
| page_024 | Tightly Spaced / Dense | 87.58% | High | 84.77% | 70.64% | 65.73% |

