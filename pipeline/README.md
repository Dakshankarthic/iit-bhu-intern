# Kanchana Chitra Ramayana — OCR & Synthetic Degradation Pipeline

Scripts designed for Google Colab / Kaggle T4 GPU (or any Python 3.10+ environment with OpenCV/PyTorch):

## 1. Deterministic Inner-Frame Crop & Padded 21-Line Slicer
Fixes Surya's raw-page border hallucinations and Kraken BLLA's `270/437` line-count errors and edge clipping:
```bash
python preprocess_21lines.py --input-dir ./raw_pages --output-dir ./sliced_21lines
```

## 2. Synthetic Manuscript Degradation (Zero Human-Expert Labeling)
Progressively corrupts clean, OCR-readable Devanagari images (Levels 0–3: faded ink, Gaussian blur, foxing stains, bleed-through, uneven lighting, colored ruling bands):
```bash
python synthetic_degradation.py --input-dir ./clean_images --labels-json ./labels.json --output-dir ./synthetic_bench
```

## 3. IndicOCR SOTA Benchmark (`bodhan-ai/indic-ocr`)
Benchmarks `bodhan-ai/indic-ocr` on Colab T4 across cropped manuscript pages and synthetic degradation Levels 0–3:
```bash
pip install -q torch transformers accelerate pillow opencv-python-headless
python run_indicocr_sota_benchmark.py --manifest ./synthetic_bench/degradation_manifest.jsonl --out-csv ./indicocr_results.csv
```

## 4. OCR-Only Readability Formatter
Normalizes Unicode NFC, cleans HTML/Latin artifacts, formats danda/verse punctuation, optionally segments words from a lexicon, and outputs quality flags:
```bash
python make_readable_output.py --input-dir ./kraken_raw --output-dir ./readable_pages --lexicon-files ./ref_spaced.txt
```
