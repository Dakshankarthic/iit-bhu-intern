#!/usr/bin/env python3
"""Colab T4 benchmark: Bodhan/AI4Bharat IndicOCR SOTA vs. Kraken vs. Surya.

Uses `bodhan-ai/indic-ocr` (`IndicOCR.from_pretrained` two-stage pipeline:
IndicDocLayout + IndicBlockOCR), with an optional ungated VLM fallback
(`Qwen/Qwen2.5-VL-3B-Instruct`) if HF gated access is not yet enabled.

Run on Google Colab T4 GPU:
  huggingface-cli login
  pip install -q torch transformers accelerate pillow huggingface_hub opencv-python-headless
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import torch
from huggingface_hub import login, snapshot_download
from PIL import Image


def edit_distance(seq_a, seq_b) -> int:
    m, n = len(seq_a), len(seq_b)
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        ca = seq_a[i - 1]
        for j in range(1, n + 1):
            cost = 0 if ca == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[n]


def compute_metrics(pred: str, ref: str) -> Dict[str, float]:
    pred_clean = re.sub(r"\s+", " ", pred).strip()
    ref_clean = re.sub(r"\s+", " ", ref).strip()
    pred_ns = re.sub(r"\s+", "", pred)
    ref_ns = re.sub(r"\s+", "", ref)

    cer_ns = edit_distance(pred_ns, ref_ns) / max(1, len(ref_ns))
    cer_ws = edit_distance(pred_clean, ref_clean) / max(1, len(ref_clean))
    pred_words = pred_clean.split()
    ref_words = ref_clean.split()
    wer = edit_distance(pred_words, ref_words) / max(1, len(ref_words))
    return {
        "cer_no_space": round(cer_ns * 100, 2),
        "char_acc_no_space": round((1.0 - cer_ns) * 100, 2),
        "cer_with_space": round(cer_ws * 100, 2),
        "wer": round(wer * 100, 2),
    }


class IndicOCRRunner:
    """Loads `bodhan-ai/indic-ocr` (or ungated Qwen2.5-VL-3B fallback)."""

    def __init__(self, model_id: str = "bodhan-ai/indic-ocr", hf_token: str | None = None) -> None:
        if hf_token:
            login(token=hf_token)

        self.backend = "indic-ocr"
        if model_id == "bodhan-ai/indic-ocr":
            repo = snapshot_download("bodhan-ai/indic-ocr")
            install_sh = Path(repo) / "install.sh"
            if install_sh.exists():
                subprocess.run(["bash", str(install_sh)], cwd=repo, check=False)
            sys.path.insert(0, repo)
            from indic_ocr import IndicOCR

            self.parser = IndicOCR.from_pretrained(repo)
        else:
            try:
                from transformers import AutoModelForImageTextToText as AutoVLM, AutoProcessor
            except ImportError:
                from transformers import AutoModelForVision2Seq as AutoVLM, AutoProcessor

            self.backend = "vlm"
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if self.device == "cuda" else 0.0
            is_a100 = vram_gb >= 32.0
            if model_id == "auto":
                model_id = "Qwen/Qwen3-VL-8B-Instruct" if is_a100 else "Qwen/Qwen2.5-VL-3B-Instruct"
            dtype = (torch.bfloat16 if is_a100 else torch.float16) if self.device == "cuda" else torch.float32
            max_px = (1280 * 28 * 28) if is_a100 else (640 * 28 * 28)
            self.default_max_side = 1600 if is_a100 else 1024
            self.processor = AutoProcessor.from_pretrained(
                model_id, trust_remote_code=True, min_pixels=128 * 28 * 28, max_pixels=max_px
            )
            try:
                self.model = AutoVLM.from_pretrained(model_id, dtype=dtype, trust_remote_code=True).to(self.device)
            except TypeError:
                self.model = AutoVLM.from_pretrained(model_id, torch_dtype=dtype, trust_remote_code=True).to(self.device)
            self.model.eval()

    @torch.inference_mode()
    def transcribe_image(self, image_path: Path, prompt: str | None = None, max_side: int | None = None) -> str:
        if self.backend == "indic-ocr":
            page = self.parser.parse(str(image_path))
            if isinstance(page, dict):
                md = page.get("markdown")
                if not md and page.get("blocks"):
                    md = "\n".join(str(b.get("text", "")).strip() for b in page["blocks"] if b.get("text"))
                return (md or "").strip()
            return (getattr(page, "markdown", None) or "").strip()

        limit = max_side or self.default_max_side
        img = Image.open(image_path).convert("RGB")
        img.thumbnail((limit, limit), Image.Resampling.LANCZOS)
        instruction = prompt or (
            "Transcribe every Devanagari character and verse number visible in this "
            "manuscript image line by line. Keep exact Devanagari text."
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": instruction},
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to(self.device)
        out_ids = self.model.generate(**inputs, max_new_tokens=1536, do_sample=False)
        gen = out_ids[:, inputs["input_ids"].shape[1] :]
        return self.processor.batch_decode(gen, skip_special_tokens=True)[0].strip()


def benchmark_manifest(runner: IndicOCRRunner, manifest_jsonl: Path, out_csv: Path) -> None:
    rows: List[Dict[str, object]] = []
    with manifest_jsonl.open("r", encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]

    for item in items:
        img_path = Path(item["degraded_image"] if "degraded_image" in item else item["image"])
        gt = item.get("ground_truth", "")
        pred = runner.transcribe_image(img_path)
        metrics = compute_metrics(pred, gt) if gt else {}
        rows.append(
            {
                "image": str(img_path),
                "level": item.get("level", ""),
                "profile": item.get("profile", ""),
                **metrics,
                "prediction": pred,
            }
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with out_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    print(f"Saved {len(rows)} IndicOCR benchmark rows to {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark bodhan-ai/indic-ocr on manuscript and synthetic degradation data.")
    parser.add_argument("--manifest", type=Path, required=True, help="JSONL with {image/degraded_image, ground_truth}")
    parser.add_argument("--out-csv", type=Path, required=True, help="Output CSV path")
    parser.add_argument("--model-id", type=str, default="bodhan-ai/indic-ocr", help="bodhan-ai/indic-ocr or Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--hf-token", type=str, default=os.environ.get("HF_TOKEN"), help="Hugging Face token for gated indic-ocr")
    args = parser.parse_args()

    runner = IndicOCRRunner(args.model_id, hf_token=args.hf_token)
    benchmark_manifest(runner, args.manifest, args.out_csv)


if __name__ == "__main__":
    main()
