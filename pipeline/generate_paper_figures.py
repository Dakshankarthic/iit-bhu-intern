import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ANALYSIS_DIR = ROOT / "kcr_eval_20_backups" / "analysis"
PAGE_DIAG_PATH = ANALYSIS_DIR / "page_diagnosis.json"
FULL_CAT_DIR = ANALYSIS_DIR / "full_1046_by_category"
OUT_DIR = ROOT / "paper_figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.9,
    "legend.frameon": True,
    "legend.facecolor": "#ffffff",
    "legend.edgecolor": "#cbd5e1",
    "legend.fontsize": 8.0,
    "figure.facecolor": "#ffffff",
    "savefig.facecolor": "#ffffff",
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BLUE = "#1d4ed8"
TEAL = "#0f766e"
SKY = "#0284c7"
AMBER = "#d97706"
RED = "#dc2626"
SLATE = "#64748b"
LIGHT_SLATE = "#cbd5e1"
PURPLE = "#6d28d9"


def save_both(fig, stem):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def make_fig1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), gridspec_kw={"width_ratios": [1.05, 1.0]})

    labels_a = [
        "DevaCTC-HTR R2\n(7 T2 pgs, matched lines)",
        "DevaCTC-HTR R2\n(8 T2 pgs, incl. p1045)",
        "DevaCTC-HTR R2 + Viterbi\n(8 T2 pgs, readable)",
        "PP-OCRv6 small\n(8 T2 pgs, zero-shot)",
        "PP-OCRv6 small\n(All 20 pgs, 335 lines)",
        "PP-OCRv6 small\n(12 T1 unseen pgs)",
        "Surya Random-50\n(2 T1 overlap pgs)",
    ]
    dip_a = [80.13, 79.30, 79.30, 69.58, 66.37, 63.82, 55.10]
    allo_a = [83.95, 83.08, 83.08, 69.93, 66.62, 64.00, 55.30]
    y = np.arange(len(labels_a))[::-1]
    h = 0.36

    b1 = ax1.barh(y + h / 2, dip_a, height=h, color=BLUE, label="Diplomatic Acc (%)")
    b2 = ax1.barh(y - h / 2, allo_a, height=h, color=TEAL, alpha=0.9, label="Allograph-Tolerant Acc (%)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels_a, fontsize=8.3)
    ax1.set_xlim(0, 102)
    ax1.set_xlabel("Character Accuracy (%)")
    ax1.set_title("(a) KCR-Eval-20 Human-Verified GT (15,990 chars)")
    ax1.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.45)
    ax1.set_axisbelow(True)
    for bar, v in zip(b1, dip_a):
        ax1.text(v + 1.0, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=7.2, color="#0f172a", fontweight="bold")
    for bar, v in zip(b2, allo_a):
        ax1.text(v + 1.0, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=7.2, color="#115e59")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.8)

    labels_b = [
        "DevaCTC-HTR R2\n(Kraken 7.2 ppocrv6)",
        "IndicOCR Raw*\n(bodhan-ai/indic-ocr)",
        "IndicOCR Cropped*\n(inner-frame crop)",
        "Surya OCR 2.5\n(GGUF, zero-shot)",
        "Surya FT Unseen\n(3-pg pooled, 84-crop FT)",
        "Qwen2.5-VL-3B\n(inner-frame crop)",
        "Qwen2.5-VL-3B\n(raw page)",
    ]
    vals_b = [83.21, 80.46, 79.53, 73.07, 62.80, 27.68, 7.28]
    colors_b = [BLUE, PURPLE, "#8b5cf6", AMBER, "#f59e0b", SLATE, "#94a3b8"]
    y2 = np.arange(len(labels_b))[::-1]
    bars_b = ax2.barh(y2, vals_b, height=0.60, color=colors_b)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(labels_b, fontsize=8.3)
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Mean Character Accuracy (%)")
    ax2.set_title("(b) Legacy 4-Page Anchor (84 lines, 4,143 chars)")
    ax2.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.45)
    ax2.set_axisbelow(True)
    for bar, v in zip(bars_b, vals_b):
        ax2.text(v + 1.0, bar.get_y() + bar.get_height() / 2, f"{v:.2f}%", va="center", fontsize=7.6, color="#0f172a", fontweight="bold")
    ax2.text(0.02, -0.17, "*Pending U+2581 space normalization re-score on manuscript pages.", transform=ax2.transAxes, fontsize=7.2, color="#64748b", style="italic")

    fig.suptitle("Figure 1. OCR Accuracy Comparison on Kanchana Chitra Ramayana Benchmarks", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_both(fig, "fig1_model_comparison")


def make_fig2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), gridspec_kw={"width_ratios": [1.18, 0.95]})

    cats = [
        "Standard / Clean",
        "Golden / Color-Ruled",
        "Tightly Spaced / Dense",
        "Wide Margins / Stamps",
        "Stained / Uneven Light",
        "Faded / Blur / Degraded",
        "Mixed (Image + Text)",
        "Sparse / Closing Text",
    ]
    dc_dip = [83.63, 82.58, 79.22, 78.21, 77.66, 77.41, np.nan, 2.60]
    dc_allo = [88.07, 86.12, 83.12, 80.94, 80.87, 82.96, np.nan, 2.60]
    pp_dip = [60.68, 72.17, 71.57, 66.25, 60.23, 66.22, 60.09, 57.14]

    x = np.arange(len(cats))
    w = 0.27
    ax1.bar(x - w, [0 if np.isnan(v) else v for v in dc_dip], width=w, color=BLUE, label="DevaCTC-HTR R2 (Dip)")
    ax1.bar(x, [0 if np.isnan(v) else v for v in dc_allo], width=w, color=TEAL, label="DevaCTC-HTR R2 (Allo)")
    ax1.bar(x + w, pp_dip, width=w, color=AMBER, label="PP-OCRv6 small (Dip)")

    for i, (vd, va, vp) in enumerate(zip(dc_dip, dc_allo, pp_dip)):
        if np.isnan(vd):
            ax1.text(i - w * 0.5, 4, "Not\nrun", ha="center", va="bottom", fontsize=6.2, color="#64748b", style="italic")
        else:
            ax1.text(i - w, vd + 1.2, f"{vd:.0f}", ha="center", va="bottom", fontsize=6.5, color=BLUE, fontweight="bold")
            ax1.text(i, va + 1.2, f"{va:.0f}", ha="center", va="bottom", fontsize=6.5, color=TEAL, fontweight="bold")
        ax1.text(i + w, vp + 1.2, f"{vp:.0f}", ha="center", va="bottom", fontsize=6.5, color="#92400e")

    ax1.set_xticks(x)
    ax1.set_xticklabels([
        "Standard\nClean", "Golden /\nColor", "Tightly\nSpaced", "Wide\nMargins",
        "Stained /\nUneven", "Faded /\nBlur", "Mixed\n(Img+Txt)", "Sparse\nColophon"
    ], fontsize=8.0)
    ax1.set_ylim(0, 110)
    ax1.set_ylabel("Character Accuracy (%)")
    ax1.set_title("(a) KCR-Eval-20 Accuracy by Degradation Category")
    ax1.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.45)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper right", fontsize=7.8)

    full_order = [
        ("Non-Text / Artwork", "non_text___artwork.csv"),
        ("Golden / Color-Ruled", "golden___color_ruled.csv"),
        ("Tightly Spaced / Dense", "tightly_spaced___dense.csv"),
        ("Wide Margins / Stamps", "wide_margins___stamps.csv"),
        ("Stained / Uneven Light", "stained___uneven_lighting.csv"),
        ("Standard / Clean", "standard___clean.csv"),
        ("Mixed (Image + Text)", "mixed__image___text.csv"),
        ("Sparse / Closing Text", "sparse___closing_text.csv"),
        ("Faded / Blur / Degraded", "faded___blur___degraded.csv"),
    ]
    names_f, have_ocr, miss_ocr, art_cnt = [], [], [], []
    for label, fname in full_order:
        with (FULL_CAT_DIR / fname).open("r", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        names_f.append(label)
        if label == "Non-Text / Artwork":
            have_ocr.append(0)
            miss_ocr.append(0)
            art_cnt.append(len(rows))
        else:
            ho = sum(1 for r in rows if r.get("ocr_lines") not in ("", None, "0"))
            have_ocr.append(ho)
            miss_ocr.append(len(rows) - ho)
            art_cnt.append(0)

    y2 = np.arange(len(names_f))[::-1]
    ax2.barh(y2, have_ocr, height=0.62, color=BLUE, label="Have DevaCTC OCR (437)")
    ax2.barh(y2, miss_ocr, left=have_ocr, height=0.62, color=RED, label="Missing OCR (84)")
    ax2.barh(y2, art_cnt, height=0.62, color="#94a3b8", label="Skipped Artwork (525)")

    for i, (ho, mo, ar) in enumerate(zip(have_ocr, miss_ocr, art_cnt)):
        tot = ho + mo + ar
        extra = f" ({mo} missing)" if mo > 0 else ""
        ax2.text(tot + 8, y2[i], f"{tot}{extra}", va="center", fontsize=7.4, color="#0f172a")

    ax2.set_yticks(y2)
    ax2.set_yticklabels(names_f, fontsize=8.0)
    ax2.set_xlim(0, 640)
    ax2.set_xlabel("Number of Manuscript Folios (Total = 1,046)")
    ax2.set_title("(b) Full 1,046-Folio Corpus Coverage by Category")
    ax2.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.45)
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower right")

    fig.suptitle("Figure 2. Category-Wise Accuracy and Full-Corpus Coverage Audit", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_both(fig, "fig2_category_and_corpus")


def make_fig3():
    page_diag = json.loads(PAGE_DIAG_PATH.read_text(encoding="utf-8"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.9), gridspec_kw={"width_ratios": [1.12, 1.0]})

    stages = [
        "Current\nDevaCTC\nR2",
        "+BLLA\nEdge\nPadding",
        "+Non-edge\nDanda\nNorm",
        "+va / ba\nAllograph\nLabels",
        "+ssa/kha,\nsha/sa,\ncandra",
        "Fixable\nCeiling\n(Disjoint)",
    ]
    starts = [0.0, 80.13, 85.04, 87.57, 90.41, 0.0]
    heights = [80.13, 4.91, 2.53, 2.85, 0.73, 91.14]
    colors = [BLUE, RED, AMBER, TEAL, SKY, "#047857"]

    xs = np.arange(len(stages))
    for i in range(len(stages)):
        ax1.bar(xs[i], heights[i], bottom=starts[i], width=0.62, color=colors[i], edgecolor="#1e293b", linewidth=0.6)
        if i in (0, 5):
            ax1.text(xs[i], heights[i] + 1.0, f"{heights[i]:.2f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0f172a")
        else:
            ax1.text(xs[i], starts[i] + heights[i] + 0.9, f"+{heights[i]:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=colors[i])
        if i < 4:
            top = starts[i] + heights[i]
            ax1.plot([xs[i] + 0.31, xs[i + 1] - 0.31], [top, top], color="#64748b", linestyle=":", linewidth=0.9)
    ax1.axhline(91.14, color="#047857", linestyle="--", linewidth=0.9, alpha=0.5)
    ax1.annotate("Residual true errors:\n8.86% (619 edits)", xy=(5, 91.14), xytext=(3.1, 96.3), fontsize=7.3, color="#334155",
                 bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f1f5f9", "edgecolor": "#cbd5e1"})
    ax1.set_xticks(xs)
    ax1.set_xticklabels(stages, fontsize=7.8)
    ax1.set_ylim(65, 101.5)
    ax1.set_ylabel("Diplomatic Character Accuracy (%)")
    ax1.set_title("(a) DevaCTC-R2 Exact Disjoint Waterfall (147 T2 lines)")
    ax1.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.45)
    ax1.set_axisbelow(True)

    pp_x = np.array([d["pred_conf"] for d in page_diag if d["pred_conf"] is not None])
    pp_y = np.array([d["pp_acc"] for d in page_diag if d["pred_conf"] is not None])
    dc_pts = [(d["pred_conf"], d["dc_acc"], d["page"]) for d in page_diag if d["pred_conf"] is not None and d["dc_acc"] is not None]
    dc_x = np.array([p[0] for p in dc_pts])
    dc_y = np.array([p[1] for p in dc_pts])

    r_pp = float(np.corrcoef(pp_x, pp_y)[0, 1])
    r_dc = float(np.corrcoef(dc_x, dc_y)[0, 1])

    ax2.plot([30, 100], [30, 100], color="#94a3b8", linestyle="--", linewidth=1.1, label="Ideal calibration (y = x)")
    ax2.scatter(pp_x, pp_y, s=46, color=AMBER, alpha=0.88, edgecolor="#78350f", linewidth=0.5, label=f"PP-OCRv6 (n=20, r={r_pp:+.3f})")
    ax2.scatter(dc_x, dc_y, s=62, marker="s", color=BLUE, alpha=0.95, edgecolor="#1e3a8a", linewidth=0.6, label=f"DevaCTC-R2 (n=7, r={r_dc:+.3f})")

    m_pp, b_pp = np.polyfit(pp_x, pp_y, 1)
    xs_pp = np.linspace(pp_x.min(), pp_x.max(), 40)
    ax2.plot(xs_pp, m_pp * xs_pp + b_pp, color=AMBER, linewidth=1.4, alpha=0.85)

    m_dc, b_dc = np.polyfit(dc_x, dc_y, 1)
    xs_dc = np.linspace(dc_x.min(), dc_x.max(), 40)
    ax2.plot(xs_dc, m_dc * xs_dc + b_dc, color=BLUE, linewidth=1.6, alpha=0.9)

    offsets = {
        "page_016": (-0.6, 2.3),
        "page_020": (0.7, 2.1),
        "page_732": (-3.5, -3.5),
        "page_636": (0.4, 2.3),
        "page_680": (-0.2, -3.6),
        "page_342": (-2.4, -3.8),
        "page_502": (-3.7, -3.6),
    }
    for cx, cy, pg in dc_pts:
        dx, dy = offsets.get(pg, (0.6, 1.4))
        ax2.annotate(
            pg.replace("page_", "p"),
            xy=(cx, cy),
            xytext=(cx + dx, cy + dy),
            fontsize=6.8,
            color="#1e3a8a",
            fontweight="bold",
            arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.6},
        )

    ax2.set_xlim(50, 99)
    ax2.set_ylim(25, 100)
    ax2.set_xlabel("Un-calibrated Heuristic Confidence (%)")
    ax2.set_ylabel("Measured Human-GT Accuracy (%)")
    ax2.set_title("(b) Heuristic Confidence vs. Real Accuracy (Calibration Gap)")
    ax2.grid(True, linestyle="--", linewidth=0.5, alpha=0.45)
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower left", fontsize=7.6)

    fig.suptitle("Figure 3. Disjoint Error Decomposition and Confidence Calibration Audit", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_both(fig, "fig3_error_waterfall_and_calibration")


def make_fig4():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), gridspec_kw={"width_ratios": [1.1, 1.0]})

    cats_e = [
        "Tightly Spaced\n/ Dense",
        "Standard\n/ Clean",
        "Golden /\nColor-Ruled",
        "Faded / Blur\n/ Degraded",
        "Wide Margins\n/ Stamps",
        "Stained /\nUneven Light",
    ]
    edge_dc = [63.4, 59.7, 57.7, 46.6, 46.2, 35.4]
    y = np.arange(len(cats_e))[::-1]
    bars = ax1.barh(y, edge_dc, height=0.58, color=RED, alpha=0.88, label="DevaCTC-R2 (unpadded BLLA)")
    ax1.axvline(13.6, color=TEAL, linestyle="--", linewidth=1.8, label="PP-OCRv6 padded crops (13.6% global)")
    ax1.axvline(50.1, color="#1e293b", linestyle=":", linewidth=1.3, label="DevaCTC-R2 global avg (50.1%, 343/684)")
    for bar, v in zip(bars, edge_dc):
        ax1.text(v + 1.1, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.0, fontweight="bold", color="#7f1d1d")
    ax1.set_yticks(y)
    ax1.set_yticklabels(cats_e, fontsize=8.4)
    ax1.set_xlim(0, 76)
    ax1.set_xlabel("Share of All Deletions at Line Edges (%)")
    ax1.set_title("(a) BLLA Horizontal Edge-Clipping by Category")
    ax1.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.45)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=1, fontsize=7.5)

    levels = ["L0\nClean", "L1\nMild", "L2\nModerate", "L3\nSevere"]
    xl = np.arange(len(levels))
    qwen_acc = [96.09, 86.72, 75.39, 8.98]
    indic_acc = [100.00, 100.00, 100.00, 0.00]
    ax2.plot(xl, indic_acc, marker="s", markersize=7, linewidth=2.2, color=PURPLE, label="IndicOCR (U+2581 cleaned)")
    ax2.plot(xl, qwen_acc, marker="o", markersize=7, linewidth=2.2, color=AMBER, label="Qwen2.5-VL-3B-Instruct")
    for i, (qv, iv) in enumerate(zip(qwen_acc, indic_acc)):
        if i < 3:
            ax2.text(i, qv - 6.8, f"{qv:.1f}%", ha="center", fontsize=7.7, color="#92400e", fontweight="bold")
            ax2.text(i, iv + 2.4, f"{iv:.0f}%", ha="center", fontsize=7.7, color=PURPLE, fontweight="bold")
        else:
            ax2.text(i, qv + 4.8, f"{qv:.1f}%", ha="center", fontsize=7.7, color="#92400e", fontweight="bold")
            ax2.annotate(
                "Loop collapse\n(CER 2675%)",
                xy=(3.0, 0.5),
                xytext=(2.18, 22.0),
                ha="center",
                fontsize=7.2,
                color=PURPLE,
                fontweight="bold",
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f5f3ff", "edgecolor": PURPLE, "lw": 0.7},
                arrowprops={"arrowstyle": "->", "color": PURPLE, "lw": 0.9},
            )

    ax2.set_xticks(xl)
    ax2.set_xticklabels(levels, fontsize=8.8)
    ax2.set_ylim(-2, 112)
    ax2.set_ylabel("Character Accuracy (%) [clipped at 0%]")
    ax2.set_title("(b) Synthetic Paleographic Aging Curve (L0-L3, 5 lines)")
    ax2.grid(True, linestyle="--", linewidth=0.5, alpha=0.45)
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower left", fontsize=7.8)

    fig.suptitle("Figure 4. Edge-Clipping Mechanism and Synthetic Degradation Robustness", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_both(fig, "fig4_edge_clipping_and_synthetic")


def main():
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("GENERATED_FIGURES_IN=", str(OUT_DIR))
    for p in sorted(OUT_DIR.glob("fig*")):
        print(f"  {p.name} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
