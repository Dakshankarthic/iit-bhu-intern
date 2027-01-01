from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "paper_figures"


def add_box(ax, x, y, w, h, title, body, fc="#ffffff", ec="#334155", tc="#0f172a", bc="#334155", lw=1.3, title_fs=8.8, body_fs=6.8, radius=0.015, z=3, title_offset=0.22):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.004,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z,
    )
    ax.add_patch(patch)
    if body:
        ax.text(x + w / 2, y + h - title_offset * h, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=tc, zorder=z + 1)
        body_frac = 0.34 if "\n" in title else (0.41 if title_offset < 0.3 else 0.34)
        ax.text(x + w / 2, y + h * body_frac, body, ha="center", va="center", fontsize=body_fs, color=bc, linespacing=1.30, zorder=z + 1)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=tc, linespacing=1.28, zorder=z + 1)


def add_panel(ax, x, y, w, h, label, fc="#f8fafc", ec="#94a3b8", lc="#1e293b", lw=1.2, ls="--"):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.004,rounding_size=0.016",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=1,
    )
    ax.add_patch(patch)
    ax.text(x + 0.012, y + h - 0.012, label, ha="left", va="top", fontsize=7.8, fontweight="bold", color=lc, zorder=2)


def add_arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.3, rad=0.0, ls="-", label=None, lx=None, ly=None, lcolor="#475569", lfs=6.4):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=4,
    )
    ax.add_patch(arr)
    if label:
        tx = (x1 + x2) / 2 if lx is None else lx
        ty = (y1 + y2) / 2 if ly is None else ly
        ax.text(tx, ty, label, ha="center", va="center", fontsize=lfs, color=lcolor, fontweight="bold",
                bbox={"boxstyle": "round,pad=0.14", "facecolor": "#ffffff", "edgecolor": "none", "alpha": 0.92}, zorder=5)


def make_flowchart():
    fig = plt.figure(figsize=(14.4, 8.2), dpi=300)
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.98])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#ffffff")

    ax.text(0.5, 0.965, "DevaCTC-HTR: End-to-End Historical Devanagari OCR Architecture", ha="center", va="center", fontsize=14.2, fontweight="bold", color="#0f172a")
    ax.text(0.5, 0.932, "Kanchana Chitra Ramayana (1796-1814)  |  1,046 Restored Folios  |  Zero-Manual-Label Pipeline + KCR-Eval-20 Diplomatic Audit", ha="center", va="center", fontsize=8.8, color="#475569")

    add_box(
        ax, 0.02, 0.48, 0.125, 0.27,
        "Raw Scans",
        "1,046 Folios\n~1700 x 2200 px\n\nGold floral borders\nColor ruling lines\nMargin stamps\nFaded ink & stains\nScriptio continua\nDevanagari",
        fc="#fef3c7", ec="#b45309", tc="#78350f", bc="#78350f", lw=1.6, title_fs=9.4, body_fs=6.8, title_offset=0.15,
    )

    add_panel(ax, 0.17, 0.36, 0.245, 0.53, "STAGE 1: Layout Router & Preprocessing", fc="#eff6ff", ec="#3b82f6", lc="#1e3a8a")

    add_box(
        ax, 0.188, 0.745, 0.209, 0.095,
        "Inner-Frame Cropper",
        "Canny (50/150) border removal\n+ margin folio stamp masking\n(cuts Qwen2.5-VL CER by -20.4 pts)",
        fc="#dbeafe", ec="#2563eb", tc="#1e3a8a", bc="#1e3a8a", title_fs=8.2, body_fs=6.2, title_offset=0.25,
    )

    add_box(
        ax, 0.188, 0.625, 0.209, 0.09,
        "Sobel-X FFT Classifier",
        "Horizontal line periodicity (f in 19..23)\n+ sub-window & saturation checks\n(20/20 match vs. human categories)",
        fc="#dbeafe", ec="#2563eb", tc="#1e3a8a", bc="#1e3a8a", title_fs=8.2, body_fs=6.2, title_offset=0.25,
    )

    add_box(
        ax, 0.188, 0.515, 0.209, 0.075,
        "Mixed (13) & Sparse (3)",
        "Sub-window band detection\nZero <21-line unfair penalty",
        fc="#e0f2fe", ec="#0284c7", tc="#0c4a6e", bc="#0c4a6e", title_fs=7.9, body_fs=6.1, title_offset=0.29,
    )

    add_box(
        ax, 0.188, 0.388, 0.209, 0.098,
        "Full-Text Folios (505)",
        "LAB-CLAHE ruling equalization\n+ Padded 21-Line Valley Slicer\n(+14% vert / +12px horiz replicate)",
        fc="#bfdbfe", ec="#1d4ed8", tc="#1e3a8a", bc="#1e3a8a", title_fs=8.1, body_fs=6.2, title_offset=0.25,
    )

    add_box(
        ax, 0.445, 0.775, 0.195, 0.075,
        "Skip OCR: Artwork (525)",
        "Covers & full-page miniatures\nMarked N/A (50.2% of archive)",
        fc="#f1f5f9", ec="#64748b", tc="#334155", bc="#475569", title_fs=8.0, body_fs=6.2, title_offset=0.30,
    )

    add_panel(ax, 0.445, 0.36, 0.30, 0.39, "STAGE 2: DevaCTC-HTR R2 (Main Model)", fc="#ecfdf5", ec="#059669", lc="#064e3b")

    add_box(
        ax, 0.463, 0.642, 0.264, 0.068,
        "Line Segmenter: BLLA (1.26M, BiLSTM)",
        "Detects baselines & line polygons\n(legacy unpadded crops = 50.1% edge deletions)",
        fc="#d1fae5", ec="#059669", tc="#064e3b", bc="#065f46", title_fs=7.7, body_fs=5.9, title_offset=0.30,
    )

    add_box(
        ax, 0.463, 0.562, 0.264, 0.06,
        "Backbone: LCNetV4 (PP-OCRv6 small)",
        "Depthwise separable convs (1x1 + 3x3 DW)\nExtracts multi-scale Devanagari glyphs",
        fc="#a7f3d0", ec="#047857", tc="#064e3b", bc="#065f46", title_fs=7.7, body_fs=5.9, title_offset=0.32,
    )

    add_box(
        ax, 0.463, 0.482, 0.264, 0.06,
        "Encoder: LightSVTR (No BiLSTM)",
        "Global + local token mixing along line width\nCaptures ligatures, matras & dandas",
        fc="#a7f3d0", ec="#047857", tc="#064e3b", bc="#065f46", title_fs=7.7, body_fs=5.9, title_offset=0.32,
    )

    add_box(
        ax, 0.463, 0.386, 0.264, 0.075,
        "Decoder: CTC Head (~3.06M recog.)",
        "2-Round Auto-Alignment (6,502 lines / 395 pgs)\nMonotonic greedy/beam decode (zero loops)\nDip Acc: 80.13% | Allo Acc: 83.95% (T2, 7 pgs)",
        fc="#047857", ec="#064e3b", tc="#ffffff", bc="#ecfdf5", title_fs=7.8, body_fs=5.8, title_offset=0.25, lw=1.5,
    )

    add_panel(ax, 0.775, 0.36, 0.205, 0.53, "STAGE 4: Readability & Output", fc="#f5f3ff", ec="#7c3aed", lc="#4c1d95")

    add_box(
        ax, 0.793, 0.695, 0.169, 0.135,
        "Unicode NFC +\nViterbi Spacer",
        "Halant-safe (U+094D)\nsegments scriptio continua\ninto readable words\n\n0.00% char loss (79.30%)",
        fc="#ede9fe", ec="#7c3aed", tc="#4c1d95", bc="#4c1d95", title_fs=8.0, body_fs=6.0, title_offset=0.22,
    )

    add_box(
        ax, 0.793, 0.525, 0.169, 0.13,
        "Searchable Corpus",
        "437 OCR'd folios (.txt)\nCompiled Markdown book\nreadability_audit.json\nInteractive viewer.html",
        fc="#ddd6fe", ec="#6d28d9", tc="#4c1d95", bc="#4c1d95", title_fs=8.0, body_fs=6.1, title_offset=0.23,
    )

    add_box(
        ax, 0.793, 0.388, 0.169, 0.105,
        "Queued Next (84 pgs)",
        "39 Golden | 17 Dense\n13/13 Mixed | 12 Stained\n1 Wide | 1 Clean | 1 Sparse\n+ 12 T1 unseen eval",
        fc="#fee2e2", ec="#dc2626", tc="#7f1d1d", bc="#7f1d1d", title_fs=7.8, body_fs=6.0, title_offset=0.25,
    )

    add_panel(ax, 0.17, 0.06, 0.81, 0.25, "STAGE 3: Synthetic Aging, Multi-Signal Degradation Audit & Human-GT Calibration Loop", fc="#fffbeb", ec="#d97706", lc="#78350f")

    add_box(
        ax, 0.188, 0.095, 0.18, 0.165,
        "Synthetic Aging\n(L0 -> L3)",
        "Exact-label stress test:\nClean, Mild, Moderate, Severe\n\nIndicOCR: 100% (L0-L2),\nloop collapse L3 (CER 2675%)\nQwen2.5-VL: 96.1% -> 9.0%",
        fc="#fef3c7", ec="#d97706", tc="#78350f", bc="#78350f", title_fs=7.9, body_fs=6.0, title_offset=0.26,
    )

    add_box(
        ax, 0.388, 0.095, 0.185, 0.165,
        "39-Signal Category\nAudit (1,046 pgs)",
        "Contrast, ink gap, bg std,\nsharpness, gold frac, FFT,\nhoriz char density\n\n8 categories (20/20 match)\nHeuristic conf: r = -0.444!",
        fc="#fef3c7", ec="#d97706", tc="#78350f", bc="#78350f", title_fs=7.9, body_fs=6.0, title_offset=0.26,
    )

    add_box(
        ax, 0.593, 0.095, 0.18, 0.165,
        "KCR-Eval-20 GT\n(335 Lines)",
        "20 stratified folios\n7 Kandas, 8 categories\n15,990 non-space chars\n5 annotators (99.7% edited)\nVercel + Neon Postgres",
        fc="#fed7aa", ec="#c2410c", tc="#7c2d12", bc="#7c2d12", title_fs=7.9, body_fs=6.0, title_offset=0.26,
    )

    add_box(
        ax, 0.793, 0.095, 0.17, 0.165,
        "Error Waterfall &\nRound-3 Feedback",
        "80.13% current Dip Acc\n+4.91% BLLA padding\n+2.53% danda norm\n+2.85% va/ba | +0.73% allo\n= 91.14% disjoint ceiling",
        fc="#dcfce7", ec="#15803d", tc="#14532d", bc="#14532d", title_fs=7.9, body_fs=6.0, title_offset=0.26,
    )

    add_box(
        ax, 0.02, 0.095, 0.125, 0.165,
        "External Baselines",
        "PP-OCRv6 small: 66.4%\nSurya-50 (2pg): 55.1%\nAnchor (84L):\nIndicOCR: 80.5%*\nSurya 2.5: 73.1%\nQwen2.5-VL: 27.7%",
        fc="#f1f5f9", ec="#475569", tc="#0f172a", bc="#334155", title_fs=7.8, body_fs=5.9, title_offset=0.20,
    )

    add_arrow(ax, 0.145, 0.67, 0.188, 0.792, color="#b45309", lw=1.6)
    add_arrow(ax, 0.2925, 0.745, 0.2925, 0.715, color="#2563eb", lw=1.4)
    add_arrow(ax, 0.397, 0.685, 0.445, 0.805, color="#64748b", lw=1.4, label="525", lx=0.422, ly=0.758, lcolor="#475569")
    add_arrow(ax, 0.2925, 0.625, 0.2925, 0.59, color="#0284c7", lw=1.3)
    add_arrow(ax, 0.2925, 0.515, 0.2925, 0.486, color="#1d4ed8", lw=1.3)
    add_arrow(ax, 0.397, 0.553, 0.463, 0.662, color="#0284c7", lw=1.2, ls="--", label="16", lx=0.428, ly=0.618, lcolor="#0369a1")
    add_arrow(ax, 0.397, 0.437, 0.463, 0.660, color="#1d4ed8", lw=1.6, label="505", lx=0.428, ly=0.515, lcolor="#1e3a8a")

    add_arrow(ax, 0.595, 0.642, 0.595, 0.622, color="#059669", lw=1.4)
    add_arrow(ax, 0.595, 0.562, 0.595, 0.542, color="#059669", lw=1.4)
    add_arrow(ax, 0.595, 0.482, 0.595, 0.461, color="#059669", lw=1.4)

    ax.plot([0.727, 0.760, 0.760], [0.425, 0.425, 0.762], color="#7c3aed", linewidth=1.6, zorder=4)
    add_arrow(ax, 0.758, 0.762, 0.793, 0.762, color="#7c3aed", lw=1.6)
    add_arrow(ax, 0.8775, 0.695, 0.8775, 0.655, color="#6d28d9", lw=1.4)
    add_arrow(ax, 0.8775, 0.525, 0.8775, 0.493, color="#dc2626", lw=1.3, ls="--")

    add_arrow(ax, 0.0825, 0.48, 0.0825, 0.26, color="#64748b", lw=1.2, ls="--")
    add_arrow(ax, 0.145, 0.177, 0.188, 0.177, color="#64748b", lw=1.1, ls="--")
    add_arrow(ax, 0.368, 0.177, 0.388, 0.177, color="#d97706", lw=1.3)
    add_arrow(ax, 0.573, 0.177, 0.593, 0.177, color="#c2410c", lw=1.3)
    add_arrow(ax, 0.773, 0.177, 0.793, 0.177, color="#15803d", lw=1.3)

    add_arrow(ax, 0.595, 0.386, 0.49, 0.26, color="#d97706", lw=1.2, ls=":")
    add_arrow(ax, 0.878, 0.26, 0.878, 0.388, color="#15803d", lw=1.4, ls="--", label="Round-3\nretrain & pad", lx=0.922, ly=0.33, lcolor="#166534", lfs=5.9)

    ax.text(0.5, 0.024, "Novelty = End-to-End Layout Routing + 2-Round Auto-Aligned CTC + Synthetic L0-L3 & Multi-Signal Audit + Halant-Safe Viterbi + KCR-Eval-20 Diplomatic Calibration  |  *Pending U+2581 re-score.", ha="center", va="center", fontsize=6.9, color="#475569", style="italic")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "fig5_architecture_flowchart.png", dpi=300, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(OUT_DIR / "fig5_architecture_flowchart.pdf", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("SAVED:", OUT_DIR / "fig5_architecture_flowchart.png")
    print("SAVED:", OUT_DIR / "fig5_architecture_flowchart.pdf")


if __name__ == "__main__":
    make_flowchart()
