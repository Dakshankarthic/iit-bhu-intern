from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "paper_figures"


def rbox(ax, x, y, w, h, title, sub="", fc="#ffffff", ec="#334155", tc="#0f172a", sc="#475569", lw=1.25, tfs=8.5, sfs=6.6, r=0.014, z=3):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.003,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z,
    ))
    if sub:
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=tfs, fontweight="bold", color=tc, linespacing=1.18, zorder=z + 1)
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=sfs, color=sc, linespacing=1.22, zorder=z + 1)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=tfs, fontweight="bold", color=tc, linespacing=1.2, zorder=z + 1)


def stage_group(ax, x, y, w, h, title, fc="#f8fafc", ec="#cbd5e1", tc="#1e293b"):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.003,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=1.2, linestyle="--", zorder=1,
    ))
    ax.text(x + w / 2, y + h - 0.022, title, ha="center", va="center", fontsize=8.0, fontweight="bold", color=tc, zorder=2)


def diamond(ax, cx, cy, rx, ry, label, fc="#e0f2fe", ec="#0284c7", tc="#0c4a6e", fs=7.0):
    pts = [(cx - rx, cy), (cx, cy + ry), (cx + rx, cy), (cx, cy - ry)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=1.25, zorder=3))
    ax.text(cx, cy, label, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc, linespacing=1.15, zorder=4)


def arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.35, ls="-", label=None, lx=None, ly=None, lfs=6.4, lcolor="#334155"):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=color, linewidth=lw, linestyle=ls, zorder=4,
    ))
    if label:
        tx = (x1 + x2) / 2 if lx is None else lx
        ty = (y1 + y2) / 2 if ly is None else ly
        ax.text(tx, ty, label, ha="center", va="center", fontsize=lfs, fontweight="bold", color=lcolor,
                bbox={"boxstyle": "round,pad=0.14", "facecolor": "#ffffff", "edgecolor": "none", "alpha": 0.94}, zorder=5)


def make_flowchart():
    fig = plt.figure(figsize=(14.0, 5.8), dpi=300)
    ax = fig.add_axes([0.008, 0.015, 0.984, 0.97])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#ffffff")

    ax.text(0.5, 0.945, "DevaCTC-HTR: Proposed End-to-End Architecture", ha="center", va="center", fontsize=14.0, fontweight="bold", color="#0f172a")

    rbox(ax, 0.015, 0.43, 0.095, 0.24, "Manuscript\nFolio", "Raw RGB Scan\n~1700 x 2200 px\n(Devanagari)", fc="#f8fafc", ec="#334155", tfs=8.6, sfs=6.5, lw=1.5)

    stage_group(ax, 0.132, 0.26, 0.215, 0.60, "1. Adaptive Layout Routing", fc="#eff6ff", ec="#60a5fa", tc="#1e3a8a")
    rbox(ax, 0.148, 0.675, 0.183, 0.125, "Inner-Frame Crop", "Canny (50/150) + border\n& stamp removal", fc="#dbeafe", ec="#2563eb", tc="#1e3a8a", sc="#1e40af", tfs=8.0, sfs=6.4)
    diamond(ax, 0.2395, 0.505, 0.082, 0.105, "Text Folio?\n(Sobel-X FFT)", fc="#bae6fd", ec="#0284c7", tc="#0c4a6e", fs=7.0)
    rbox(ax, 0.155, 0.295, 0.169, 0.078, "Skip: Artwork", "Covers & miniatures (N/A)", fc="#f1f5f9", ec="#64748b", tc="#334155", sc="#475569", tfs=7.6, sfs=6.1)

    stage_group(ax, 0.369, 0.26, 0.190, 0.60, "2. Line Extraction", fc="#f0f9ff", ec="#38bdf8", tc="#0c4a6e")
    rbox(ax, 0.385, 0.655, 0.158, 0.140, "Illumination &\nRuling Cleanup", "LAB-CLAHE contrast +\ncolor-rule equalization", fc="#e0f2fe", ec="#0284c7", tc="#0c4a6e", sc="#0369a1", tfs=7.9, sfs=6.2)
    rbox(ax, 0.385, 0.455, 0.158, 0.150, "Adaptive Padded\nLine Slicer", "Valley / BLLA (1.26M)\nVariable lines per page\n(+pad x/y, zero cap)", fc="#bae6fd", ec="#0369a1", tc="#0c4a6e", sc="#075985", tfs=7.9, sfs=6.1)
    rbox(ax, 0.385, 0.295, 0.158, 0.110, "Text-Line Strips", "Normalized line tensors\nfor Full, Mixed & Sparse", fc="#f8fafc", ec="#0284c7", tc="#0c4a6e", sc="#334155", tfs=7.6, sfs=6.0)

    stage_group(ax, 0.581, 0.26, 0.205, 0.60, "3. DevaCTC-HTR Recognizer", fc="#ecfdf5", ec="#34d399", tc="#064e3b")
    rbox(ax, 0.597, 0.675, 0.173, 0.120, "LCNetV4 Backbone", "1x1 + 3x3 depthwise conv\nMulti-scale glyph features", fc="#d1fae5", ec="#059669", tc="#064e3b", sc="#065f46", tfs=8.0, sfs=6.1)
    rbox(ax, 0.597, 0.505, 0.173, 0.120, "LightSVTR Encoder", "Global + local mixing\n(no BiLSTM in recognizer)", fc="#a7f3d0", ec="#047857", tc="#064e3b", sc="#065f46", tfs=8.0, sfs=6.1)
    rbox(ax, 0.597, 0.315, 0.173, 0.135, "CTC Decoding Head", "~3.06M recog. params\nMonotonic alignment\n(loop-free transcription)", fc="#047857", ec="#064e3b", tc="#ffffff", sc="#ecfdf5", tfs=8.0, sfs=6.2, lw=1.4)

    stage_group(ax, 0.808, 0.26, 0.177, 0.60, "4. Post-Process & Output", fc="#f5f3ff", ec="#a78bfa", tc="#4c1d95")
    rbox(ax, 0.822, 0.655, 0.149, 0.140, "Diplomatic\nPost-Processor", "Unicode NFC + artifact &\ndanda normalization\n(+ optional scribe rules)", fc="#ede9fe", ec="#7c3aed", tc="#4c1d95", sc="#5b21b6", tfs=7.9, sfs=6.0)
    rbox(ax, 0.822, 0.455, 0.149, 0.145, "Halant-Safe\nViterbi Spacer", "U+094D virama-safe DP\nscriptio continua -> words\n(0.00% character loss)", fc="#ddd6fe", ec="#6d28d9", tc="#4c1d95", sc="#5b21b6", tfs=7.9, sfs=6.0)
    rbox(ax, 0.822, 0.295, 0.149, 0.110, "Structured Output", "Diplomatic & readable\n.txt + JSON confidence", fc="#5b21b6", ec="#4c1d95", tc="#ffffff", sc="#ede9fe", tfs=7.9, sfs=6.2, lw=1.4)

    rbox(ax, 0.22, 0.065, 0.56, 0.115, "Training & Calibration Loop (Offline)", "2-Round Auto-Alignment  •  Synthetic Paleographic Aging (L0-L3)  •  Degradation-Category Confidence Calibration (No Line-Count Penalty)", fc="#fffbeb", ec="#d97706", tc="#78350f", sc="#92400e", tfs=8.1, sfs=6.5, lw=1.25)

    arrow(ax, 0.110, 0.55, 0.148, 0.735, color="#334155")
    arrow(ax, 0.2395, 0.675, 0.2395, 0.610, color="#2563eb")
    arrow(ax, 0.2395, 0.400, 0.2395, 0.373, color="#64748b", label="No", lx=0.258, ly=0.386, lcolor="#475569")
    arrow(ax, 0.3215, 0.505, 0.385, 0.725, color="#0284c7", label="Yes", lx=0.352, ly=0.630, lcolor="#0369a1")

    arrow(ax, 0.464, 0.655, 0.464, 0.605, color="#0284c7")
    arrow(ax, 0.464, 0.455, 0.464, 0.405, color="#0284c7")

    ax.plot([0.543, 0.570, 0.570], [0.350, 0.350, 0.735], color="#059669", linewidth=1.4, zorder=4)
    arrow(ax, 0.568, 0.735, 0.597, 0.735, color="#059669")

    arrow(ax, 0.6835, 0.675, 0.6835, 0.625, color="#059669")
    arrow(ax, 0.6835, 0.505, 0.6835, 0.450, color="#059669")

    ax.plot([0.770, 0.796, 0.796], [0.382, 0.382, 0.725], color="#7c3aed", linewidth=1.4, zorder=4)
    arrow(ax, 0.794, 0.725, 0.822, 0.725, color="#7c3aed")

    arrow(ax, 0.8965, 0.655, 0.8965, 0.600, color="#6d28d9")
    arrow(ax, 0.8965, 0.455, 0.8965, 0.405, color="#6d28d9")

    arrow(ax, 0.6835, 0.180, 0.6835, 0.315, color="#d97706", ls="--", lw=1.25, label="Update weights", lx=0.726, ly=0.222, lcolor="#92400e", lfs=6.1)
    arrow(ax, 0.464, 0.180, 0.464, 0.295, color="#d97706", ls="--", lw=1.2, label="Category\npriors", lx=0.427, ly=0.222, lcolor="#92400e", lfs=6.0)
    ax.plot([0.8965, 0.8965, 0.780], [0.295, 0.122, 0.122], color="#d97706", linewidth=1.15, linestyle="--", zorder=3)
    arrow(ax, 0.790, 0.122, 0.780, 0.122, color="#d97706", ls="--", lw=1.15)

    ax.text(0.5, 0.022, "Solid arrows: inference data flow   |   Dashed arrows: offline auto-alignment, synthetic aging & confidence calibration loop", ha="center", va="center", fontsize=7.0, color="#475569", style="italic")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "fig5_architecture_flowchart.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(OUT_DIR / "fig5_architecture_flowchart.pdf", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("SAVED_CLEAN_FLOWCHART:", OUT_DIR / "fig5_architecture_flowchart.png")


if __name__ == "__main__":
    make_flowchart()
