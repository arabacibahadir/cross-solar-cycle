"""Figures of the manuscript, built from the result tables and the files in data/.

Usage: python figures.py OUT_DIR"""
import json
import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(sys.argv[1])
DATA = Path(__file__).resolve().parent / "data"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "axes.linewidth": 0.6, "mathtext.fontset": "stix"})


def architecture():
    fig, ax = plt.subplots(figsize=(7.0, 2.55), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 36)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#f2f2f2", ec="#333333", fs=7, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
                                    fc=fc, ec=ec, lw=0.7))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", linespacing=1.15)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", lw=0.7, color="#333333", shrinkA=1, shrinkB=1,
                                    mutation_scale=7))

    # inputs
    box(0.5, 21, 13, 13, "LoS field\n128$\\times$128\nlast frame", fc="#e8eef7")
    box(0.5, 2, 13, 13, "64 descriptors\n+ 48 tier diffs\n12 hourly steps", fc="#e8eef7")
    # tiers and bands
    box(17, 21, 15, 13, "4 thresholds\n$\\pm$50/100/250/500 G\nRoPI, MPIL, CH\n$\\rightarrow$ 4 band tokens", fc="#fbf3e4")
    arrow(13.8, 27.5, 16.7, 27.5)
    # shared encoder
    box(36, 21, 14, 13, "Shared CNN\nencoder\n(ResNet-18 style)\n$h_b + e_b$", fc="#fbf3e4")
    arrow(32.3, 27.5, 35.7, 27.5)
    # gate
    box(54, 21, 16, 13, "CTAF ordinal gate\n$p=$softmax$(z)$\ncumulative $w_b$\nexpected cutoff", fc="#f6e3e3")
    arrow(50.3, 27.5, 53.7, 27.5)
    # temporal
    box(17, 2, 33, 13, "Transformer encoder\n2 layers, $d$=128, 4 heads\nmasked mean pooling", fc="#e6f2e6")
    arrow(13.8, 8.5, 16.7, 8.5)
    # fusion
    box(74, 11, 11.5, 14, "Gated\nfusion\n$o$", fc="#eeeeee")
    arrow(70.3, 27.5, 74.5, 22)
    ax.text(72.6, 27.4, "$f$", fontsize=7)
    arrow(50.3, 8.5, 74.5, 14)
    ax.text(62, 9.7, "$u$", fontsize=7)
    # head
    box(89, 11, 10.5, 14, "MLP head\n$P(\\geq$M1.0\nin 24 h)", fc="#eeeeee")
    arrow(85.8, 18, 88.7, 18)
    fig.savefig(OUT / "architecture.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def flux_quintiles():
    q = [1, 2, 3, 4, 5]
    tss = {
        "B7 raw magnetogram": ([0.482, 0.424, 0.494, 0.367, 0.227], [0.126, 0.016, 0.031, 0.030, 0.011], "s", "#1f4e9c"),
        "B8 size only": ([0.000, 0.000, 0.067, 0.232, 0.023], [0, 0, 0, 0, 0], "o", "#888888"),
        "A5 full tier model": ([0.125, 0.248, 0.487, 0.348, 0.145], [0.068, 0.028, 0.028, 0.053, 0.053], "^", "#c0392b"),
        "A9 late fusion": ([0.137, 0.254, 0.509, 0.367, 0.169], [0.094, 0.027, 0.029, 0.031, 0.041], "D", "#e67e22"),
    }
    fig, ax = plt.subplots(figsize=(3.4, 2.3), dpi=300)
    offsets = [-0.12, -0.04, 0.04, 0.12]
    for (name, (m, s, mk, c)), off in zip(tss.items(), offsets):
        ax.errorbar([x + off for x in q], m, yerr=s, marker=mk, ms=3.5, lw=0.9, capsize=1.5, color=c, label=name)
    ax.set_xticks(q)
    ax.set_xticklabels(["Q1\n113", "Q2\n520", "Q3\n1,043", "Q4\n2,913", "Q5\n9,876"])
    ax.set_xlabel("Quintile of total unsigned flux (positives)")
    ax.set_ylabel("TSS (test, mean of 3 seeds)")
    ax.set_ylim(-0.05, 0.75)
    ax.grid(axis="y", lw=0.3, alpha=0.6)
    ax.legend(fontsize=6.3, frameon=False, ncol=2, loc="upper left")
    fig.savefig(OUT / "flux_quintiles.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def cutoff():
    bins = ["3.10–3.25", "3.25–3.40", "3.40–3.55", "3.55–3.70"]
    counts = {"NF": [27, 683, 22422, 89657], "C": [55, 1668, 18367, 18555],
              "M": [83, 1750, 7601, 3799], "X": [51, 294, 660, 227]}
    colors = {"NF": "#9e9e9e", "C": "#1f4e9c", "M": "#e67e22", "X": "#c0392b"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.1), dpi=300, gridspec_kw={"width_ratios": [1.25, 1]})
    width = 0.2
    for i, (k, v) in enumerate(counts.items()):
        tot = sum(v)
        a.bar([j + (i - 1.5) * width for j in range(4)], [100 * c / tot for c in v], width, color=colors[k],
              label=f"{k} (n={tot:,})")
    a.set_xticks(range(4))
    a.set_xticklabels(bins)
    a.set_xlabel("Expected cutoff $\\mathbb{E}[k]$ (A5, seed 0)")
    a.set_ylabel("Share of class records (%)")
    a.legend(fontsize=6.3, frameon=False, loc="upper left")
    a.set_title("(a)", fontsize=8)
    a.grid(axis="y", lw=0.3, alpha=0.6)
    tiers = [1, 2, 3, 4]
    flux = [-0.648, -0.427, -0.150, -0.035]
    area = [-0.689, -0.644, -0.383, -0.169]
    b.bar([t - 0.18 for t in tiers], area, 0.36, color="#1f4e9c", label="RoPI area")
    b.bar([t + 0.18 for t in tiers], flux, 0.36, color="#e67e22", label="MPIL unsigned flux")
    b.axhline(0, color="black", lw=0.5)
    b.set_xticks(tiers)
    b.set_xticklabels(["±50 G", "±100 G", "±250 G", "±500 G"])
    b.set_ylabel("Spearman $\\rho$ with $\\mathbb{E}[k]$")
    b.set_ylim(-0.8, 0.05)
    b.legend(fontsize=6.3, frameon=False, loc="lower right")
    b.set_title("(b)", fontsize=8)
    b.grid(axis="y", lw=0.3, alpha=0.6)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT / "cutoff.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


CEA_PIXEL_MM = 0.03 * np.pi / 180 * 695.7   # one 0.03-degree CEA pixel at disk centre, in Mm
SCALE_BAR_MM = 50


def example_regions():
    path = DATA / "example_regions.npz"
    if not path.exists():
        print("skipping example_regions: run extract_examples.py first (see README)")
        return
    z = np.load(path)
    rows = (("flaring", "(a) HARP 11149 (NOAA 13664 and 13668), 2024-05-07 08:00 TAI: X1.0 flare within 24 h"),
            ("quiet", "(b) HARP 12657 (NOAA 13974), 2025-01-31 11:00 TAI: no flare of class ≥C1.0 during its passage"))
    crops = []
    for name, _ in rows:
        geo = z[f"{name}_geometry"]
        top = int(round(geo[2] / geo[4]))
        crops.append((top, min(128, top + int(round(geo[0] / geo[4])))))
    fig, axes = plt.subplots(2, 5, figsize=(7.0, 2.2), dpi=300,
                             gridspec_kw={"height_ratios": [b - t for t, b in crops]})
    for r, (name, title) in enumerate(rows):
        raw, mem = z[f"{name}_raw"], z[f"{name}_membership"]
        top, bottom = crops[r]
        sl = slice(top, bottom)
        ax = axes[r, 0]
        ax.imshow(raw[sl], cmap="gray", vmin=-1000, vmax=1000, origin="lower", interpolation="nearest")
        for b in range(4):
            ax = axes[r, b + 1]
            ropi, mpil, hull = (((mem[k] >> b) & 1).astype(bool)[sl] for k in range(3))
            ax.imshow(raw[sl], cmap="gray", vmin=-2500, vmax=2500, origin="lower", interpolation="nearest")
            over = np.zeros(ropi.shape + (4,))
            over[hull] = (0.12, 0.31, 0.61, 0.35)
            over[ropi] = (0.90, 0.49, 0.13, 0.85)
            over[mpil] = (0.0, 0.0, 0.0, 1.0)
            ax.imshow(over, origin="lower", interpolation="nearest")
        axes[r, 0].text(0, 1.04, title, transform=axes[r, 0].transAxes, fontsize=6.5, va="bottom")
        for c, label in enumerate(["LoS field (±1000 G)", "±50 G", "±100 G", "±250 G", "±500 G"]):
            axes[r, c].set_xlabel(label, fontsize=6.5, labelpad=2)
        bar = SCALE_BAR_MM / (CEA_PIXEL_MM * float(z[f"{name}_geometry"][4]))   # model pixels
        y0 = 0.09 * (bottom - top)
        axes[r, 0].plot([6, 6 + bar], [y0, y0], color="#ffd400", lw=1.4, solid_capstyle="butt")
        axes[r, 0].text(6, y0 + 0.05 * (bottom - top), f"{SCALE_BAR_MM} Mm", color="#ffd400", fontsize=5.5,
                        ha="left", va="bottom")
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.4)
    fig.subplots_adjust(wspace=0.04, hspace=0.4)
    fig.savefig(OUT / "example_regions.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


GROUPS = (("Region size", ["B8"]), ("Tier descriptors", ["B1", "B2", "B3"]), ("Raw magnetogram", ["B7"]),
          ("Mask images", ["B4", "B5", "A1", "A2", "A3", "A4", "A8"]),
          ("Mask images and descriptors", ["B6", "A5", "A6", "A7"]), ("Masks, descriptors and raw field", ["A9"]))


def forest():
    res = json.loads((DATA / "main_results.json").read_text())
    main, r5 = res["MAIN"], res["R5"]
    fig, ax = plt.subplots(figsize=(3.4, 4.3), dpi=300)
    y, ticks, labels = 0, [], []
    for gname, members in GROUPS:
        ax.text(0.305, y, gname, fontsize=6.3, style="italic", va="center")
        y += 1
        for m in members:
            t, _, lo, hi = main[m][:4]
            ax.errorbar(t, y - 0.15, xerr=[[t - lo], [hi - t]], fmt="o", ms=3, color="#1f4e9c", lw=0.8, capsize=1.2)
            t5, lo5, hi5 = r5[m]
            ax.errorbar(t5, y + 0.15, xerr=[[t5 - lo5], [hi5 - t5]], fmt="s", ms=2.6, mfc="white", color="#c0392b",
                        lw=0.8, capsize=1.2)
            ticks.append(y); labels.append(m)
            y += 1
    ax.axvline(main["B8"][0], color="#888888", lw=0.6, ls="--")
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=6.5)
    ax.set_ylim(y - 0.4, -0.7)
    ax.set_xlim(0.3, 0.75)
    ax.set_xlabel("TSS (95 % bootstrap CI)")
    ax.grid(axis="x", lw=0.3, alpha=0.6)
    ax.plot([], [], "o", color="#1f4e9c", ms=3, label="Full test set")
    ax.plot([], [], "s", color="#c0392b", mfc="white", ms=2.6, label="Without multi-region HARPs")
    ax.legend(fontsize=6.3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handletextpad=0.3, borderaxespad=0.2)
    fig.savefig(OUT / "forest.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


DESC_LABELS = ("MPIL components", "MPIL length", "RoPI area", "RoPI perimeter", "RoPI flux", "MPIL flux",
               "Convexity ratio", "Bounding-box fill", "Aspect ratio", "Hu 1", "Hu 2", "Hu 3", "Hu 4", "Hu 5",
               "Hu 6", "Hu 7")
DESC_KEYS = ("mpil_count", "mpil_px", "ropi_area_px", "ropi_perimeter_px", "ropi_unsigned_flux", "mpil_unsigned_flux",
             "convexity_ratio", "ropi_bbox_ratio", "aspect_ratio", "hu_1", "hu_2", "hu_3", "hu_4", "hu_5", "hu_6",
             "hu_7")


def descriptor_auc():
    res = json.loads((DATA / "descriptor_auc.json").read_text())
    overall = np.array([[res["desc"][f"t{t}_{k}"]["overall"] for t in range(1, 5)] for k in DESC_KEYS])
    within = np.array([[np.mean(res["desc"][f"t{t}_{k}"]["within"]) for t in range(1, 5)] for k in DESC_KEYS])
    flux = res["ref"]["flux"]
    refs = (flux["overall"], float(np.mean(flux["within"])))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3), dpi=300, gridspec_kw={"wspace": 0.42})
    for ax, mat, ref, title in zip(axes, (overall, within), refs,
                                   ("(a) All test records. ROC-AUC of the total flux Φ: {:.2f}",
                                    "(b) Mean within Φ quintiles. Mean ROC-AUC of Φ: {:.2f}")):
        im = ax.imshow(mat, cmap="YlOrRd", vmin=0.45, vmax=0.9, aspect="auto")
        for i in range(mat.shape[0]):
            for j in range(4):
                v = mat[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.6,
                        color="white" if v > 0.78 else "black", fontweight="bold" if v > ref else "normal")
        ax.set_xticks(range(4))
        ax.set_xticklabels(["±50 G", "±100 G", "±250 G", "±500 G"], fontsize=6.5)
        ax.set_yticks(range(len(DESC_LABELS)))
        ax.set_yticklabels(DESC_LABELS, fontsize=6.5)
        ax.set_xlabel("Tier (field threshold)", fontsize=6.5, labelpad=2)
        ax.set_title(title.format(ref), fontsize=7.2)
        ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.03)
    cb.set_label("ROC-AUC for ≥M1.0 within 24 h (panels a and b)", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    fig.savefig(OUT / "descriptor_auc.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


architecture()
flux_quintiles()
cutoff()
example_regions()
forest()
descriptor_auc()
print("figures written to", OUT)
