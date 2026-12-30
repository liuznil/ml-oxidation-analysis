"""Generate a publication-grade, scientifically accurate Graphical Abstract for HTM."""

from __future__ import annotations

from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "analysis_results"
OUT_PNG = ROOT / "graphical_abstract.png"

NAVY = "#1F4E79"
TEAL = "#1F7A70"
ORANGE = "#D96B27"
BLUE = "#3B7EA1"
RED = "#C0392B"
SLATE = "#4A5568"
LIGHT_BG = "#F4F7FA"
BORDER = "#CBD5E1"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
})


def add_card(ax, x, y, w, h, header_color, title):
    # Outer white card
    card = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.008,rounding_size=0.018",
        facecolor="white", edgecolor=header_color, linewidth=1.8, zorder=1,
    )
    ax.add_patch(card)
    # Header bar
    hh = 0.088
    header = FancyBboxPatch(
        (x, y + h - hh), w, hh,
        boxstyle="round,pad=0.008,rounding_size=0.018",
        facecolor=header_color, edgecolor=header_color, linewidth=0.5, zorder=2,
    )
    ax.add_patch(header)
    # Square off bottom corners of header
    rect_fix = plt.Rectangle(
        (x - 0.008, y + h - hh - 0.008), w + 0.016, 0.025,
        facecolor=header_color, edgecolor="none", zorder=2,
    )
    ax.add_patch(rect_fix)
    ax.text(
        x + w / 2, y + h - hh / 2 + 0.002, title,
        color="white", fontsize=12.8, fontweight="bold",
        ha="center", va="center", zorder=3,
    )


def add_element_tile(ax, x, y, size, sym, num, bg, fg="#FFFFFF"):
    tile = FancyBboxPatch(
        (x, y), size, size,
        boxstyle="round,pad=0.002,rounding_size=0.008",
        facecolor=bg, edgecolor="white", linewidth=0.8, zorder=3,
    )
    ax.add_patch(tile)
    ax.text(x + size * 0.14, y + size * 0.80, str(num), fontsize=6.0, color=fg,
            alpha=0.88, ha="left", va="center", zorder=4)
    ax.text(x + size / 2, y + size * 0.42, sym, fontsize=10.0, fontweight="bold",
            color=fg, ha="center", va="center", zorder=4)


def main():
    fig = plt.figure(figsize=(12, 6.2), dpi=300, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Top banner title
    ax.text(
        0.5, 0.945,
        "Cross-Study Transferability & Kinetic Heterogeneity in RHEA High-Temperature Oxidation",
        fontsize=14.2, fontweight="bold", color=NAVY, ha="center", va="center",
    )

    card_y, card_h = 0.155, 0.725
    # Panel 1: DATA
    add_card(ax, 0.025, card_y, 0.285, card_h, NAVY, "1. RHEA OXIDATION DATA")
    # Element tiles grouped chemically (RHEA elements, NOT Cantor!)
    ax.text(0.167, 0.752, "Protective (Al+Cr+Si)", fontsize=8.0, fontweight="bold",
            color=TEAL, ha="center", va="center")
    t_sz = 0.048
    gap = 0.010
    start_x = 0.167 - (3 * t_sz + 2 * gap) / 2
    for i, (s, n) in enumerate([("Al", 13), ("Cr", 24), ("Si", 14)]):
        add_element_tile(ax, start_x + i * (t_sz + gap), 0.680, t_sz, s, n, TEAL)

    ax.text(0.167, 0.652, "Refractory Matrix (Nb+Ta+W+Zr)", fontsize=8.0, fontweight="bold",
            color=NAVY, ha="center", va="center")
    start_x4 = 0.167 - (4 * t_sz + 3 * gap) / 2
    for i, (s, n) in enumerate([("Nb", 41), ("Ta", 73), ("W", 74), ("Zr", 40)]):
        add_element_tile(ax, start_x4 + i * (t_sz + gap), 0.580, t_sz, s, n, NAVY)

    ax.text(0.167, 0.552, "Volatile (Mo+V)  &  Ti / Hf", fontsize=8.0, fontweight="bold",
            color=ORANGE, ha="center", va="center")
    for i, (s, n, c) in enumerate([("Mo", 42, ORANGE), ("V", 23, ORANGE), ("Ti", 22, BLUE), ("Hf", 72, BLUE)]):
        add_element_tile(ax, start_x4 + i * (t_sz + gap), 0.480, t_sz, s, n, c)

    # Stats divider
    ax.plot([0.05, 0.285], [0.448, 0.448], color=BORDER, linewidth=1.0)
    stats = [
        ("886", "isothermal oxidation records"),
        ("163", "unique alloy compositions"),
        ("63", "literature data sources"),
        ("600–1400 °C", "exposure: 3–100 h"),
    ]
    for idx, (val, desc) in enumerate(stats):
        yy = 0.398 - idx * 0.064
        ax.text(0.052, yy, val, fontsize=12.5 if idx < 3 else 10.5, fontweight="bold",
                color=NAVY if idx % 2 == 0 else TEAL, ha="left", va="center")
        offset = 0.095 if idx < 3 else 0.125
        ax.text(0.052 + offset, yy, desc, fontsize=8.6, color=SLATE, ha="left", va="center")

    # Arrow 1 -> 2
    ax.add_patch(FancyArrowPatch(
        (0.320, 0.52), (0.354, 0.52),
        arrowstyle="Simple,tail_width=5,head_width=13,head_length=9",
        color=NAVY, zorder=4,
    ))

    # Panel 2: SOURCE-AWARE VALIDATION
    add_card(ax, 0.362, card_y, 0.295, card_h, TEAL, "2. SOURCE-AWARE VALIDATION")

    # Three mini protocol pills
    pills = [
        ("Record-wise\nrandom CV", NAVY, 0.376),
        ("Alloy-\ngrouped CV", TEAL, 0.468),
        ("Source-\ngrouped CV", ORANGE, 0.560),
    ]
    for label, col, px in pills:
        ax.add_patch(FancyBboxPatch(
            (px, 0.678), 0.080, 0.072,
            boxstyle="round,pad=0.004,rounding_size=0.012",
            facecolor=LIGHT_BG, edgecolor=col, linewidth=1.2, zorder=2,
        ))
        ax.text(px + 0.040, 0.714, label, fontsize=7.6, fontweight="bold",
                color=col, ha="center", va="center", zorder=3)

    # Embedded ExtraTrees R2 bar chart
    ax_bar = fig.add_axes([0.398, 0.275, 0.235, 0.33])
    labels_b = ["Record-\nwise", "Alloy-\ngrouped", "Source-\ngrouped"]
    vals_b = [0.898, 0.727, 0.564]
    bars = ax_bar.bar(labels_b, vals_b, color=[NAVY, TEAL, ORANGE], width=0.58, edgecolor="white")
    for b, v in zip(bars, vals_b):
        ax_bar.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#222222")
    ax_bar.set_ylim(0, 1.08)
    ax_bar.set_ylabel(r"ExtraTrees $R^2$ ($\log_{10}$ target)", fontsize=8.4, color=SLATE)
    ax_bar.set_title("Generalization Gap Across Splits", fontsize=9.2, fontweight="bold",
                     color=NAVY, pad=6)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.tick_params(labelsize=8.0, colors=SLATE)
    ax_bar.grid(axis="y", color="#E2E8F0", linewidth=0.6)
    ax_bar.set_axisbelow(True)

    # Repeated holdout note inside Panel 2
    ax.text(
        0.509, 0.198,
        "20 repeated source holdouts:\n" + r"mean $R^2 = 0.490 \pm 0.219$  (range: −0.344 to 0.664)",
        fontsize=7.9, color=SLATE, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=LIGHT_BG, edgecolor=BORDER, linewidth=0.8),
    )

    # Arrow 2 -> 3
    ax.add_patch(FancyArrowPatch(
        (0.667, 0.52), (0.701, 0.52),
        arrowstyle="Simple,tail_width=5,head_width=13,head_length=9",
        color=TEAL, zorder=4,
    ))

    # Panel 3: KEY FINDINGS
    add_card(ax, 0.709, card_y, 0.266, card_h, ORANGE, "3. KEY FINDINGS")

    # Box A: Feature grouping
    ax.text(0.842, 0.750, "Grouped Descriptors Boost Transfer", fontsize=8.8,
            fontweight="bold", color=NAVY, ha="center", va="center")
    ax.text(0.842, 0.692,
            "Comp. only: R² = 0.257\n"
            "Comp. + cond. + groups: R² = 0.564\n"
            "More stable than single-element ranks",
            fontsize=8.0, color=SLATE, ha="center", va="center", linespacing=1.45)

    ax.plot([0.730, 0.954], [0.630, 0.630], color=BORDER, linewidth=1.0)

    # Box B: Source fixed effects & density
    ax.text(0.842, 0.594, "Source Effects Drive Gap", fontsize=8.8,
            fontweight="bold", color=TEAL, ha="center", va="center")
    ax.text(0.842, 0.536,
            "Source IDs raise Ridge R² (0.704 → 0.783)\n"
            "on seen sources, but not unseen (0.553).\n"
            "≥10 records/source → ET R² = 0.650.",
            fontsize=7.9, color=SLATE, ha="center", va="center", linespacing=1.45)

    ax.plot([0.730, 0.954], [0.474, 0.474], color=BORDER, linewidth=1.0)

    # Box C: Actual kinetic exponent histogram!
    kinetics = pd.read_csv(RESULTS_DIR / "kinetic_exponents.csv")
    exp_col = "kinetic_exponent_n" if "kinetic_exponent_n" in kinetics.columns else kinetics.columns[4]
    exps = kinetics[exp_col].to_numpy()
    ax_kin = fig.add_axes([0.742, 0.232, 0.205, 0.195])
    ax_kin.axvspan(0.371, 0.766, color="#FDE8D8", alpha=0.85)
    ax_kin.hist(exps, bins=16, color=ORANGE, edgecolor="white", linewidth=0.4, alpha=0.92)
    ax_kin.axvline(0.546, color=NAVY, linewidth=1.5)
    ax_kin.axvline(0.5, color=RED, linestyle="--", linewidth=1.0)
    ax_kin.set_title(r"Kinetic Exponent $n$ ($N=159$ series)", fontsize=8.0,
                     fontweight="bold", color=ORANGE, pad=4)
    ax_kin.set_xlabel("Median = 0.546  |  IQR: 0.371–0.766", fontsize=7.0, color=SLATE)
    ax_kin.set_ylabel("Count", fontsize=7.2, color=SLATE)
    ax_kin.spines["top"].set_visible(False)
    ax_kin.spines["right"].set_visible(False)
    ax_kin.tick_params(labelsize=6.8, colors=SLATE)

    ax.text(
        0.842, 0.178,
        r"Predicted weakly from comp. + $T$ ($R^2 = 0.106$)",
        fontsize=7.3, color=SLATE, ha="center", va="center",
    )

    # Bottom takeaway strip
    strip = FancyBboxPatch(
        (0.025, 0.032), 0.950, 0.088,
        boxstyle="round,pad=0.006,rounding_size=0.015",
        facecolor="#EBF2F7", edgecolor=NAVY, linewidth=1.1, zorder=1,
    )
    ax.add_patch(strip)
    ax.text(
        0.5, 0.076,
        "Takeaway: Source-aware validation and standardized metadata (processing, microstructure, surface finish)\n"
        "are essential for reliable data-driven design of oxidation-resistant refractory high-entropy alloys.",
        fontsize=9.6, fontweight="bold", color=NAVY, ha="center", va="center", linespacing=1.35,
    )

    fig.savefig(OUT_PNG, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
