"""Generate publication-grade vector PDF figures from existing analysis outputs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "alloy_oxidation_886_202406.csv"
RESULTS_DIR = ROOT / "analysis_results"

# Academic colorblind-safe palette
NAVY = "#1F4E79"
BLUE = "#3B7EA1"
ORANGE = "#D96B27"
TEAL = "#2A9D8F"
RED = "#C0392B"
SLATE = "#5C6B73"
LIGHT_BG = "#E8EEF2"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "grid.color": "#D9DDE0",
    "grid.linewidth": 0.5,
    "grid.alpha": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_path = RESULTS_DIR / f"{stem}.pdf"
    png_path = RESULTS_DIR / f"{stem}.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"Saved {pdf_path.name} and {png_path.name}")


def panel_label(ax: plt.Axes, label: str, x: float = -0.14, y: float = 1.04) -> None:
    ax.text(
        x, y, label, transform=ax.transAxes,
        fontsize=10.5, fontweight="bold", va="bottom", ha="left",
    )


def make_fig1_dataset_overview(data: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1), constrained_layout=True)

    # (a) Temperature distribution
    temp_counts = data["temperature"].value_counts().sort_index()
    axes[0].bar(
        temp_counts.index.astype(str), temp_counts.values,
        color=BLUE, edgecolor="white", linewidth=0.5, width=0.72,
    )
    axes[0].set_xlabel(r"Isothermal temperature ($^\circ$C)")
    axes[0].set_ylabel("Number of records")
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].grid(axis="y")
    axes[0].set_axisbelow(True)
    panel_label(axes[0], "(a)", x=-0.18)

    # (b) Exposure time distribution
    time_counts = data["time"].value_counts().sort_index()
    axes[1].bar(
        time_counts.index.astype(str), time_counts.values,
        color=TEAL, edgecolor="white", linewidth=0.5, width=0.72,
    )
    axes[1].set_xlabel("Exposure time (h)")
    axes[1].set_ylabel("Number of records")
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].grid(axis="y")
    axes[1].set_axisbelow(True)
    panel_label(axes[1], "(b)", x=-0.18)

    # (c) log10 net specific mass change
    log_m = np.log10(data["specific_mass_change"])
    median_val = float(data["specific_mass_change"].median())
    axes[2].hist(log_m, bins=22, color=NAVY, edgecolor="white", linewidth=0.5, alpha=0.92)
    axes[2].axvline(np.log10(median_val), color=ORANGE, linestyle="--", linewidth=1.4,
                    label=f"Median = {median_val:.2f} mg/cm$^2$")
    axes[2].set_xlabel(r"$\log_{10}(\Delta m_{\mathrm{net}})$ ($\Delta m_{\mathrm{net}}$ in mg cm$^{-2}$)")
    axes[2].set_ylabel("Number of records")
    axes[2].grid(axis="y")
    axes[2].set_axisbelow(True)
    axes[2].set_ylim(0, 88)
    axes[2].legend(frameon=False, loc="upper left", fontsize=7.6)
    panel_label(axes[2], "(c)", x=-0.18)

    save_fig(fig, "fig1_dataset_overview")


def make_fig2_validation_comparison(metrics: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), constrained_layout=True)

    split_order = ["random_record", "alloy_grouped", "source_grouped"]
    split_labels = ["Record-wise\nrandom", "Alloy-\ngrouped", "Source-\ngrouped"]
    model_order = ["extra_trees", "random_forest", "ridge"]
    model_labels = {"extra_trees": "ExtraTrees", "random_forest": "Random Forest", "ridge": "Ridge"}
    model_colors = {"extra_trees": NAVY, "random_forest": ORANGE, "ridge": TEAL}

    panels = [
        ("mae_log10", r"MAE ($\log_{10}$ mg cm$^{-2}$)", "(a)", 0.56),
        ("rmse_log10", r"RMSE ($\log_{10}$ mg cm$^{-2}$)", "(b)", 0.72),
        ("r2_log10", r"$R^2$ ($\log_{10}$ target)", "(c)", 1.05),
    ]

    x = np.arange(len(split_order))
    width = 0.25

    for idx, (col, ylabel, label, ymax) in enumerate(panels):
        ax = axes[idx]
        for m_i, model in enumerate(model_order):
            vals = [
                float(metrics.loc[(metrics["validation"] == s) & (metrics["model"] == model), col].iloc[0])
                for s in split_order
            ]
            bars = ax.bar(
                x + (m_i - 1) * width, vals, width=width,
                color=model_colors[model], edgecolor="white", linewidth=0.4,
                label=model_labels[model] if idx == 0 else None,
            )
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2.0, v + ymax * 0.015,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=6.6, color="#222222",
                )
        ax.set_xticks(x)
        ax.set_xticklabels(split_labels)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, ymax)
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        panel_label(ax, label, x=-0.18)

    fig.legend(
        loc="upper center", bbox_to_anchor=(0.5, 1.09),
        ncol=3, frameon=False, fontsize=8.5,
    )
    save_fig(fig, "fig2_validation_comparison")


def make_fig3_parity_plots(metrics: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.35), constrained_layout=True)

    configs = [
        ("predictions_random_record.csv", "random_record", "Record-wise random", "(a)"),
        ("predictions_alloy_grouped.csv", "alloy_grouped", "Alloy-grouped", "(b)"),
        ("predictions_source_grouped.csv", "source_grouped", "Source-grouped", "(c)"),
    ]

    lims = (-1.9, 2.8)
    grid_x = np.linspace(lims[0], lims[1], 100)

    for ax, (fname, split_key, subtitle, plabel) in zip(axes, configs):
        df = pd.read_csv(RESULTS_DIR / fname)
        y_true = df["target_log10"].to_numpy()
        y_pred = df["prediction_extra_trees"].to_numpy()

        # +/- 0.5 dex guide band
        ax.fill_between(grid_x, grid_x - 0.5, grid_x + 0.5, color=LIGHT_BG, alpha=0.9, zorder=0,
                        label=r"$\pm 0.5$ dex")
        ax.plot(grid_x, grid_x, color=RED, linestyle="--", linewidth=1.1, zorder=1, label="1:1 line")
        ax.scatter(
            y_true, y_pred, s=11, alpha=0.45, color=NAVY, edgecolors="none", zorder=2,
        )

        row = metrics.loc[(metrics["validation"] == split_key) & (metrics["model"] == "extra_trees")].iloc[0]
        stat_txt = (
            f"{subtitle}\n"
            f"$R^2$ = {row['r2_log10']:.3f}\n"
            f"RMSE = {row['rmse_log10']:.3f}\n"
            f"MAE = {row['mae_log10']:.3f}"
        )
        ax.text(
            0.04, 0.96, stat_txt, transform=ax.transAxes,
            va="top", ha="left", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CFD6DC", alpha=0.9),
        )

        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(r"Observed $\log_{10}(\Delta m_{\mathrm{net}})$")
        ax.set_ylabel(r"Predicted $\log_{10}(\Delta m_{\mathrm{net}})$")
        ax.grid(True)
        panel_label(ax, plabel, x=-0.20)

    save_fig(fig, "fig3_parity_plots")


def make_fig4_source_effects_and_holdouts(
    holdouts: pd.DataFrame,
    metrics: pd.DataFrame,
    source_eff: pd.DataFrame,
    coverage: pd.DataFrame,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.3), constrained_layout=True)

    # (a) Boxplot + jittered strip of 20 repeated source holdouts
    vals = holdouts["r2_log10"].to_numpy()
    rng = np.random.default_rng(42)
    jitter = rng.uniform(-0.11, 0.11, size=len(vals))

    bp = axes[0].boxplot(
        [vals], positions=[0], widths=0.38, patch_artist=True,
        showfliers=False,
        medianprops=dict(color=ORANGE, linewidth=1.8),
        boxprops=dict(facecolor="#D6E4F0", edgecolor=NAVY, linewidth=1.1),
        whiskerprops=dict(color=NAVY, linewidth=1.0),
        capprops=dict(color=NAVY, linewidth=1.0),
    )
    _ = bp
    axes[0].scatter(
        jitter, vals, s=26, color=NAVY, alpha=0.78, edgecolors="white", linewidth=0.4, zorder=3,
    )
    axes[0].axhline(0.0, color=RED, linestyle=":", linewidth=1.0, label=r"$R^2 = 0$")
    axes[0].axhline(float(np.mean(vals)), color=TEAL, linestyle="--", linewidth=1.2,
                    label=f"Mean = {np.mean(vals):.3f}")
    axes[0].set_xticks([0])
    axes[0].set_xticklabels(["20 repeated\nsource holdouts"])
    axes[0].set_ylabel(r"Held-out source $R^2$ ($\log_{10}$ target)")
    axes[0].set_ylim(-0.45, 0.78)
    axes[0].grid(axis="y")
    axes[0].set_axisbelow(True)
    axes[0].legend(frameon=False, loc="lower left", fontsize=7.4)
    panel_label(axes[0], "(a)", x=-0.19)

    # (b) Ridge source fixed effects
    r_rand_no = float(metrics.loc[(metrics["validation"] == "random_record") & (metrics["model"] == "ridge"), "r2_log10"].iloc[0])
    r_src_no = float(metrics.loc[(metrics["validation"] == "source_grouped") & (metrics["model"] == "ridge"), "r2_log10"].iloc[0])
    r_rand_yes = float(source_eff.loc[source_eff["validation"] == "random_record", "r2_log10"].iloc[0])
    r_src_yes = float(source_eff.loc[source_eff["validation"] == "source_grouped", "r2_log10"].iloc[0])

    x = np.arange(2)
    w = 0.34
    b1 = axes[1].bar(x - w / 2, [r_rand_no, r_src_no], width=w, color=BLUE, edgecolor="white",
                     label="Without source IDs")
    b2 = axes[1].bar(x + w / 2, [r_rand_yes, r_src_yes], width=w, color=ORANGE, edgecolor="white",
                     label="With source IDs")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.3f}",
                         ha="center", va="bottom", fontsize=7.0)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Record-wise\nrandom", "Source-\ngrouped"])
    axes[1].set_ylabel(r"Ridge $R^2$ ($\log_{10}$ target)")
    axes[1].set_ylim(0, 0.96)
    axes[1].grid(axis="y")
    axes[1].set_axisbelow(True)
    axes[1].legend(frameon=False, loc="upper right", fontsize=7.4)
    panel_label(axes[1], "(b)", x=-0.19)

    # (c) Source-grouped MAE vs source sample size
    sizes = coverage["source_rows"].to_numpy()
    maes = coverage["source_grouped_mae_log10"].to_numpy()
    sc = axes[2].scatter(
        sizes, maes, s=28, c=coverage["unique_alloys"].to_numpy(),
        cmap="viridis", alpha=0.85, edgecolors="white", linewidth=0.35,
    )
    axes[2].set_xscale("log")
    axes[2].axhline(0.430, color=RED, linestyle="--", linewidth=1.0, label="Overall MAE (0.430)")
    axes[2].set_xlabel("Records per source (log scale)")
    axes[2].set_ylabel(r"Source MAE ($\log_{10}$ mg cm$^{-2}$)")
    axes[2].grid(True, which="major")
    axes[2].set_axisbelow(True)
    axes[2].legend(frameon=False, loc="upper right", fontsize=7.4)
    cb = fig.colorbar(sc, ax=axes[2], pad=0.02, aspect=20)
    cb.set_label("Alloys / source", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    panel_label(axes[2], "(c)", x=-0.19)

    save_fig(fig, "fig4_source_effects_and_holdouts")


def make_fig5_feature_ablation_and_importance(
    variants: pd.DataFrame,
    transforms: pd.DataFrame,
    imp_df: pd.DataFrame,
    perm_df: pd.DataFrame,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.85), gridspec_kw={"width_ratios": [1.0, 1.35]},
                             constrained_layout=True)

    # (a) Feature variants + CLR comparison
    labels = [
        "Comp. only",
        "Comp. + cond.\n(CLR)",
        "Comp. + cond.\n(raw)",
        "Comp. + cond.\n+ groups",
    ]
    r2_vals = [
        float(variants.loc[variants["feature_variant"] == "composition_only", "r2_log10"].iloc[0]),
        float(transforms.loc[transforms["composition_transform"] == "clr_composition", "r2_log10"].iloc[0]),
        float(variants.loc[variants["feature_variant"] == "composition_conditions", "r2_log10"].iloc[0]),
        float(variants.loc[variants["feature_variant"] == "composition_conditions_groups", "r2_log10"].iloc[0]),
    ]
    colors = [SLATE, TEAL, BLUE, NAVY]
    y = np.arange(len(labels))
    bars = axes[0].barh(y, r2_vals, height=0.58, color=colors, edgecolor="white")
    for b, v in zip(bars, r2_vals):
        axes[0].text(v + 0.012, b.get_y() + b.get_height() / 2, f"{v:.3f}",
                     va="center", ha="left", fontsize=7.8)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    axes[0].set_xlabel(r"Source-grouped ExtraTrees $R^2$")
    axes[0].set_xlim(0, 0.70)
    axes[0].grid(axis="x")
    axes[0].set_axisbelow(True)
    panel_label(axes[0], "(a)", x=-0.28)

    # (b) Impurity vs permutation importance (top 12 by impurity importance)
    name_map = {
        "refractory_group": "Nb+Ta+W+Zr",
        "protective_group": "Al+Cr+Si",
        "volatile_group": "Mo+V",
        "temperature_log_time": r"$T \times \ln(t)$",
        "inverse_temperature_k": r"$1/T_K$",
        "temperature_c": r"$T$ ($^\circ$C)",
        "log_time_h": r"$\ln(t)$",
    }
    merged = imp_df.merge(perm_df, on="feature", suffixes=("_imp", "_perm"))
    top12 = merged.head(12).iloc[::-1]
    y2 = np.arange(len(top12))
    h = 0.36
    axes[1].barh(
        y2 + h / 2, top12["mean_importance_imp"], height=h,
        color=BLUE, alpha=0.92, label="Impurity importance",
    )
    axes[1].barh(
        y2 - h / 2, top12["mean_importance_perm"], height=h,
        color=ORANGE, alpha=0.92, label="Permutation importance (source-grouped)",
    )
    axes[1].axvline(0.0, color="#444444", linewidth=0.7)
    axes[1].set_yticks(y2)
    axes[1].set_yticklabels([name_map.get(f, f) for f in top12["feature"]])
    axes[1].set_xlabel("Feature importance score")
    axes[1].grid(axis="x")
    axes[1].set_axisbelow(True)
    axes[1].legend(frameon=False, loc="lower right", fontsize=7.6)
    panel_label(axes[1], "(b)", x=-0.20)

    save_fig(fig, "fig5_feature_ablation_and_importance")


def make_fig6_kinetic_exponent(kinetics: pd.DataFrame, k_summary: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.25), constrained_layout=True)

    exp_col = "kinetic_exponent_n" if "kinetic_exponent_n" in kinetics.columns else kinetics.columns[4]
    temp_col = "temperature" if "temperature" in kinetics.columns else [c for c in kinetics.columns if "temp" in c.lower()][0]

    exps = kinetics[exp_col].to_numpy()
    temps = kinetics[temp_col].to_numpy()
    q25 = float(k_summary["kinetic_exponent_n_25pct"])
    q50 = float(k_summary["median_kinetic_exponent_n"])
    q75 = float(k_summary["kinetic_exponent_n_75pct"])
    n_series = int(k_summary["groups_with_at_least_3_time_points"])

    # (a) Histogram + IQR + rug
    axes[0].axvspan(q25, q75, color="#D6E4F0", alpha=0.75, label=f"IQR ({q25:.3f}–{q75:.3f})")
    axes[0].hist(exps, bins=18, color=BLUE, edgecolor="white", linewidth=0.5, alpha=0.9)
    axes[0].axvline(q50, color=NAVY, linewidth=1.8, label=f"Median = {q50:.3f}")
    axes[0].axvline(0.5, color=RED, linestyle="--", linewidth=1.2, label=r"$n = 0.5$ (parabolic)")
    axes[0].axvline(1.0, color=TEAL, linestyle=":", linewidth=1.4, label=r"$n = 1.0$ (linear)")
    axes[0].set_xlabel(r"Empirical power-law exponent, $n$ ($N = " + str(n_series) + r"$ series)")
    axes[0].set_ylabel("Number of series")
    axes[0].grid(axis="y")
    axes[0].set_axisbelow(True)
    axes[0].legend(frameon=False, loc="upper left", fontsize=7.3)
    panel_label(axes[0], "(a)", x=-0.16)

    # (b) Exponent vs temperature
    rng = np.random.default_rng(42)
    t_jitter = temps + rng.uniform(-12, 12, size=len(temps))
    axes[1].scatter(t_jitter, exps, s=22, color=NAVY, alpha=0.6, edgecolors="white", linewidth=0.3)
    axes[1].axhline(0.5, color=RED, linestyle="--", linewidth=1.0, alpha=0.8)
    axes[1].axhline(1.0, color=TEAL, linestyle=":", linewidth=1.2, alpha=0.8)
    rho = float(k_summary["spearman_n_vs_temperature"])
    pval = float(k_summary["spearman_n_vs_temperature_pvalue"])
    axes[1].text(
        0.04, 0.95, f"Spearman $\\rho$ = {rho:.3f}\n$p$ = {pval:.3f}\n$N$ = {n_series} series",
        transform=axes[1].transAxes, va="top", ha="left", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CFD6DC", alpha=0.9),
    )
    axes[1].set_xlabel(r"Isothermal temperature ($^\circ$C)")
    axes[1].set_ylabel(r"Empirical power-law exponent, $n$")
    axes[1].grid(True)
    axes[1].set_axisbelow(True)
    panel_label(axes[1], "(b)", x=-0.16)

    save_fig(fig, "fig6_kinetic_exponent_distribution")


def main() -> None:
    data = pd.read_csv(DATA_PATH)
    metrics = pd.read_csv(RESULTS_DIR / "baseline_validation_metrics.csv")
    holdouts = pd.read_csv(RESULTS_DIR / "source_grouped_bootstrap_scores.csv")
    source_eff = pd.read_csv(RESULTS_DIR / "source_effect_baseline.csv")
    coverage = pd.read_csv(RESULTS_DIR / "source_coverage_and_errors.csv")
    variants = pd.read_csv(RESULTS_DIR / "source_grouped_feature_variants.csv")
    transforms = pd.read_csv(RESULTS_DIR / "source_grouped_composition_transforms.csv")
    imp_df = pd.read_csv(RESULTS_DIR / "source_grouped_feature_importance.csv")
    perm_df = pd.read_csv(RESULTS_DIR / "source_grouped_permutation_importance.csv")
    kinetics = pd.read_csv(RESULTS_DIR / "kinetic_exponents.csv")
    k_summary = json.loads((RESULTS_DIR / "kinetic_summary.json").read_text(encoding="utf-8"))

    make_fig1_dataset_overview(data)
    make_fig2_validation_comparison(metrics)
    make_fig3_parity_plots(metrics)
    make_fig4_source_effects_and_holdouts(holdouts, metrics, source_eff, coverage)
    make_fig5_feature_ablation_and_importance(variants, transforms, imp_df, perm_df)
    make_fig6_kinetic_exponent(kinetics, k_summary)


if __name__ == "__main__":
    main()
