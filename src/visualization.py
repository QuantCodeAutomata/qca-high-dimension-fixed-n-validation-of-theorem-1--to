"""
Visualization functions for the high-dimension PCA validation experiments.

Produces Figure-1 through Figure-5 style outputs following the paper's conventions.
Uses matplotlib and seaborn for all plots.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path

# Color palette for three factors
FACTOR_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c"]
FACTOR_LABELS = ["Factor 1", "Factor 2", "Factor 3"]

sns.set_theme(style="whitegrid", font_scale=1.1)


def _make_log_xticks(grid: list[int]) -> tuple[list, list]:
    """Return (positions, labels) for a log-scale x axis."""
    return grid, [str(x) for x in grid]


def plot_exp1_figure1(
    results_df: pd.DataFrame,
    save_path: Path | str,
) -> None:
    """
    Figure-1 style plot for Experiment 1 (vary-p, total error decomposition).

    Top panel : mean finite TE vs p, with stacked asymptotic OE and IE.
    Bottom panel : boxplots of (asymptotic TE − finite TE) vs p per factor.

    Parameters
    ----------
    results_df : pd.DataFrame
        Columns: p, factor, finite_te, asymptotic_oe, asymptotic_ie, asymptotic_te,
                 diff_te (= asymptotic_te - finite_te).
    save_path : Path or str
    """
    p_values = sorted(results_df["p"].unique())
    factors = sorted(results_df["factor"].unique())

    fig = plt.figure(figsize=(14, 10))
    gs = gridspec.GridSpec(2, 1, hspace=0.40)

    # — Top panel: mean error curves —
    ax_top = fig.add_subplot(gs[0])
    for fi, f_idx in enumerate(factors):
        sub = results_df[results_df["factor"] == f_idx]
        agg = sub.groupby("p")[["finite_te", "asymptotic_oe", "asymptotic_ie",
                                  "asymptotic_te"]].mean()
        c = FACTOR_COLORS[fi]
        ax_top.plot(agg.index, agg["finite_te"], color=c,
                    linestyle="-", marker="o", label=f"F{f_idx+1} finite TE")
        ax_top.plot(agg.index, agg["asymptotic_te"], color=c,
                    linestyle="--", marker="s", label=f"F{f_idx+1} asymptotic TE")
        ax_top.fill_between(agg.index, 0, agg["asymptotic_oe"],
                             color=c, alpha=0.15, label=f"F{f_idx+1} asymptotic OE")
    ax_top.set_xscale("log")
    ax_top.set_xlabel("Cross-sectional dimension p")
    ax_top.set_ylabel("Principal-direction error (sin² angle)")
    ax_top.set_title("Exp 1 — Mean finite total error vs. asymptotic decomposition")
    ax_top.legend(loc="upper right", fontsize=8, ncol=3)
    ax_top.set_ylim(bottom=0)

    # — Bottom panel: boxplots of diff_te —
    ax_bot = fig.add_subplot(gs[1])
    plot_data = results_df[["p", "factor", "diff_te"]].copy()
    plot_data["Factor"] = plot_data["factor"].map(
        {f: FACTOR_LABELS[f] for f in factors})
    plot_data["p_str"] = plot_data["p"].astype(str)

    sns.boxplot(
        data=plot_data, x="p_str", y="diff_te", hue="Factor",
        order=[str(p) for p in p_values], palette=FACTOR_COLORS[:len(factors)],
        ax=ax_bot, flierprops=dict(marker=".", markersize=3, alpha=0.5),
    )
    ax_bot.axhline(0, color="k", linewidth=0.8, linestyle="--")
    ax_bot.set_xlabel("Cross-sectional dimension p")
    ax_bot.set_ylabel("Asymptotic TE − Finite TE")
    ax_bot.set_title("Exp 1 — Asymptotic-minus-finite total error (pathwise differences)")
    ax_bot.legend(loc="upper right", fontsize=8)

    fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}")


def plot_exp2_figure2(
    results_df: pd.DataFrame,
    save_path: Path | str,
) -> None:
    """Figure-2 style: rotation error validation (vary-p)."""
    p_values = sorted(results_df["p"].unique())
    factors = sorted(results_df["factor"].unique())

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    fig.subplots_adjust(hspace=0.40)

    ax_top, ax_bot = axes

    for fi, f_idx in enumerate(factors):
        sub = results_df[results_df["factor"] == f_idx]
        agg = sub.groupby("p")[["finite_re", "asymptotic_re"]].mean()
        c = FACTOR_COLORS[fi]
        ax_top.plot(agg.index, agg["finite_re"], color=c,
                    linestyle="-", marker="o", label=f"F{f_idx+1} finite RE")
        ax_top.plot(agg.index, agg["asymptotic_re"], color=c,
                    linestyle="--", marker="s", label=f"F{f_idx+1} asymptotic RE")

    ax_top.set_xscale("log")
    ax_top.set_xlabel("Cross-sectional dimension p")
    ax_top.set_ylabel("Rotation error (sin² angle)")
    ax_top.set_title("Exp 2 — Mean finite vs. asymptotic rotation error")
    ax_top.legend(loc="upper right", fontsize=8, ncol=2)
    ax_top.set_ylim(bottom=0)

    plot_data = results_df[["p", "factor", "diff_re"]].copy()
    plot_data["Factor"] = plot_data["factor"].map(
        {f: FACTOR_LABELS[f] for f in factors})
    plot_data["p_str"] = plot_data["p"].astype(str)

    sns.boxplot(
        data=plot_data, x="p_str", y="diff_re", hue="Factor",
        order=[str(p) for p in p_values], palette=FACTOR_COLORS[:len(factors)],
        ax=ax_bot, flierprops=dict(marker=".", markersize=3, alpha=0.5),
    )
    ax_bot.axhline(0, color="k", linewidth=0.8, linestyle="--")
    ax_bot.set_xlabel("Cross-sectional dimension p")
    ax_bot.set_ylabel("Asymptotic RE − Finite RE")
    ax_bot.set_title("Exp 2 — Asymptotic-minus-finite rotation error (pathwise)")
    ax_bot.legend(loc="upper right", fontsize=8)

    fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}")


def plot_exp3_figure3(
    results_df: pd.DataFrame,
    save_path: Path | str,
) -> None:
    """Figure-3 style: observable estimator validation (vary-p)."""
    p_values = sorted(results_df["p"].unique())
    factors = sorted(results_df["factor"].unique())

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    fig.subplots_adjust(hspace=0.40)
    ax_top, ax_bot = axes

    for fi, f_idx in enumerate(factors):
        sub = results_df[results_df["factor"] == f_idx]
        agg = sub.groupby("p")[["finite_oe", "oe_hat", "asymptotic_oe"]].mean()
        c = FACTOR_COLORS[fi]
        ax_top.plot(agg.index, agg["finite_oe"], color=c,
                    linestyle="-", marker="o", label=f"F{f_idx+1} finite OE")
        ax_top.plot(agg.index, agg["oe_hat"], color=c,
                    linestyle=":", marker="^", label=f"F{f_idx+1} OE_hat (estimator)")
        ax_top.plot(agg.index, agg["asymptotic_oe"], color=c,
                    linestyle="--", marker="s", label=f"F{f_idx+1} asymptotic OE")

    ax_top.set_xscale("log")
    ax_top.set_xlabel("Cross-sectional dimension p")
    ax_top.set_ylabel("Out-of-subspace error")
    ax_top.set_title("Exp 3 — Mean finite OE, estimator l/θ_j, and asymptotic OE")
    ax_top.legend(loc="upper right", fontsize=8, ncol=2)
    ax_top.set_ylim(bottom=0)

    plot_data = results_df[["p", "factor", "diff_hat_minus_finite"]].copy()
    plot_data["Factor"] = plot_data["factor"].map(
        {f: FACTOR_LABELS[f] for f in factors})
    plot_data["p_str"] = plot_data["p"].astype(str)

    sns.boxplot(
        data=plot_data, x="p_str", y="diff_hat_minus_finite", hue="Factor",
        order=[str(p) for p in p_values], palette=FACTOR_COLORS[:len(factors)],
        ax=ax_bot, flierprops=dict(marker=".", markersize=3, alpha=0.5),
    )
    ax_bot.axhline(0, color="k", linewidth=0.8, linestyle="--")
    ax_bot.set_xlabel("Cross-sectional dimension p")
    ax_bot.set_ylabel("OE_hat − Finite OE")
    ax_bot.set_title("Exp 3 — Estimator minus finite out-of-subspace error (pathwise)")
    ax_bot.legend(loc="upper right", fontsize=8)

    fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}")


def plot_exp4_figure4(
    results_df: pd.DataFrame,
    save_path: Path | str,
) -> None:
    """Figure-4 style: vary-n total error and asymptotic decomposition."""
    n_values = sorted(results_df["n"].unique())
    factors = sorted(results_df["factor"].unique())

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    fig.subplots_adjust(hspace=0.40)
    ax_top, ax_bot = axes

    for fi, f_idx in enumerate(factors):
        sub = results_df[results_df["factor"] == f_idx]
        agg = sub.groupby("n")[["finite_te", "asymptotic_oe", "asymptotic_ie",
                                  "asymptotic_te"]].mean()
        c = FACTOR_COLORS[fi]
        ax_top.plot(agg.index, agg["finite_te"], color=c,
                    linestyle="-", marker="o", label=f"F{f_idx+1} finite TE")
        ax_top.plot(agg.index, agg["asymptotic_te"], color=c,
                    linestyle="--", marker="s", label=f"F{f_idx+1} asymptotic TE")
        ax_top.fill_between(agg.index, 0, agg["asymptotic_oe"],
                             color=c, alpha=0.15)

    ax_top.set_xlabel("Sample size n")
    ax_top.set_ylabel("Principal-direction error (sin² angle)")
    ax_top.set_title("Exp 4 — Mean total error vs. n at fixed p=3000")
    ax_top.legend(loc="upper right", fontsize=8, ncol=2)
    ax_top.set_ylim(bottom=0)

    plot_data = results_df[["n", "factor", "diff_te"]].copy()
    plot_data["Factor"] = plot_data["factor"].map(
        {f: FACTOR_LABELS[f] for f in factors})
    plot_data["n_str"] = plot_data["n"].astype(str)

    sns.boxplot(
        data=plot_data, x="n_str", y="diff_te", hue="Factor",
        order=[str(n) for n in n_values], palette=FACTOR_COLORS[:len(factors)],
        ax=ax_bot, flierprops=dict(marker=".", markersize=3, alpha=0.5),
    )
    ax_bot.axhline(0, color="k", linewidth=0.8, linestyle="--")
    ax_bot.set_xlabel("Sample size n")
    ax_bot.set_ylabel("Asymptotic TE − Finite TE")
    ax_bot.set_title("Exp 4 — Asymptotic-minus-finite total error vs. n (pathwise)")
    ax_bot.legend(loc="upper right", fontsize=8)

    fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}")


def plot_exp4_table2(
    share_df: pd.DataFrame,
    save_path: Path | str,
) -> None:
    """Render Table-2 style heatmap of out-of-subspace share (%) by factor and n."""
    pivot = share_df.pivot(index="factor", columns="n", values="oe_share_pct")
    pivot.index = [f"Factor {f+1}" for f in pivot.index]

    fig, ax = plt.subplots(figsize=(12, 3))
    sns.heatmap(
        pivot, annot=True, fmt=".1f", cmap="YlOrRd_r",
        vmin=70, vmax=100, ax=ax,
        linewidths=0.5, cbar_kws={"label": "OE share (%)"},
    )
    ax.set_title("Exp 4 — Table 2: Out-of-subspace share of predicted error (%)")
    ax.set_xlabel("Sample size n")
    ax.set_ylabel("")

    fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}")


def plot_exp5_nonidentifiability(
    results_df: pd.DataFrame,
    save_path: Path | str,
) -> None:
    """
    Plot rotation error RE_j vs orbit index for Experiment 5.
    Shows that RE varies widely while OE stays constant.
    """
    factors = sorted(results_df["factor"].unique())

    fig, axes = plt.subplots(1, len(factors), figsize=(5 * len(factors), 5))
    fig.suptitle(
        "Exp 5 — Non-estimability of rotation error\n"
        "(OE fixed, RE varies over admissible Σ_f orbit)", fontsize=12
    )

    for fi, f_idx in enumerate(factors):
        ax = axes[fi] if len(factors) > 1 else axes
        sub = results_df[results_df["factor"] == f_idx]
        ax.scatter(range(len(sub)), sub["re"], s=4, alpha=0.4,
                   color=FACTOR_COLORS[fi], label="RE (rotation)")
        ax.axhline(sub["oe"].iloc[0], color="k", linestyle="--",
                   linewidth=1.5, label=f"OE = {sub['oe'].iloc[0]:.4f} (fixed)")
        ax.set_xlabel("Orbit index (random O)")
        ax.set_ylabel("Error")
        ax.set_title(f"Factor {f_idx+1}")
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}")
