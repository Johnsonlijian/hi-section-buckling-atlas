"""Generate H/I-only TWS manuscript figures from validation and atlas data."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Arc, Rectangle


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "submission" / "tws_hi" / "figures"
ATLAS = ROOT / "data_processed" / "h_i_buckling_atlas.parquet"
PLAN = ROOT / "validation" / "hi_only" / "hi_fe_subset_plan_v2.csv"
FSM_FE = ROOT / "validation" / "hi_only" / "fsm_vs_fe_v2" / "fsm_vs_fe.csv"
BOUNDARY = ROOT / "validation" / "hi_only" / "fsm_vs_fe" / "fsm_vs_fe.csv"


def save(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig1_mechanism() -> None:
    fig, ax = plt.subplots(figsize=(10.2, 5.0))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    panel_boxes = [
        (0.025, 0.08, 0.30, 0.82, "(a) Isolated-plate baseline"),
        (0.355, 0.08, 0.30, 0.82, "(b) Coupled-section branch"),
        (0.685, 0.08, 0.29, 0.82, "(c) Ratio meaning"),
    ]
    for x, y, w, h, title in panel_boxes:
        ax.add_patch(Rectangle((x, y), w, h, facecolor="#FBFCFD", edgecolor="#CBD5E1", linewidth=1.0))
        ax.text(x + 0.015, y + h - 0.055, title, ha="left", va="center", fontsize=9.4, weight="bold", color="#0F172A")

    def add_rect(cx: float, cy: float, w: float, h: float, face: str, edge: str = "#334155", lw: float = 1.2, alpha: float = 1.0) -> None:
        ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, facecolor=face, edgecolor=edge, linewidth=lw, alpha=alpha))

    def draw_hi(cx: float, cy: float, scale: float, web_color: str, flange_color: str, edge: str, gap: float = 0.0) -> None:
        H = 0.36 * scale
        B = 0.24 * scale
        tw = 0.026 * scale
        tf = 0.038 * scale
        add_rect(cx, cy, tw, H, web_color, edge)
        add_rect(cx, cy + H / 2 - tf / 2 + gap, B, tf, flange_color, edge)
        add_rect(cx, cy - H / 2 + tf / 2 - gap, B, tf, flange_color, edge)

    # Panel A: separated idealization.
    draw_hi(0.175, 0.54, 0.90, "#D9EAF7", "#ECEFF3", "#475569", gap=0.018)
    for yy in [0.54 + 0.162, 0.54 - 0.162]:
        ax.plot([0.122, 0.228], [yy, yy], color="#94A3B8", linestyle="--", linewidth=0.9)
    ax.plot([0.114, 0.236], [0.54, 0.54], color="#94A3B8", linestyle="--", linewidth=0.9)
    ax.text(0.175, 0.79, r"web internal plate: $k=4.0$", ha="center", fontsize=8.3, color="#1F2937")
    ax.text(0.175, 0.735, "plates treated independently", ha="center", fontsize=7.9, color="#475569")
    ax.text(0.175, 0.29, r"flange outstands: $k=0.425$", ha="center", fontsize=8.3, color="#1F2937")
    ax.text(
        0.165,
        0.18,
        r"$\sigma_{\mathrm{iso}}=\min(\sigma_{\mathrm{web,iso}},\sigma_{\mathrm{flange,iso}})$",
        ha="center",
        fontsize=8.4,
        color="#0F172A",
    )

    # Panel B: connected section and compatible junctions.
    draw_hi(0.505, 0.55, 0.92, "#FED7AA", "#FDBA74", "#9A3412", gap=0.0)
    for yy in [0.55 + 0.166 - 0.017, 0.55 - 0.166 + 0.017]:
        ax.scatter([0.505], [yy], s=24, color="#B91C1C", zorder=5)
        ax.add_patch(Arc((0.505, yy), 0.074, 0.074, angle=0, theta1=30, theta2=300, color="#B91C1C", linewidth=1.1))
    ax.text(0.505, 0.79, "shared junction nodes", ha="center", fontsize=8.3, color="#7F1D1D")
    wave_x = np.linspace(0.455, 0.555, 80)
    wave_y = 0.335 + 0.014 * np.sin(np.linspace(0, 4 * np.pi, 80))
    ax.plot(wave_x, wave_y, color="#9A3412", linewidth=1.2)
    ax.text(0.505, 0.275, "compatibility retained\nfinite-strip local branch", ha="center", va="center", fontsize=8.4, color="#1F2937")
    ax.text(
        0.505,
        0.17,
        r"$h_w/t_w:10$--$120$; $b_f/t_f:4$--$30$; $L/H:12$--$60$",
        ha="center",
        fontsize=7.8,
        color="#334155",
    )

    # Panel C: ratio classes.
    ax.text(
        0.83,
        0.73,
        r"$R_{\mathrm{FI}}=\dfrac{\sigma_{\mathrm{FSM,local}}}{\min(\sigma_{\mathrm{web,iso}},\sigma_{\mathrm{flange,iso}})}$",
        ha="center",
        fontsize=10.5,
        color="#0F172A",
    )
    bar_y = 0.49
    x0 = 0.705
    widths = [0.050, 0.085, 0.070, 0.055]
    colors = ["#D62728", "#94A3B8", "#F58518", "#54A24B"]
    labels = [r"$<1$", r"$1$--$1.5$", r"$1.5$--$2$", r"$\geq2$"]
    meanings = [
        "not lower\nenvelope",
        "near\nbaseline",
        "moderate\ngap",
        "large\ngap",
    ]
    x = x0
    for width, color, label, meaning in zip(widths, colors, labels, meanings):
        ax.add_patch(Rectangle((x, bar_y), width, 0.055, facecolor=color, edgecolor="#334155", linewidth=0.6))
        ax.text(x + width / 2, bar_y + 0.083, label, ha="center", va="bottom", fontsize=8.5)
        ax.text(x + width / 2, bar_y - 0.032, meaning, ha="center", va="top", fontsize=6.7, color="#334155", linespacing=0.92)
        x += width
    ax.text(0.83, 0.25, "elastic interpretation metric\nnot a resistance factor", ha="center", fontsize=9.0, color="#0F172A")

    ax.set_title("Coupled-section and isolated-plate interpretations of H/I-section local elastic buckling", fontsize=12.5, pad=8)
    save(fig, "fig1_hi_mechanism")


def fig2_coverage() -> None:
    atlas = pd.read_parquet(ATLAS)
    subset = pd.read_csv(PLAN)
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.7))
    axes[0].scatter(atlas["b_f_over_t_f"], atlas["h_w_over_t_w"], s=4, alpha=0.10, color="#4C78A8", label="atlas")
    axes[0].scatter(subset["b_f_over_t_f"], subset["h_w_over_t_w"], s=42, facecolors="none", edgecolors="#D65F5F", linewidth=1.0, label="FE subset")
    axes[0].set_xlabel(r"$b_f/t_f$")
    axes[0].set_ylabel(r"$h_w/t_w$")
    axes[0].set_title("Plate slenderness coverage")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(alpha=0.25)
    axes[1].scatter(atlas["B_over_H"], atlas["L_over_H"], s=4, alpha=0.10, color="#54A24B", label="atlas")
    axes[1].scatter(subset["B_over_H"], subset["L_over_H"], s=42, facecolors="none", edgecolors="#D65F5F", linewidth=1.0, label="FE subset")
    axes[1].axhline(12, color="#334155", linestyle="--", linewidth=1.0)
    axes[1].text(1.18, 12.8, r"$L/H=12$", ha="right", va="bottom", fontsize=8, color="#334155")
    axes[1].text(0.32, 15.0, "accepted domain", ha="left", va="bottom", fontsize=8.2, color="#334155")
    axes[1].set_xlabel(r"$B/H$")
    axes[1].set_ylabel(r"$L/H$")
    axes[1].set_title("Validated member-length domain")
    axes[1].grid(alpha=0.25)
    save(fig, "fig2_hi_coverage")


def fig3_fsm_fe() -> None:
    df = pd.read_csv(FSM_FE)
    median = float(df["relative_error_pct"].median())
    p95 = float(df["relative_error_pct"].quantile(0.95))
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.7))
    axes[0].scatter(df["fe_first_factor_n"], df["fsm_estimated_pcr_n"], s=42, color="#4C78A8", edgecolor="black", linewidth=0.4)
    lo = min(df["fe_first_factor_n"].min(), df["fsm_estimated_pcr_n"].min())
    hi = max(df["fe_first_factor_n"].max(), df["fsm_estimated_pcr_n"].max())
    axes[0].plot([lo, hi], [lo, hi], color="#222222", linestyle="--", linewidth=1.0)
    axes[0].text(lo * 1.15, lo * 1.45, "1:1 line", fontsize=8, rotation=32, color="#222222")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("CalculiX first factor (N)")
    axes[0].set_ylabel("pyCUFSM critical load estimate (N)")
    axes[0].set_title("Parity")
    axes[0].grid(alpha=0.25, which="both")
    err_sorted = df.sort_values("relative_error_pct", ascending=False)
    axes[1].bar(range(len(err_sorted)), err_sorted["relative_error_pct"], color="#4C78A8")
    axes[1].axhline(8.0, color="#D65F5F", linestyle="--", linewidth=1.1, label="p95 gate")
    axes[1].axhline(3.0, color="#54A24B", linestyle=":", linewidth=1.1, label="median gate")
    axes[1].set_xlabel("Numerical-check cases sorted by error")
    axes[1].set_ylabel("Relative error (%)")
    axes[1].set_title(f"median={median:.2f}%, p95={p95:.2f}%")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)
    save(fig, "fig3_hi_fsm_fe")


def fig4_ratio_map() -> None:
    df = pd.read_parquet(ATLAS)
    ratio = df["coupled_to_isolated_ratio"].astype(float)
    below = df[ratio < 1.0]
    values = np.log10(ratio.clip(lower=1e-3, upper=10.0))
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), gridspec_kw={"width_ratios": [1.55, 1.0]}, constrained_layout=True)

    sc = axes[0].scatter(
        df["b_f_over_t_f"],
        df["h_w_over_t_w"],
        c=values,
        s=5,
        cmap="viridis",
        alpha=0.42,
        linewidth=0,
    )
    axes[0].scatter(
        below["b_f_over_t_f"],
        below["h_w_over_t_w"],
        facecolors="none",
        edgecolors="#D62728",
        s=22,
        linewidth=0.8,
        label=r"$R_{\mathrm{FI}}<1$",
    )
    cbar = fig.colorbar(sc, ax=axes[0], pad=0.015)
    cbar.set_label(r"$\log_{10} R_{\mathrm{FI}}$")
    axes[0].set_xlabel(r"$b_f/t_f$")
    axes[0].set_ylabel(r"$h_w/t_w$")
    axes[0].set_title("(a) Atlas projection and below-unity cases", fontsize=10)
    axes[0].grid(alpha=0.18)
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")

    categories = [
        (r"$R_{\mathrm{FI}}<1.0$", ratio < 1.0, "#D62728"),
        (r"$1.0\leq R_{\mathrm{FI}}<1.5$", (ratio >= 1.0) & (ratio < 1.5), "#94A3B8"),
        (r"$1.5\leq R_{\mathrm{FI}}<2.0$", (ratio >= 1.5) & (ratio < 2.0), "#F58518"),
        (r"$R_{\mathrm{FI}}\geq2.0$", ratio >= 2.0, "#54A24B"),
    ]
    labels = [r"$<1.0$", r"$1.0$--$1.5$", r"$1.5$--$2.0$", r"$\geq2.0$"]
    percentages = [float(item[1].mean() * 100.0) for item in categories]
    colors = [item[2] for item in categories]
    bars = axes[1].bar(range(len(labels)), percentages, color=colors, edgecolor="#333333", linewidth=0.5)
    for bar, pct_value in zip(bars, percentages):
        axes[1].text(bar.get_x() + bar.get_width() / 2, pct_value + 1.2, f"{pct_value:.1f}%", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(range(len(labels)))
    axes[1].set_xticklabels(labels, rotation=25, ha="right")
    axes[1].set_ylabel("Atlas share (%)", labelpad=8)
    axes[1].set_ylim(0, max(percentages) + 10.0)
    axes[1].set_title("(b) Ratio classes", fontsize=10)
    axes[1].grid(axis="y", alpha=0.22)
    fig.suptitle("Coupled-section local branch relative to isolated-plate baseline", fontsize=12)
    save(fig, "fig4_hi_ratio_map")


def fig5_boundary() -> None:
    atlas = pd.read_parquet(ATLAS)
    accepted = pd.read_csv(FSM_FE)
    boundary = pd.read_csv(BOUNDARY) if BOUNDARY.exists() else pd.DataFrame()
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8))
    mode_colors = {"member-scale/global-like": "#4C78A8", "short-wave/local": "#F58518", "ambiguous-transition": "#B279A2"}
    for mode, part in atlas.groupby("conservative_mode_label"):
        axes[0].scatter(part["L_over_H"], part["min_half_wavelength_over_L"], s=4, alpha=0.25, color=mode_colors.get(mode, "#999999"), label=mode)
    axes[0].axvline(12, color="#334155", linestyle="--", linewidth=1.0)
    axes[0].set_xlabel(r"$L/H$")
    axes[0].set_ylabel("critical half-wavelength / L")
    axes[0].set_title("Descriptive mode labels")
    axes[0].legend(frameon=False, fontsize=7)
    axes[0].grid(alpha=0.25)

    axes[1].scatter(accepted["case_id"].index, accepted["relative_error_pct"], color="#4C78A8", s=30, label="accepted domain")
    if not boundary.empty:
        high = boundary[boundary["relative_error_pct"] > 8.0]
        axes[1].scatter(range(len(accepted), len(accepted) + len(high)), high["relative_error_pct"], color="#D65F5F", s=34, label="excluded short-member checks")
    axes[1].axhline(8, color="#D65F5F", linestyle="--", linewidth=1.0)
    axes[1].set_ylabel("FSM-vs-FE error (%)")
    axes[1].set_xlabel("Numerical-check/boundary cases")
    axes[1].set_title("Numerical-check boundary")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)
    save(fig, "fig5_hi_boundary")


def main() -> int:
    fig1_mechanism()
    fig2_coverage()
    fig3_fsm_fe()
    fig4_ratio_map()
    fig5_boundary()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
