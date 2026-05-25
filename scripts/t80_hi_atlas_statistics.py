"""Generate atlas statistics, sensitivity summaries, and manuscript tables."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ATLAS = ROOT / "data_processed" / "h_i_buckling_atlas.parquet"
FSM_FE = ROOT / "validation" / "hi_only" / "fsm_vs_fe_v2" / "fsm_vs_fe.csv"
BOUNDARY = ROOT / "validation" / "hi_only" / "fsm_vs_fe" / "fsm_vs_fe.csv"
OUT = ROOT / "submission" / "tws_hi" / "tables"


FEATURES = ["h_w_over_t_w", "b_f_over_t_f", "B_over_H", "L_over_H", "t_f_over_t_w"]


def pct(value: float) -> str:
    return f"{value:.1f}\\%"


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def atlas_summary(df: pd.DataFrame, fsm_fe: pd.DataFrame) -> dict[str, float | int]:
    ratio = df["coupled_to_isolated_ratio"].astype(float)
    mode_counts = df["conservative_mode_label"].value_counts(normalize=True).to_dict()
    return {
        "cases": int(len(df)),
        "lhs_cases": int((df["sample_stage"] == "main_lhs").sum()),
        "adaptive_cases": int((df["sample_stage"] == "adaptive_plate_boundary").sum()),
        "validation_cases": int(len(fsm_fe)),
        "fe_median_error_pct": float(fsm_fe["relative_error_pct"].median()),
        "fe_p95_error_pct": float(fsm_fe["relative_error_pct"].quantile(0.95)),
        "ratio_min": float(ratio.min()),
        "ratio_p05": float(ratio.quantile(0.05)),
        "ratio_median": float(ratio.median()),
        "ratio_p95": float(ratio.quantile(0.95)),
        "ratio_max": float(ratio.max()),
        "ratio_lt_1_pct": float((ratio < 1.0).mean() * 100.0),
        "ratio_1_1p5_pct": float(((ratio >= 1.0) & (ratio <= 1.5)).mean() * 100.0),
        "ratio_gt_2_pct": float((ratio > 2.0).mean() * 100.0),
        "short_wave_pct": float(mode_counts.get("short-wave/local", 0.0) * 100.0),
        "member_scale_pct": float(mode_counts.get("member-scale/global-like", 0.0) * 100.0),
        "ambiguous_pct": float(mode_counts.get("ambiguous-transition", 0.0) * 100.0),
    }


def table_atlas_summary(stats: dict[str, float | int]) -> str:
    rows = [
        ("Atlas cases", f"{int(stats['cases'])}"),
        ("Latin-hypercube cases", f"{int(stats['lhs_cases'])}"),
        ("Adaptive cases", f"{int(stats['adaptive_cases'])}"),
        ("Shell-FE numerical-check cases", f"{int(stats['validation_cases'])}"),
        ("Median FSM--FE error", pct(float(stats["fe_median_error_pct"]))),
        ("95th-percentile FSM--FE error", pct(float(stats["fe_p95_error_pct"]))),
        ("Ratio minimum", f"{float(stats['ratio_min']):.3f}"),
        ("Ratio 5th percentile", f"{float(stats['ratio_p05']):.3f}"),
        ("Ratio median", f"{float(stats['ratio_median']):.3f}"),
        ("Ratio 95th percentile", f"{float(stats['ratio_p95']):.3f}"),
        ("Ratio maximum", f"{float(stats['ratio_max']):.3f}"),
        ("Ratio $<1.0$", pct(float(stats["ratio_lt_1_pct"]))),
        ("Ratio $1.0$--$1.5$", pct(float(stats["ratio_1_1p5_pct"]))),
        ("Ratio $>2.0$", pct(float(stats["ratio_gt_2_pct"]))),
        ("Short-wave/local label", pct(float(stats["short_wave_pct"]))),
        ("Member-scale/global-like label", pct(float(stats["member_scale_pct"]))),
        ("Ambiguous-transition label", pct(float(stats["ambiguous_pct"]))),
    ]
    body = "\n".join(f"{metric} & {value} \\\\" for metric, value in rows)
    return (
        "\\begin{table}[!htbp]\n"
        "\\centering\n"
        "\\caption{Summary of the H/I-section shell-FE numerical gate and atlas statistics. The ratio is the short-wave finite-strip critical stress divided by the lower isolated web or flange plate baseline.}\n"
        "\\label{tab:atlas-summary}\n"
        "\\begin{tabular}{lr}\n"
        "\\toprule\n"
        "Metric & Value \\\\\n"
        "\\midrule\n"
        f"{body}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )


def sensitivity(df: pd.DataFrame) -> pd.DataFrame:
    clean = df[FEATURES + ["coupled_to_isolated_ratio"]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    clean["log_ratio"] = np.log(clean["coupled_to_isolated_ratio"].clip(lower=1e-6))
    y = clean["log_ratio"].to_numpy()
    x_raw = clean[FEATURES].to_numpy(dtype=float)
    x = (x_raw - x_raw.mean(axis=0)) / x_raw.std(axis=0)
    y_std = (y - y.mean()) / y.std()
    coef, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y_std, rcond=None)
    spearman = clean[FEATURES + ["log_ratio"]].corr(method="spearman")["log_ratio"].drop("log_ratio")
    out = pd.DataFrame(
        {
            "feature": FEATURES,
            "spearman_rho": [float(spearman[f]) for f in FEATURES],
            "standardized_linear_coef": [float(v) for v in coef[1:]],
            "abs_spearman": [abs(float(spearman[f])) for f in FEATURES],
        }
    ).sort_values("abs_spearman", ascending=False)
    return out


def table_sensitivity(sens: pd.DataFrame) -> str:
    rows = "\n".join(
        f"${row.feature.replace('_over_', '/').replace('_', '')}$ & {row.spearman_rho:.3f} & {row.standardized_linear_coef:.3f} \\\\"
        for row in sens.itertuples(index=False)
    )
    return (
        "\\begin{table}[!htbp]\n"
        "\\centering\n"
        "\\caption{Geometry sensitivity of the log coupled-section/isolated-plate ratio. Spearman correlation is non-parametric; the standardized coefficient is from a linear model fitted to standardized inputs and log-ratio response.}\n"
        "\\label{tab:sensitivity}\n"
        "\\begin{tabular}{lrr}\n"
        "\\toprule\n"
        "Parameter & Spearman $\\rho$ & Standardized coefficient \\\\\n"
        "\\midrule\n"
        f"{rows}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )


def table_practical_interpretation() -> str:
    rows = [
        (
            "$R_{\\mathrm{FI}}<1.0$",
            "Coupled local branch lower than the isolated-plate baseline",
            "Use FSM or shell checking; do not treat the isolated minimum as a guaranteed lower-envelope reference",
        ),
        (
            "$1.0\\leq R_{\\mathrm{FI}}<1.5$",
            "Near-baseline response",
            "Use as a reasonable preliminary elastic reference, within the declared H/I domain",
        ),
        (
            "$1.5\\leq R_{\\mathrm{FI}}<2.0$",
            "Moderate discrepancy",
            "Do not convert the elastic gap into strength reserve without nonlinear evidence",
        ),
        (
            "$R_{\\mathrm{FI}}\\geq2.0$",
            "Large discrepancy",
            "Treat as a modelling-difference flag, not a code-reduction rule or resistance factor",
        ),
    ]
    body = "\n".join(" & ".join(row) + " \\\\" for row in rows)
    return (
        "\\begin{table}[!htbp]\n"
        "\\centering\n"
        "\\caption{Practical interpretation of the coupled-section/isolated-plate ratio. The entries are elastic screening guidance only and are not design resistance rules.}\n"
        "\\label{tab:practical-interpretation}\n"
        "\\footnotesize\n"
        "\\renewcommand{\\arraystretch}{1.12}\n"
        "\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{0.20\\linewidth}>{\\raggedright\\arraybackslash}p{0.28\\linewidth}>{\\raggedright\\arraybackslash}p{0.40\\linewidth}@{}}\n"
        "\\toprule\n"
        "Ratio range & Elastic interpretation & Practical use boundary \\\\\n"
        "\\midrule\n"
        f"{body}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )


def boundary_table() -> str:
    if not BOUNDARY.exists():
        return ""
    df = pd.read_csv(BOUNDARY)
    worst = df.sort_values("relative_error_pct", ascending=False).head(5)
    rows = "\n".join(
        f"{row.case_id} & {row.relative_error_pct:.2f} & {row.fe_first_factor_n:.3g} & {row.fsm_estimated_pcr_n:.3g} \\\\"
        for row in worst.itertuples(index=False)
    )
    return (
        "\\begin{table}[!htbp]\n"
        "\\centering\n"
        "\\caption{Largest errors in the preliminary H/I numerical check that included short-member boundary cases. These cases motivated the final $L/H=12$ lower bound and are not used as atlas evidence.}\n"
        "\\label{tab:excluded-boundary}\n"
        "\\begin{tabular}{lrrr}\n"
        "\\toprule\n"
        "Case & Error (\\%) & Shell FE factor (N) & FSM estimate (N) \\\\\n"
        "\\midrule\n"
        f"{rows}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(ATLAS)
    fsm_fe = pd.read_csv(FSM_FE)
    stats = atlas_summary(df, fsm_fe)
    sens = sensitivity(df)

    write_text(OUT / "table_atlas_summary.tex", table_atlas_summary(stats))
    write_text(OUT / "table_sensitivity.tex", table_sensitivity(sens))
    write_text(OUT / "table_practical_interpretation.tex", table_practical_interpretation())
    write_text(OUT / "table_excluded_boundary.tex", boundary_table())
    sens.to_csv(OUT / "sensitivity_summary.csv", index=False)
    write_text(OUT / "atlas_statistics.json", json.dumps(stats, indent=2, sort_keys=True))
    write_text(
        OUT / "atlas_statistics.md",
        "\n".join(
            [
                "# H/I Atlas Statistics",
                "",
                f"Cases: {stats['cases']}",
                f"Numerical-check median error: {stats['fe_median_error_pct']:.3f} percent",
                f"Numerical-check p95 error: {stats['fe_p95_error_pct']:.3f} percent",
                f"Ratio < 1.0: {stats['ratio_lt_1_pct']:.2f} percent",
                f"Ratio 1.0-1.5: {stats['ratio_1_1p5_pct']:.2f} percent",
                f"Ratio > 2.0: {stats['ratio_gt_2_pct']:.2f} percent",
                "",
                "Sensitivity ranking:",
                *[
                    f"- {row.feature}: Spearman rho {row.spearman_rho:.3f}, standardized coefficient {row.standardized_linear_coef:.3f}"
                    for row in sens.itertuples(index=False)
                ],
                "",
            ]
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
