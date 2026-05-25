"""Generate representative pyCUFSM signature curves for the H/I manuscript."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pycufsm.fsm import strip_new


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = ROOT / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from t15_run_pycufsm_subset import E_MPA, FY_MPA, NU, h_i_geometry, make_lengths, prop2_new  # noqa: E402


ATLAS = ROOT / "data_processed" / "h_i_buckling_atlas.parquet"
FIG_DIR = ROOT / "submission" / "tws_hi" / "figures"
TABLE_DIR = ROOT / "submission" / "tws_hi" / "tables"


def select_representatives(df: pd.DataFrame) -> pd.DataFrame:
    ratio = df["coupled_to_isolated_ratio"].astype(float)
    short_wave = df[df["conservative_mode_label"] == "short-wave/local"]
    short_wave_idx = int(short_wave["coupled_to_isolated_ratio"].idxmax()) if not short_wave.empty else int(ratio.idxmax())
    selectors = [
        ("Below unity", ratio.idxmin()),
        ("Near unity", (ratio - 1.0).abs().idxmin()),
        ("Local-governing", short_wave_idx),
        ("High ratio", ratio.idxmax()),
    ]
    rows = []
    used: set[int] = set()
    for label, idx in selectors:
        if int(idx) in used:
            continue
        row = df.loc[idx].copy()
        row["representative_label"] = label
        rows.append(row)
        used.add(int(idx))
    return pd.DataFrame(rows)


def signature_curve(row: pd.Series) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    nodes, elements = h_i_geometry(row)
    sect_props = prop2_new(nodes=nodes, elements=elements)
    lengths = make_lengths(row, n=80)
    props = {"steel": {"E": E_MPA, "nu": NU}}
    area = float(sect_props["A"])
    ref_load = area * FY_MPA
    signature, curve, shapes, nodes_stressed, lengths_out = strip_new(
        props=props,
        nodes=nodes,
        elements=elements,
        lengths=lengths,
        forces={
            "P": ref_load,
            "Mxx": 0,
            "Myy": 0,
            "M11": 0,
            "M22": 0,
            "restrain": False,
            "offset": None,
        },
        analysis_config={"B_C": "S-S", "n_eigs": 10},
        sect_props=sect_props,
    )
    lengths_out = np.asarray(lengths_out, dtype=float)
    signature = np.asarray(signature, dtype=float)
    stress = signature * ref_load / area
    h = float(row["H_mm"])
    local_mask = lengths_out <= min(4.0 * h, float(row["L_mm"]))
    local_idx = int(np.nanargmin(np.where(local_mask, signature, np.nan)))
    gov_idx = int(np.nanargmin(signature))
    return lengths_out / h, stress, float(lengths_out[local_idx] / h), float(stress[local_idx]), float(lengths_out[gov_idx] / h)


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(ATLAS)
    reps = select_representatives(df)
    reps[
        [
            "case_id",
            "representative_label",
            "h_w_over_t_w",
            "b_f_over_t_f",
            "B_over_H",
            "L_over_H",
            "t_f_over_t_w",
            "coupled_to_isolated_ratio",
            "conservative_mode_label",
        ]
    ].to_csv(TABLE_DIR / "representative_signature_cases.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.2), sharex=False, sharey=False)
    axes = axes.ravel()
    for ax, row in zip(axes, reps.itertuples(index=False)):
        row_series = pd.Series(row._asdict())
        x, y, local_x, local_y, gov_x = signature_curve(row_series)
        iso = float(row_series["isolated_min_sigma_cr_mpa"])
        ratio = float(row_series["coupled_to_isolated_ratio"])
        ax.plot(x, y, color="#4C78A8", linewidth=1.45, label="signature curve")
        ax.axhline(iso, color="#D65F5F", linestyle="--", linewidth=1.35, label="isolated baseline")
        ax.scatter([local_x], [local_y], color="#F58518", edgecolor="#222222", linewidth=0.4, s=34, zorder=3, label="local branch")
        ax.axvline(gov_x, color="#334155", linestyle=":", linewidth=1.0, label="governing branch")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(alpha=0.22, which="both")
        ax.set_title(str(row.representative_label), fontsize=9.4)
        ax.text(
            0.04,
            0.94,
            rf"{row.case_id}; $R_{{\mathrm{{FI}}}}={ratio:.2f}$" + "\n" + rf"$L/H={float(row.L_over_H):.1f}$",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.5,
            bbox={"facecolor": "white", "edgecolor": "#CBD5E1", "boxstyle": "round,pad=0.2", "alpha": 0.86},
        )
        ax.set_xlabel("half-wavelength / H")
        ax.set_ylabel("critical stress (MPa)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.985, 0.985), ncol=2, frameon=False, fontsize=7.8)
    fig.suptitle("Representative finite-strip signature curves and isolated-plate baselines", y=0.995, fontsize=12)
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    fig.savefig(FIG_DIR / "fig6_hi_representative_signatures.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig6_hi_representative_signatures.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
