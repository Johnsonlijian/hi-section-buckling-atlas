"""Run a small CalculiX mesh-convergence check for representative H/I cases."""

from __future__ import annotations

import csv
import subprocess
from pathlib import Path

import pandas as pd

from t16_generate_calculix_shell_decks import CCX, MeshBuilder, Node, n_len
from t17_run_calculix_shell_subset import parse_first_buckling_factor


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "validation" / "hi_only" / "hi_fe_subset_plan_v2.csv"
FSM_FE = ROOT / "validation" / "hi_only" / "fsm_vs_fe_v2" / "fsm_vs_fe.csv"
OUT = ROOT / "validation" / "hi_only" / "mesh_convergence"
DECKS = OUT / "decks"
RUNS = OUT / "runs"
TABLE_DIR = ROOT / "submission" / "tws_hi" / "tables"


LEVELS = {
    "coarse": {"width_div": 6, "length_scale": 0.65},
    "medium": {"width_div": 10, "length_scale": 1.0},
    "fine": {"width_div": 16, "length_scale": 1.5},
}


def select_cases(plan: pd.DataFrame, fsm_fe: pd.DataFrame) -> pd.DataFrame:
    merged = plan.merge(fsm_fe[["case_id", "relative_error_pct"]], on="case_id", how="left")
    picks: list[str] = []
    criteria = [
        merged.sort_values("L_over_H").iloc[0],
        merged.sort_values("L_over_H").iloc[-1],
        merged.sort_values("h_w_over_t_w").iloc[-1],
        merged.sort_values("b_f_over_t_f").iloc[-1],
        merged.iloc[(merged["relative_error_pct"] - merged["relative_error_pct"].median()).abs().argsort().iloc[0]],
    ]
    for row in criteria:
        case_id = str(row["case_id"])
        if case_id not in picks:
            picks.append(case_id)
    if len(picks) < 5:
        for case_id in merged.sort_values("relative_error_pct", ascending=False)["case_id"]:
            if case_id not in picks:
                picks.append(str(case_id))
            if len(picks) == 5:
                break
    return merged[merged["case_id"].isin(picks)].copy()


def build_h_i(row: pd.Series, *, width_div: int, length_scale: float) -> tuple[MeshBuilder, dict[str, float]]:
    h = float(row.H_mm)
    b = float(row.B_mm)
    tw = float(row.t_w_mm)
    tf = float(row.t_f_mm)
    length = float(row.L_mm)
    base_nl = n_len(length, h)
    nl = max(8, int(round(base_nl * length_scale)))
    mesh = MeshBuilder()
    mesh.add_panel(
        name="WEB",
        origin=Node(0.0, 0.0, -h / 2.0),
        axis_width=(0.0, 0.0, 1.0),
        axis_length=(0.0, 1.0, 0.0),
        width=h,
        length=length,
        n_width=width_div,
        n_length=nl,
    )
    mesh.add_panel(
        name="TOP_FLANGE",
        origin=Node(-b / 2.0, 0.0, h / 2.0),
        axis_width=(1.0, 0.0, 0.0),
        axis_length=(0.0, 1.0, 0.0),
        width=b,
        length=length,
        n_width=width_div,
        n_length=nl,
    )
    mesh.add_panel(
        name="BOTTOM_FLANGE",
        origin=Node(-b / 2.0, 0.0, -h / 2.0),
        axis_width=(1.0, 0.0, 0.0),
        axis_length=(0.0, 1.0, 0.0),
        width=b,
        length=length,
        n_width=width_div,
        n_length=nl,
    )
    return mesh, {"WEB": tw, "TOP_FLANGE": tf, "BOTTOM_FLANGE": tf}


def write_deck(row: pd.Series, level: str, config: dict[str, float | int]) -> tuple[Path, int, int]:
    case_id = str(row.case_id)
    mesh, thickness = build_h_i(row, width_div=int(config["width_div"]), length_scale=float(config["length_scale"]))
    length = float(row.L_mm)
    y0_nodes = [node_id for node_id, node in enumerate(mesh.nodes, start=1) if abs(node.y) < 1e-7]
    yL_nodes = [node_id for node_id, node in enumerate(mesh.nodes, start=1) if abs(node.y - length) < 1e-6]
    reference_force = -1.0 / len(yL_nodes)
    deck_name = f"{case_id}_{level}"
    path = DECKS / f"{deck_name}.inp"
    lines = [f"** Mesh convergence deck for {case_id} ({level})", "*NODE"]
    for node_id, node in enumerate(mesh.nodes, start=1):
        lines.append(f"{node_id}, {node.x:.8g}, {node.y:.8g}, {node.z:.8g}")
    elem_id = 1
    for set_name, elems in mesh.elements_by_set.items():
        lines.append(f"*ELEMENT, TYPE=S4, ELSET={set_name}")
        for elem in elems:
            lines.append(f"{elem_id}, {elem[0]}, {elem[1]}, {elem[2]}, {elem[3]}")
            elem_id += 1
    lines.extend(["*MATERIAL, NAME=STEEL", "*ELASTIC", "210000., 0.3"])
    for set_name, t in thickness.items():
        lines.extend([f"*SHELL SECTION, ELSET={set_name}, MATERIAL=STEEL", f"{t:.8g}"])
    lines.append("*BOUNDARY")
    for node_id in y0_nodes:
        lines.append(f"{node_id}, 1, 6, 0.")
    lines.extend(["*STEP", "*BUCKLE", "5", "*CLOAD"])
    for node_id in yL_nodes:
        lines.append(f"{node_id}, 2, {reference_force:.12g}")
    lines.extend(["*NODE FILE", "U", "*END STEP", ""])
    path.write_text("\n".join(lines), encoding="utf-8")
    return path, len(mesh.nodes), elem_id - 1


def run_deck(deck: Path) -> tuple[int, float | None]:
    case_name = deck.stem
    case_dir = RUNS / case_name
    case_dir.mkdir(parents=True, exist_ok=True)
    (case_dir / deck.name).write_text(deck.read_text(encoding="utf-8"), encoding="utf-8")
    completed = subprocess.run(
        [str(CCX), "-i", case_name],
        cwd=case_dir,
        text=True,
        capture_output=True,
        timeout=420,
    )
    (case_dir / "stdout.txt").write_text(completed.stdout, encoding="utf-8", errors="replace")
    (case_dir / "stderr.txt").write_text(completed.stderr, encoding="utf-8", errors="replace")
    return completed.returncode, parse_first_buckling_factor(case_dir / f"{case_name}.dat")


def table_tex(summary: pd.DataFrame) -> str:
    rows = "\n".join(
        f"{row.case_id} & {row.coarse_factor_n:.3g} & {row.medium_factor_n:.3g} & {row.fine_factor_n:.3g} & {row.medium_fine_diff_pct:.2f} \\\\"
        for row in summary.itertuples(index=False)
    )
    return (
        "\\begin{table}[!htbp]\n"
        "\\centering\n"
        "\\caption{Shell finite-element mesh-convergence check for five representative H/I numerical-check cases. The medium mesh is the shell-FE mesh used in the 30-case gate.}\n"
        "\\label{tab:mesh-convergence}\n"
        "\\begin{tabular}{lrrrr}\n"
        "\\toprule\n"
        "Case & Coarse (N) & Medium (N) & Fine (N) & Medium--fine diff. (\\%) \\\\\n"
        "\\midrule\n"
        f"{rows}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )


def markdown_table(summary: pd.DataFrame) -> str:
    columns = [
        "case_id",
        "L_over_H",
        "h_w_over_t_w",
        "b_f_over_t_f",
        "coarse_factor_n",
        "medium_factor_n",
        "fine_factor_n",
        "medium_fine_diff_pct",
    ]
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    lines = [header, sep]
    for row in summary[columns].itertuples(index=False):
        vals = []
        for value in row:
            if isinstance(value, float):
                vals.append(f"{value:.4g}")
            else:
                vals.append(str(value))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> int:
    if not CCX.exists():
        raise FileNotFoundError(CCX)
    DECKS.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    plan = pd.read_csv(PLAN)
    fsm_fe = pd.read_csv(FSM_FE)
    selected = select_cases(plan, fsm_fe)
    rows: list[dict[str, object]] = []
    for _, row in selected.iterrows():
        for level, config in LEVELS.items():
            deck, node_count, element_count = write_deck(row, level, config)
            returncode, factor = run_deck(deck)
            rows.append(
                {
                    "case_id": row.case_id,
                    "level": level,
                    "returncode": returncode,
                    "first_factor_n": factor,
                    "node_count": node_count,
                    "element_count": element_count,
                    "L_over_H": row.L_over_H,
                    "h_w_over_t_w": row.h_w_over_t_w,
                    "b_f_over_t_f": row.b_f_over_t_f,
                }
            )
    raw = pd.DataFrame(rows)
    raw.to_csv(OUT / "mesh_convergence_raw.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    summary_rows: list[dict[str, object]] = []
    for case_id, part in raw.groupby("case_id"):
        vals = {row.level: float(row.first_factor_n) for row in part.itertuples(index=False)}
        medium_fine = abs(vals["medium"] - vals["fine"]) / max(abs(vals["fine"]), 1e-12) * 100.0
        coarse_medium = abs(vals["coarse"] - vals["medium"]) / max(abs(vals["medium"]), 1e-12) * 100.0
        meta = part.iloc[0]
        summary_rows.append(
            {
                "case_id": case_id,
                "L_over_H": float(meta["L_over_H"]),
                "h_w_over_t_w": float(meta["h_w_over_t_w"]),
                "b_f_over_t_f": float(meta["b_f_over_t_f"]),
                "coarse_factor_n": vals["coarse"],
                "medium_factor_n": vals["medium"],
                "fine_factor_n": vals["fine"],
                "coarse_medium_diff_pct": coarse_medium,
                "medium_fine_diff_pct": medium_fine,
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values("case_id")
    summary.to_csv(OUT / "mesh_convergence_summary.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    (OUT / "mesh_convergence_summary.md").write_text(
        "\n".join(
            [
                "# H/I Mesh Convergence Summary",
                "",
                f"Representative cases: {len(summary)}.",
                f"Maximum medium-fine difference: {summary['medium_fine_diff_pct'].max():.3f} percent.",
                f"Median medium-fine difference: {summary['medium_fine_diff_pct'].median():.3f} percent.",
                "",
                markdown_table(summary),
                "",
            ]
        ),
        encoding="utf-8",
    )
    (TABLE_DIR / "table_mesh_convergence.tex").write_text(table_tex(summary), encoding="utf-8")
    return 0 if (raw["returncode"] == 0).all() else 2


if __name__ == "__main__":
    raise SystemExit(main())
