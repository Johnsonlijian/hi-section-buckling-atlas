"""Generate the H/I-only production atlas for the P1 manuscript."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = ROOT / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from t15_run_pycufsm_subset import E_MPA, NU, run_case  # noqa: E402


OUT_DIR = ROOT / "data_processed"
OUT_PARQUET = OUT_DIR / "h_i_buckling_atlas.parquet"
OUT_CSV = OUT_DIR / "h_i_buckling_atlas_preview.csv"
OUT_MANIFEST = OUT_DIR / "h_i_buckling_atlas_manifest.json"


def lhs(rng: random.Random, n: int, bounds: list[tuple[float, float]]) -> np.ndarray:
    cols = []
    for lo, hi in bounds:
        values = np.array([(i + rng.random()) / n for i in range(n)], dtype=float)
        rng.shuffle(values.tolist())
        # rng.shuffle on numpy list copy is useless; use permutation from random keys.
        order = sorted(range(n), key=lambda _: rng.random())
        values = values[order]
        cols.append(lo + values * (hi - lo))
    return np.column_stack(cols)


def make_case(case_id: str, h_w_over_t_w: float, b_f_over_t_f_target: float, B_over_H: float, L_over_H: float) -> dict[str, Any] | None:
    t_f_over_t_w = (B_over_H * h_w_over_t_w - 1.0) / (2.0 * b_f_over_t_f_target)
    if not 0.5 <= t_f_over_t_w <= 2.0:
        return None
    H = 300.0
    t_w = H / h_w_over_t_w
    t_f = t_f_over_t_w * t_w
    B = B_over_H * H
    b_out = (B - t_w) / 2.0
    if b_out <= 0.0 or t_f <= 0.0:
        return None
    L = L_over_H * H
    return {
        "case_id": case_id,
        "section_family": "H_I",
        "H_mm": H,
        "B_mm": B,
        "t_w_mm": t_w,
        "t_f_mm": t_f,
        "lip_D_mm": "",
        "L_mm": L,
        "h_w_over_t_w": h_w_over_t_w,
        "b_f_over_t_f": b_out / t_f,
        "B_over_H": B_over_H,
        "L_over_H": L_over_H,
        "t_f_over_t_w": t_f_over_t_w,
        "H_over_t": "",
        "D_over_B": "",
    }


def sample_main(rng: random.Random, n: int) -> list[dict[str, Any]]:
    bounds = [(10.0, 120.0), (4.0, 30.0), (0.3, 1.2), (12.0, 60.0)]
    cases: list[dict[str, Any]] = []
    batch = n
    while len(cases) < n:
        arr = lhs(rng, batch, bounds)
        for row in arr:
            case = make_case(f"HI{len(cases)+1:05d}", *map(float, row))
            if case:
                case["sample_stage"] = "main_lhs"
                cases.append(case)
                if len(cases) == n:
                    break
        batch = max(1000, n - len(cases))
    return cases


def isolated_stresses(case: dict[str, Any]) -> tuple[float, float, float]:
    coef = math.pi**2 * E_MPA / (12.0 * (1.0 - NU**2))
    H = float(case["H_mm"])
    B = float(case["B_mm"])
    tw = float(case["t_w_mm"])
    tf = float(case["t_f_mm"])
    b_out = (B - tw) / 2.0
    sigma_web = 4.0 * coef * (tw / H) ** 2
    sigma_flange = 0.425 * coef * (tf / b_out) ** 2
    return sigma_web, sigma_flange, min(sigma_web, sigma_flange)


def sample_adaptive(rng: random.Random, n: int, start_index: int) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    attempts = 0
    while len(cases) < n and attempts < n * 200:
        attempts += 1
        if attempts % 2:
            h = rng.uniform(65.0, 120.0)
            bf = rng.uniform(16.0, 30.0)
            b_h = rng.uniform(0.3, 1.2)
        else:
            h = rng.uniform(10.0, 120.0)
            bf = rng.uniform(4.0, 30.0)
            b_h = rng.uniform(0.3, 1.2)
        L_h = rng.uniform(12.0, 60.0)
        case = make_case(f"HI{start_index+len(cases)+1:05d}", h, bf, b_h, L_h)
        if not case:
            continue
        web, flange, _ = isolated_stresses(case)
        balance = max(web, flange) / max(min(web, flange), 1e-12)
        if balance <= 2.0 or h >= 80.0 or bf >= 22.0:
            case["sample_stage"] = "adaptive_plate_boundary"
            cases.append(case)
    if len(cases) < n:
        raise RuntimeError("Could not generate adaptive H/I samples")
    return cases


def enrich(case: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    merged = {**case, **result}
    area = float(result["area_mm2"])
    governing_pcr = float(result["estimated_pcr_n"])
    local_pcr = float(result["estimated_local_pcr_n"])
    sigma_governing = governing_pcr / area
    sigma_local = local_pcr / area
    sigma_web, sigma_flange, sigma_iso_min = isolated_stresses(case)
    H = float(case["H_mm"])
    L = float(case["L_mm"])
    half = float(result["min_signature_length_mm"])
    half_over_H = half / H
    half_over_L = half / L
    if half_over_L > 0.35:
        mode_label = "member-scale/global-like"
    elif half_over_H <= 4.0:
        mode_label = "short-wave/local"
    else:
        mode_label = "ambiguous-transition"
    merged.update(
        {
            "equivalent_sigma_cr_mpa": sigma_governing,
            "local_equivalent_sigma_cr_mpa": sigma_local,
            "isolated_web_sigma_cr_mpa": sigma_web,
            "isolated_flange_sigma_cr_mpa": sigma_flange,
            "isolated_min_sigma_cr_mpa": sigma_iso_min,
            "governing_to_isolated_ratio": sigma_governing / sigma_iso_min,
            "coupled_to_isolated_ratio": sigma_local / sigma_iso_min,
            "min_half_wavelength_over_H": half_over_H,
            "min_half_wavelength_over_L": half_over_L,
            "local_half_wavelength_over_H": float(result["local_signature_length_mm"]) / H,
            "conservative_mode_label": mode_label,
            "coverage_flag": "validated_domain",
        }
    )
    return merged


def main() -> int:
    rng = random.Random(20260526)
    main_cases = sample_main(rng, 5000)
    adaptive_cases = sample_adaptive(rng, 2000, len(main_cases))
    cases = main_cases + adaptive_cases
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for idx, case in enumerate(cases, start=1):
        try:
            result = run_case(pd.Series(case))
            rows.append(enrich(case, result))
        except Exception as exc:  # noqa: BLE001
            failed = {**case, "status": "failed", "error": repr(exc)}
            rows.append(failed)
            failures.append({"case_id": str(case["case_id"]), "error": repr(exc)})
        if idx % 500 == 0:
            print(f"completed {idx}/{len(cases)}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT_PARQUET, index=False)
    df.head(200).to_csv(OUT_CSV, index=False, quoting=csv.QUOTE_MINIMAL)
    ok_count = int((df["status"] == "ok").sum()) if "status" in df else 0
    manifest = {
        "n_total": int(len(df)),
        "n_success": ok_count,
        "n_failed": int(len(failures)),
        "failure_rate": float(len(failures) / max(len(df), 1)),
        "domain": "H/I only; L/H in [12,60]; elastic axial compression",
        "main_lhs_n": 5000,
        "adaptive_n": 2000,
        "seed": 20260526,
        "output": str(OUT_PARQUET.relative_to(ROOT)),
        "failures": failures[:20],
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return 0 if len(failures) / max(len(df), 1) < 0.005 else 2


if __name__ == "__main__":
    raise SystemExit(main())
