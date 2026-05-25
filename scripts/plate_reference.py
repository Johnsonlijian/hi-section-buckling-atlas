"""Classical elastic plate-buckling reference formulas.

This module is deliberately small and transparent. It provides baseline
calculations for comparing H/I-section shell eigenvalue results against
isolated plate assumptions. It does not claim that isolated plates represent
the real flange-web junction condition.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


DEFAULT_E_MPA = 200_000.0
DEFAULT_NU = 0.30


@dataclass(frozen=True)
class PlateBucklingCase:
    """Input record for a uniaxial elastic plate-buckling baseline."""

    width: float
    thickness: float
    k: float
    elastic_modulus: float = DEFAULT_E_MPA
    poisson_ratio: float = DEFAULT_NU
    label: str = "generic_plate"


def _require_positive(name: str, value: float) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")


def plate_critical_stress(
    *,
    k: float,
    width: float,
    thickness: float,
    elastic_modulus: float = DEFAULT_E_MPA,
    poisson_ratio: float = DEFAULT_NU,
) -> float:
    """Return elastic critical stress for a compressed plate.

    Formula:

        sigma_cr = k*pi^2*E/[12*(1-nu^2)]*(t/b)^2

    Units follow `elastic_modulus`; if E is MPa, the result is MPa.
    """

    _require_positive("k", k)
    _require_positive("width", width)
    _require_positive("thickness", thickness)
    _require_positive("elastic_modulus", elastic_modulus)
    if not -1.0 < poisson_ratio < 0.5:
        raise ValueError("poisson_ratio must be in (-1, 0.5)")
    return (
        k
        * math.pi**2
        * elastic_modulus
        / (12.0 * (1.0 - poisson_ratio**2))
        * (thickness / width) ** 2
    )


def long_internal_plate_k() -> float:
    """Return k=4 for a long simply supported internal plate in compression."""

    return 4.0


def finite_internal_plate_k(length_to_width: float, max_half_waves: int = 40) -> float:
    """Approximate k for a simply supported finite plate under uniaxial compression.

    The plate is assumed simply supported on all four edges. `length_to_width`
    is a/b, where a is member length and b is plate width. The returned value
    minimizes (m/alpha + alpha/m)^2 over integer half-wave count m.
    """

    _require_positive("length_to_width", length_to_width)
    if max_half_waves < 1:
        raise ValueError("max_half_waves must be at least 1")
    alpha = length_to_width
    return min((m / alpha + alpha / m) ** 2 for m in range(1, max_half_waves + 1))


def long_outstand_plate_k_free_edge() -> float:
    """Return a common long outstand-plate k value for one free longitudinal edge.

    This value is a baseline for sensitivity checks only. The flange-web
    junction in an H/I section is not a perfectly simple supported edge, and
    the free-edge model should not be treated as a section solution.
    """

    return 0.425


def slenderness_from_yield(critical_stress: float, yield_stress: float) -> float:
    """Return sqrt(Fy/sigma_cr), a common plate slenderness normalization."""

    _require_positive("critical_stress", critical_stress)
    _require_positive("yield_stress", yield_stress)
    return math.sqrt(yield_stress / critical_stress)


def evaluate_case(case: PlateBucklingCase) -> dict[str, float | str]:
    """Evaluate a plate-buckling case and return a serializable record."""

    stress = plate_critical_stress(
        k=case.k,
        width=case.width,
        thickness=case.thickness,
        elastic_modulus=case.elastic_modulus,
        poisson_ratio=case.poisson_ratio,
    )
    return {
        "label": case.label,
        "width": case.width,
        "thickness": case.thickness,
        "k": case.k,
        "elastic_modulus": case.elastic_modulus,
        "poisson_ratio": case.poisson_ratio,
        "critical_stress": stress,
    }


def h_section_isolated_plate_baselines(
    *,
    flange_outstand_width: float,
    flange_thickness: float,
    web_clear_depth: float,
    web_thickness: float,
    elastic_modulus: float = DEFAULT_E_MPA,
    poisson_ratio: float = DEFAULT_NU,
) -> list[dict[str, float | str]]:
    """Return isolated flange/web baselines for a simplified H/I section."""

    flange_case = PlateBucklingCase(
        width=flange_outstand_width,
        thickness=flange_thickness,
        k=long_outstand_plate_k_free_edge(),
        elastic_modulus=elastic_modulus,
        poisson_ratio=poisson_ratio,
        label="flange_outstand_free_edge_long_plate",
    )
    web_case = PlateBucklingCase(
        width=web_clear_depth,
        thickness=web_thickness,
        k=long_internal_plate_k(),
        elastic_modulus=elastic_modulus,
        poisson_ratio=poisson_ratio,
        label="web_internal_ssss_long_plate",
    )
    return [evaluate_case(flange_case), evaluate_case(web_case)]

