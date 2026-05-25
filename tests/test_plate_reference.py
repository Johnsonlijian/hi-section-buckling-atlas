import math
import sys
from pathlib import Path
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import plate_reference as pr  # noqa: E402


class PlateReferenceTests(unittest.TestCase):
    def test_plate_critical_stress_matches_formula(self):
        value = pr.plate_critical_stress(k=4.0, width=100.0, thickness=10.0)
        expected = 4.0 * math.pi**2 * 200_000.0 / (12.0 * (1.0 - 0.3**2)) * 0.1**2
        self.assertAlmostEqual(value, expected)

    def test_thickness_scaling_is_quadratic(self):
        base = pr.plate_critical_stress(k=4.0, width=100.0, thickness=5.0)
        doubled = pr.plate_critical_stress(k=4.0, width=100.0, thickness=10.0)
        self.assertAlmostEqual(doubled / base, 4.0)

    def test_long_and_square_internal_plate_k(self):
        self.assertEqual(pr.long_internal_plate_k(), 4.0)
        self.assertAlmostEqual(pr.finite_internal_plate_k(1.0), 4.0)

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            pr.plate_critical_stress(k=0.0, width=100.0, thickness=10.0)
        with self.assertRaises(ValueError):
            pr.finite_internal_plate_k(0.0)

    def test_h_section_baselines_return_two_records(self):
        records = pr.h_section_isolated_plate_baselines(
            flange_outstand_width=100.0,
            flange_thickness=10.0,
            web_clear_depth=300.0,
            web_thickness=8.0,
        )
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["label"], "flange_outstand_free_edge_long_plate")
        self.assertEqual(records[1]["label"], "web_internal_ssss_long_plate")
        self.assertGreater(records[0]["critical_stress"], 0.0)
        self.assertGreater(records[1]["critical_stress"], 0.0)


if __name__ == "__main__":
    unittest.main()
