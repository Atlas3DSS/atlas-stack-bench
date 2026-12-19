import json
import pathlib
import sys
import unittest
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import atlas_stack_bench as asb


class TestAtlasStackBench(unittest.TestCase):
    def test_t1_exact_rational_conservation_and_cas(self):
        led = asb.ExactRationalLedger({"X": "1/3", "Y": "2/3"})
        self.assertEqual(led.total_mass(), Fraction(1))
        ok, _ = led.apply_tx(0, "X", "Y", "1/6")
        self.assertTrue(ok)
        self.assertEqual(led.total_mass(), Fraction(1))
        ok_stale, err = led.apply_tx(0, "X", "Y", "1/6")
        self.assertFalse(ok_stale)
        self.assertEqual(err, "CAS_VERSION_MISMATCH")

    def test_t1_atomic_pvs_no_hyphen_collision(self):
        headers = ["DEF ALPHA-1001", "DEF ALPHA-1002", "DEF BETA-1001"]
        idx, sc = asb.atomic_pvs_route(headers, "Retrieve BETA-1001 code")
        self.assertEqual(idx, 2)
        self.assertGreater(sc, 0.0)

    def test_t2_omniscience_and_bluff_xor(self):
        self.assertEqual(asb.omniscience_index(["CORRECT", "ABSTAIN", "INCORRECT", "CORRECT"]), 25.0)
        self.assertEqual(asb.bluff_xor_distance(b"\xaa" * 144, b"\xaa" * 144), 0.0)
        self.assertEqual(asb.bluff_xor_distance(b"\xaa" * 144, b"\x55" * 144), 1.0)
        with self.assertRaises(ValueError):
            asb.bluff_xor_distance(b"\x00" * 10, b"\x00" * 10)

    def test_t3_kappa_and_pareto(self):
        k_small = asb.exp9_kappa_hat(0.8, 1.0, 512, 4, 1, 0.35, 4)
        k_big = asb.exp9_kappa_hat(35.0, 4.5, 32768, 256, 2, 1.0, 1)
        self.assertLess(k_small, k_big)
        p = asb.pareto_efficiency(0.8, 2000, 500.0)
        self.assertAlmostEqual(p["acc_per_1k_out_toks"], 0.4)
        self.assertAlmostEqual(p["acc_per_kj"], 1.6)

    def test_t4_watertight_and_nonabelian(self):
        tet = [(0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0)]
        self.assertTrue(asb.check_triangle_mesh_watertight(tet)["watertight"])
        self.assertFalse(asb.check_triangle_mesh_watertight(tet[:-1])["watertight"])
        p1, p2 = (1, 2, 0, 3, 4), (0, 2, 1, 3, 4)
        self.assertNotEqual(asb.s5_compose(p1, p2), asb.s5_compose(p2, p1))

    def test_t5_exact_mcnemar_and_wilson(self):
        r = asb.score_paired_unconditional([False] * 12, [True] * 12)
        self.assertLess(r["mcnemar_exact_p"], 0.001)
        lo, hi = asb.wilson_95_ci(12, 12)
        self.assertGreater(lo, 0.7)
        self.assertEqual(hi, 1.0)

    def test_full_smoke(self):
        res = asb.run_smoke(None)
        self.assertTrue(res["all_passed"])

    def test_bundled_evidence_integrity(self):
        ev = ROOT / "evidence"
        p89 = json.loads((ev / "p89_remake_qwen35_4b.json").read_text())
        cb = json.loads((ev / "concept_blobs_qwen35_4b.json").read_text())
        b3 = json.loads((ev / "beat3_sm70_v2_results.json").read_text())
        self.assertEqual(p89["p89_audit"]["flagged_dead_count"], 43)
        self.assertEqual(p89["p89_audit"]["flagged_dead_with_negative_cos_inhibitory"], 33)
        self.assertAlmostEqual(cb["falsifier_f2_duplicate_instance_collapse"]["socp_component_cos_x1_vs_x2_mean"], 1.0, places=5)
        self.assertEqual(cb["falsifier_f2_duplicate_instance_collapse"]["socp_distinct_dual_bind_acc"], 0.0)
        self.assertTrue(b3["nvml_ok"])


if __name__ == "__main__":
    unittest.main()
