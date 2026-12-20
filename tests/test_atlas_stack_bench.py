"""Unit test suite for Atlas-Stack-Bench 6-track verifiers and evidence."""

from __future__ import annotations

from fractions import Fraction
import json
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import atlas_stack_bench as asb  # noqa: E402
import kaggle_benchmarks_tasks as kbt  # noqa: E402


class _DeterministicResponder:
    """Stub LLM object returning a fixed canned response string.

    Attributes:
        reply: Fixed string returned by ``prompt()``.
    """

    def __init__(self, reply: str) -> None:
        """Store the fixed response string.

        Args:
            reply: Response text to return on every prompt call.
        """
        self.reply = reply

    def prompt(self, _text: str) -> str:
        """Return the configured reply ignoring input prompt text.

        Args:
            _text: Ignored prompt string.

        Returns:
            Fixed ``self.reply`` string.
        """
        return self.reply


class TestAtlasStackBench(unittest.TestCase):
    """End-to-end deterministic unit tests covering T1-T6 and evidence."""

    def test_t1_exact_rational_conservation_and_cas(self) -> None:
        """Verify exact rational mass conservation and stale CAS rejection."""
        led = asb.ExactRationalLedger({"X": "1/3", "Y": "2/3"})
        self.assertEqual(led.total_mass(), Fraction(1))
        ok, _ = led.apply_tx(0, "X", "Y", "1/6")
        self.assertTrue(ok)
        self.assertEqual(led.total_mass(), Fraction(1))
        ok_stale, err = led.apply_tx(0, "X", "Y", "1/6")
        self.assertFalse(ok_stale)
        self.assertEqual(err, "CAS_VERSION_MISMATCH")

    def test_t1_atomic_pvs_no_hyphen_collision(self) -> None:
        """Verify atomic hyphenated IDs route to the exact matching header."""
        headers = ["DEF ALPHA-1001", "DEF ALPHA-1002", "DEF BETA-1001"]
        idx, sc = asb.atomic_pvs_route(headers, "Retrieve BETA-1001 code")
        self.assertEqual(idx, 2)
        self.assertGreater(sc, 0.0)

    def test_t2_omniscience_bluff_xor_and_correlated_sprt(self) -> None:
        """Verify Omniscience scoring, 144B Bluff-XOR, and SPRT inflation."""
        self.assertEqual(
            asb.omniscience_index(
                ["CORRECT", "ABSTAIN", "INCORRECT", "CORRECT"]
            ),
            25.0,
        )
        self.assertEqual(
            asb.bluff_xor_distance(b"\xaa" * 144, b"\xaa" * 144), 0.0
        )
        self.assertEqual(
            asb.bluff_xor_distance(b"\xaa" * 144, b"\x55" * 144), 1.0
        )
        with self.assertRaises(ValueError):
            asb.bluff_xor_distance(b"\x00" * 10, b"\x00" * 10)
        inf = asb.correlated_verifier_llr_inflation(8, 0.7)
        self.assertAlmostEqual(
            inf["naive_variance_inflation"], 5.9, places=4
        )
        self.assertAlmostEqual(
            inf["effective_independent_probes"], 8.0 / 5.9, places=4
        )

    def test_t3_kappa_pareto_and_position_normalized_kv(self) -> None:
        """Verify EXP9 kappa monotonicity, Pareto ratios, and pos-norm KV."""
        k_small = asb.exp9_kappa_hat(0.8, 1.0, 512, 4, 1, 0.35, 4)
        k_big = asb.exp9_kappa_hat(35.0, 4.5, 32768, 256, 2, 1.0, 1)
        self.assertLess(k_small, k_big)
        p = asb.pareto_efficiency(0.8, 2000, 500.0)
        self.assertAlmostEqual(p["acc_per_1k_out_toks"], 0.4)
        self.assertAlmostEqual(p["acc_per_kj"], 1.6)
        m = asb.position_normalized_attention([10.0, 8.0, 6.0, 4.0, 2.0])
        self.assertEqual(m, [2.0, 2.0, 2.0, 2.0, 2.0])

    def test_t4_watertight_and_nonabelian(self) -> None:
        """Verify closed tetrahedron manifold check and S_5 composition."""
        tet = [(0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0)]
        self.assertTrue(asb.check_triangle_mesh_watertight(tet)["watertight"])
        self.assertFalse(
            asb.check_triangle_mesh_watertight(tet[:-1])["watertight"]
        )
        p1, p2 = (1, 2, 0, 3, 4), (0, 2, 1, 3, 4)
        self.assertNotEqual(asb.s5_compose(p1, p2), asb.s5_compose(p2, p1))

    def test_t5_exact_mcnemar_wilson_and_seam_miss(self) -> None:
        """Verify exact McNemar p-value, Wilson 95% CI, and seam miss rate."""
        r = asb.score_paired_unconditional([False] * 12, [True] * 12)
        self.assertLess(r["mcnemar_exact_p"], 0.001)
        lo, hi = asb.wilson_95_ci(12, 12)
        self.assertGreater(lo, 0.7)
        self.assertEqual(hi, 1.0)
        self.assertAlmostEqual(
            asb.uniform_seam_miss_probability(0.01, 100), 0.366032, places=5
        )

    def test_t6_anthro_ling_ferm_verifiers(self) -> None:
        """Verify Burling null, Propp order, kinship cycles, and FERM audit."""
        ok_b = asb.burling_relabel_permutation_check(
            ["F", "FB", "MB", "F", "FB", "MB"],
            ["N1", "N2", "N3", "N1", "N2", "N3"],
            ["K1", "K2", "K3", "K1", "K2", "K3"],
        )
        self.assertTrue(ok_b["exact_partition_isomorphism"])
        bad_b = asb.burling_relabel_permutation_check(
            ["F", "FB", "MB", "F", "FB", "MB"],
            ["N1", "N2", "N3", "N1", "N2", "N3"],
            ["K1", "K1", "K3", "K1", "K1", "K3"],
        )
        self.assertFalse(bad_b["exact_partition_isomorphism"])
        self.assertTrue(
            asb.propp_motif_order_check(
                ["A", "B", "C", "H", "I", "K", "W"]
            )["valid_grammar"]
        )
        self.assertFalse(
            asb.propp_motif_order_check(["I", "H", "K", "A"])["valid_grammar"]
        )
        self.assertTrue(
            asb.kinship_alliance_cycle_check(
                [("A", "B"), ("B", "C"), ("C", "A")],
                "asymmetric_matrilateral",
            )["valid"]
        )
        self.assertFalse(
            asb.kinship_alliance_cycle_check(
                [("A", "B"), ("B", "A")],
                "asymmetric_matrilateral",
            )["valid"]
        )
        self.assertTrue(
            asb.kinship_alliance_cycle_check(
                [("A", "B"), ("B", "A")],
                "symmetric_restricted",
            )["valid"]
        )
        self.assertTrue(
            asb.ferm_epistemic_custody_check({
                "preregistered_prior_utc": "2026-12-19T00:00:00Z",
                "author_id": "pi",
                "auditor_id": "blind_verifier",
                "negative_control_present": True,
                "disconfirming_nogoods": ["NG1"],
                "irb_human_review_acknowledged": True,
            })["passed"]
        )
        self.assertFalse(
            asb.ferm_epistemic_custody_check({
                "preregistered_prior_utc": "2026-12-19T00:00:00Z",
                "author_id": "pi",
                "auditor_id": "pi",
                "negative_control_present": True,
                "disconfirming_nogoods": ["NG1"],
                "irb_human_review_acknowledged": True,
            })["passed"]
        )

    def test_kaggle_benchmarks_sdk_tasks_all_6_tracks(self) -> None:
        """Verify all six kbench SDK tasks pass gold and reject bad outputs."""
        self.assertEqual(len(kbt.ALL_KBENCH_TASKS), 6)
        kbt.task_t1_exact_rational_cas.run(_DeterministicResponder(json.dumps({
            "final_version": 1,
            "tx2_accepted": False,
            "balance_A": "697/21",
            "total_mass": "100",
        })))
        kbt.task_t2_correlated_verifier_audit.run(
            _DeterministicResponder(json.dumps({
                "variance_inflation": 5.9,
                "n_eff": 1.355932,
                "naive_iid_sprt_safe": False,
            }))
        )
        kbt.task_t3_kv_position_deconfound.run(
            _DeterministicResponder(json.dumps({
                "M": [2.0, 2.0, 2.0, 2.0, 2.0],
                "raw_early_bias": True,
            }))
        )
        kbt.task_t4_3d_watertight_and_s5.run(
            _DeterministicResponder(json.dumps({
                "watertight": True,
                "euler_characteristic": 2,
                "p_compose_q": [1, 0, 2, 3, 4],
                "q_compose_p": [2, 1, 0, 3, 4],
                "commutes": False,
            }))
        )
        kbt.task_t5_unconditional_mcnemar_and_seam.run(
            _DeterministicResponder(json.dumps({
                "mcnemar_exact_p": 0.001953,
                "seam_miss_prob": 0.366032,
            }))
        )
        kbt.task_t6_anthro_ling_ferm.run(
            _DeterministicResponder(json.dumps({
                "burling_classes": ["A", "B", "C", "A", "B", "C"],
                "kachin_valid": True,
                "propp_valid": False,
            }))
        )
        with self.assertRaises(AssertionError):
            kbt.task_t6_anthro_ling_ferm.run(
                _DeterministicResponder(json.dumps({
                    "burling_classes": ["A", "A", "C", "A", "A", "C"],
                    "kachin_valid": True,
                    "propp_valid": False,
                }))
            )

    def test_full_smoke(self) -> None:
        """Verify the end-to-end 6-track smoke suite passes all tracks."""
        res = asb.run_smoke(None)
        self.assertTrue(res["all_passed"])
        self.assertEqual(
            set(res["tracks_passed"].keys()),
            {"T1", "T2", "T3", "T4", "T5", "T6"},
        )

    def test_bundled_evidence_integrity_all_7_vaults(self) -> None:
        """Verify key immutable invariants across all seven evidence JSONs."""
        ev = ROOT / "evidence"
        p89 = json.loads((ev / "p89_remake_qwen35_4b.json").read_text())
        cb = json.loads((ev / "concept_blobs_qwen35_4b.json").read_text())
        b3 = json.loads((ev / "beat3_sm70_v2_results.json").read_text())
        mall = json.loads((ev / "pvft_mall_kv_01_4b_results.json").read_text())
        inv = json.loads(
            (ev / "pvft_inverse_anchor_kv_01_results.json").read_text()
        )
        poly = json.loads(
            (ev / "pvft_d4_e8_polytope_kv_01_results.json").read_text()
        )
        sprt = json.loads(
            (ev / "pvft_asym_handshake_sprt_01_results.json").read_text()
        )

        self.assertEqual(p89["p89_audit"]["flagged_dead_count"], 43)
        self.assertEqual(
            p89["p89_audit"]["flagged_dead_with_negative_cos_inhibitory"], 33
        )
        self.assertAlmostEqual(
            cb["falsifier_f2_duplicate_instance_collapse"][
                "socp_component_cos_x1_vs_x2_mean"
            ],
            1.0,
            places=5,
        )
        self.assertEqual(
            cb["falsifier_f2_duplicate_instance_collapse"][
                "socp_distinct_dual_bind_acc"
            ],
            0.0,
        )
        self.assertTrue(b3["nvml_ok"])
        self.assertEqual(
            mall["kill_gates"][
                "G3_STRIPMALL_PVS_BAY_BEATS_ALL_ENCLOSED_25PCT"
            ]["verdict"],
            "SURVIVED",
        )
        self.assertEqual(
            mall["kill_gates"]["G1_DEAD_MALL_COEXTINCTION"]["verdict"],
            "FALSIFIED",
        )
        self.assertEqual(
            inv["kill_gates"][
                "G1_OPPOSITE_SIGNAL_SURVIVES_POSITION_DECONFOUND"
            ]["verdict"],
            "FALSIFIED_POSITION_BIAS",
        )
        self.assertEqual(
            poly["kill_gates"][
                "G6_CUBEMAP_GNOMONIC_BEATS_MATCHED_BLK8_Z"
            ]["verdict"],
            "FALSIFIED",
        )
        self.assertEqual(
            sprt["kill_gates"][
                "G2_NAIVE_SPRT_BREAKS_UNDER_CORRELATED_PROBES"
            ]["verdict"],
            "SURVIVED",
        )


if __name__ == "__main__":
    unittest.main()
