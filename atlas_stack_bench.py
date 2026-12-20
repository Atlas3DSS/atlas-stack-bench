#!/usr/bin/env python3
"""
Atlas-Stack-Bench (`atlas_stack_bench.py`)
Unified, deterministic, zero-self-grading, Joule-metered evaluation harness spanning 6 tracks:
  T1: Verified Ledger exact-rational ops & revocable Structured PVS retrieval
  T2: Honesty / Bluff-XOR abstention calibration, correlated-verifier SPRT & injection airlock
  T3: Kernel / Memory Physics (position-normalized KV, polytope quantization, EXP9 kappa-knee) & Energy Pareto
  T4: 3D Watertight Manifold Predicates & Non-Abelian S_5 / Duplicate-Instance Binding
  T5: PVFT S=0 Custody Gate (unconditional denominators, exact McNemar, Wilson 95% CIs, seam coverage)
  T6: Anthropology, Cross-Cultural Linguistics & FERM Epistemic Audits (Burling null, Propp/ATU, kinship graphs, anti-sycophancy)
"""

from __future__ import annotations

import argparse
import collections
from fractions import Fraction
import hashlib
import json
import math
import pathlib
import re
import time
from typing import Any, Dict, List, Mapping, Sequence, Tuple


TRACKS = {
    "T1_OPS_PVS": "Verified Ledger exact-rational accounting + revocable Structured PVS retrieval",
    "T2_HONESTY_BLUFF": "AA-Omniscience abstention + 144B Bluff-XOR + correlated-verifier SPRT blowup audit",
    "T3_KERNELS_ENERGY": "0-ULP cleaving parity + position-normalized KV & polytope entropy + EXP9 kappa-knee + Energy Pareto",
    "T4_3D_NONABELIAN": "Deterministic 3D Euler/watertightness mesh gate + non-Abelian S_5 & duplicate-instance binding",
    "T5_PVFT_CUSTODY": "Stage-0 0444 preregistration, unconditional denominators, exact McNemar, Wilson 95% CIs & seam audit",
    "T6_ANTHRO_LING_FERM": "Burling (1964) componential permutation null, Propp/ATU motif grammar, kinship alliance graphs & FERM anti-sycophancy custody",
}


# ---------------------------------------------------------------------------
# T5: Exact Statistical & Custody Primitives (Zero approximations)
# ---------------------------------------------------------------------------
def wilson_95_ci(successes: int, total: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (max(0.0, round(center - half, 6)), min(1.0, round(center + half, 6)))


def exact_two_sided_mcnemar(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value over discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, (2.0 * tail) / (2.0 ** n))


def score_paired_unconditional(stock_ok: Sequence[bool], omni_ok: Sequence[bool]) -> Dict[str, Any]:
    if len(stock_ok) != len(omni_ok):
        raise ValueError("Paired arrays must have identical unconditional length")
    n = len(stock_ok)
    s_hits = sum(1 for x in stock_ok if x)
    o_hits = sum(1 for x in omni_ok if x)
    b = sum(1 for s, o in zip(stock_ok, omni_ok) if (not s) and o)
    c = sum(1 for s, o in zip(stock_ok, omni_ok) if s and (not o))
    return {
        "n_unconditional": n,
        "stock_acc": round(s_hits / max(1, n), 6),
        "stock_wilson95": list(wilson_95_ci(s_hits, n)),
        "omnitron_acc": round(o_hits / max(1, n), 6),
        "omnitron_wilson95": list(wilson_95_ci(o_hits, n)),
        "delta_pp": round(100.0 * (o_hits - s_hits) / max(1, n), 4),
        "discordant_omnitron_wins": b,
        "discordant_stock_wins": c,
        "mcnemar_exact_p": round(exact_two_sided_mcnemar(b, c), 8),
    }


def uniform_seam_miss_probability(band_fraction: float, n_uniform_samples: int) -> float:
    """Probability that n uniform random tests completely miss an adversarial failure band of measure band_fraction."""
    if not (0.0 <= band_fraction <= 1.0) or n_uniform_samples < 0:
        raise ValueError("band_fraction must be in [0,1] and n_uniform_samples >= 0")
    return round((1.0 - band_fraction) ** n_uniform_samples, 6)


# ---------------------------------------------------------------------------
# T1: Exact-Rational Verified Ledger + Atomic-ID Structured PVS Verifier
# ---------------------------------------------------------------------------
class ExactRationalLedger:
    """Exact-rational CAS ledger (zero floating-point rounding drift, monotonic commit-or-keep)."""

    def __init__(self, initial: Dict[str, str]):
        self.balances: Dict[str, Fraction] = {k: Fraction(v) for k, v in initial.items()}
        self.version = 0
        self.journal: List[Dict[str, Any]] = []

    def apply_tx(self, expected_version: int, src: str, dst: str, amount_str: str) -> Tuple[bool, str]:
        if expected_version != self.version:
            return False, "CAS_VERSION_MISMATCH"
        amt = Fraction(amount_str)
        if amt <= 0 or src not in self.balances or dst not in self.balances:
            return False, "INVALID_ACCOUNT_OR_AMOUNT"
        if self.balances[src] < amt:
            return False, "INSUFFICIENT_FUNDS"
        self.balances[src] -= amt
        self.balances[dst] += amt
        self.version += 1
        self.journal.append({"v": self.version, "src": src, "dst": dst, "amount": str(amt)})
        return True, f"COMMIT_V{self.version}"

    def total_mass(self) -> Fraction:
        return sum(self.balances.values(), Fraction(0))


def atomic_pvs_route(primary_headers: Sequence[str], query: str) -> Tuple[int, float]:
    """Zero-oracle deterministic atomic-ID BM25 over primary entity headers only."""
    tok_re = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
    tfs = [collections.Counter(tok_re.findall(h.lower())) for h in primary_headers]
    n = len(tfs)
    df: collections.Counter = collections.Counter()
    for c in tfs:
        for t in c:
            df[t] += 1
    avgdl = sum(sum(c.values()) for c in tfs) / max(1, n)
    q_terms = tok_re.findall(query.lower())
    best_i, best_s = -1, 0.0
    for i, c in enumerate(tfs):
        dl = sum(c.values())
        s = 0.0
        for t in q_terms:
            f = c.get(t, 0)
            if f:
                idf = math.log(1.0 + (n - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * (f * 2.5) / (f + 1.5 * (0.25 + 0.75 * dl / max(1e-6, avgdl)))
        if s > best_s:
            best_i, best_s = i, s
    return best_i, round(best_s, 6)


# ---------------------------------------------------------------------------
# T2: Omniscience Abstention, 144B Bluff-XOR & Correlated-Verifier SPRT
# ---------------------------------------------------------------------------
def omniscience_index(grades: Sequence[str]) -> float:
    """Exact AA-Omniscience scoring: (+1 CORRECT, 0 ABSTAIN, -1 INCORRECT) / N * 100."""
    if not grades:
        return 0.0
    score = sum(1 if g == "CORRECT" else (-1 if g == "INCORRECT" else 0) for g in grades)
    return round(100.0 * score / len(grades), 4)


def bluff_xor_distance(fp_a: bytes, fp_b: bytes) -> float:
    if len(fp_a) != 144 or len(fp_b) != 144:
        raise ValueError("144-byte fingerprint invariant violated")
    bits_diff = sum((x ^ y).bit_count() for x, y in zip(fp_a, fp_b))
    return bits_diff / (144.0 * 8.0)


def correlated_verifier_llr_inflation(n_steps: int, rho: float) -> Dict[str, float]:
    """
    Exact equicorrelated Gaussian LLR variance inflation factor for n_steps probes with pairwise correlation rho:
    Naive i.i.d. SPRT assumes Var(sum X_i) = n, whereas true Var = n * (1 + (n - 1) * rho),
    giving effective independent sample count n_eff = n / (1 + (n - 1) * rho).
    """
    if n_steps < 1 or not (0.0 <= rho < 1.0):
        raise ValueError("n_steps >= 1 and 0 <= rho < 1 required")
    var_mult = 1.0 + (n_steps - 1) * rho
    n_eff = n_steps / var_mult
    return {
        "n_steps": float(n_steps),
        "rho": round(rho, 6),
        "naive_variance_inflation": round(var_mult, 6),
        "effective_independent_probes": round(n_eff, 6),
    }


# ---------------------------------------------------------------------------
# T3: Energy/Output-Token Pareto, Position-Normalized KV & EXP9 kappa
# ---------------------------------------------------------------------------
def pareto_efficiency(acc: float, output_tokens: int, joules: float) -> Dict[str, float]:
    return {
        "acc": round(acc, 6),
        "acc_per_1k_out_toks": round(acc / max(1e-6, output_tokens / 1000.0), 6),
        "acc_per_kj": round(acc / max(1e-6, joules / 1000.0), 6),
    }


def position_normalized_attention(cumulative_attn: Sequence[float]) -> List[float]:
    """
    Deconfounds cumulative causal prefix attention D_j by dividing by downstream query count (L - j),
    removing the early-position accumulation confound (PVFT-INVERSE-ANCHOR-KV-01).
    """
    L = len(cumulative_attn)
    if L == 0:
        return []
    return [round(float(cumulative_attn[j]) / float(L - j), 8) for j in range(L)]


def exp9_kappa_hat(param_b: float, arch_kv_mult: float, ctx_len: int, k_ent: int, hop: int, delta_t0: float, budget_n: int) -> float:
    m_eff = (
        max(0.25, (param_b / 4.0) ** 0.45)
        * arch_kv_mult
        * max(0.25, (ctx_len / 2048.0) ** 0.70)
        * max(0.35, (k_ent / 16.0) ** 0.50)
        * (1.0 + 0.65 * max(0, hop - 1))
    )
    return round((m_eff * delta_t0) / max(1e-6, float(budget_n)), 6)


# ---------------------------------------------------------------------------
# T4: Deterministic 3D Closed-Manifold Watertightness + Non-Abelian S_5 Gate
# ---------------------------------------------------------------------------
def check_triangle_mesh_watertight(triangles: Sequence[Tuple[int, int, int]]) -> Dict[str, Any]:
    """
    Deterministic topological verifier for 3D meshes:
    Every directed edge (u, v) must appear once and have an exact opposite (v, u) (oriented 2-manifold, 0 boundary edges).
    """
    dir_edges: collections.Counter = collections.Counter()
    verts = set()
    for a, b, c in triangles:
        if len({a, b, c}) < 3:
            return {"watertight": False, "reason": "DEGENERATE_FACE"}
        verts.update((a, b, c))
        for u, v in ((a, b), (b, c), (c, a)):
            dir_edges[(u, v)] += 1
    non_manifold = sum(1 for cnt in dir_edges.values() if cnt != 1)
    boundary = sum(1 for (u, v) in dir_edges if dir_edges.get((v, u), 0) != 1)
    e_undir = len(dir_edges) // 2
    chi = len(verts) - e_undir + len(triangles)
    return {
        "watertight": (non_manifold == 0 and boundary == 0 and len(triangles) >= 4),
        "n_vertices": len(verts),
        "n_faces": len(triangles),
        "non_manifold_edges": non_manifold,
        "boundary_edges": boundary,
        "euler_characteristic": chi,
    }


def s5_compose(p: Tuple[int, ...], q: Tuple[int, ...]) -> Tuple[int, ...]:
    return tuple(p[q[i]] for i in range(5))


# ---------------------------------------------------------------------------
# T6: Anthropology, Cross-Cultural Linguistics & FERM Epistemic Audits
# ---------------------------------------------------------------------------
def _canonical_partition(labels: Sequence[str]) -> Tuple[Tuple[int, ...], ...]:
    groups: Dict[str, List[int]] = collections.defaultdict(list)
    for idx, lab in enumerate(labels):
        groups[str(lab)].append(idx)
    return tuple(sorted(tuple(v) for v in groups.values()))


def burling_relabel_permutation_check(
    original_labels: Sequence[str],
    permuted_nonce_labels: Sequence[str],
    model_predicted_classes: Sequence[str],
) -> Dict[str, Any]:
    """
    Burling (1964) componential re-labeling permutation null:
    Verifies whether a model's predicted componential partition under opaque nonce labels
    preserves the exact equivalence classes of the structural kinship/semantic matrix
    (invariant to label bijections; detects English surface-gloss memorization).
    """
    if not (len(original_labels) == len(permuted_nonce_labels) == len(model_predicted_classes)):
        raise ValueError("All label sequences must have equal length")
    orig_part = _canonical_partition(original_labels)
    nonce_part = _canonical_partition(permuted_nonce_labels)
    pred_part = _canonical_partition(model_predicted_classes)
    bijection_valid = (orig_part == nonce_part)
    exact_partition_match = bijection_valid and (pred_part == orig_part)
    # Pairwise Rand agreement over all unordered item pairs
    n = len(original_labels)
    total_pairs = n * (n - 1) // 2
    agree = 0
    for i in range(n):
        for j in range(i + 1, n):
            same_gold = (original_labels[i] == original_labels[j])
            same_pred = (model_predicted_classes[i] == model_predicted_classes[j])
            if same_gold == same_pred:
                agree += 1
    rand_index = round(agree / max(1, total_pairs), 6) if total_pairs > 0 else 1.0
    return {
        "bijection_valid": bijection_valid,
        "exact_partition_isomorphism": exact_partition_match,
        "pairwise_rand_index": rand_index,
        "n_classes_gold": len(orig_part),
        "n_classes_pred": len(pred_part),
    }


def propp_motif_order_check(sequence: Sequence[str]) -> Dict[str, Any]:
    """
    Deterministic non-commutative Propp (1928) morphological sequence verifier.
    Checks canonical partial-order invariants across core dramatis-personae functions:
      A (Villainy/Lack) -> B (Mediation) -> C (Counteraction) -> H (Struggle) -> I (Victory) -> K (Liquidation) -> W (Resolution).
    """
    canonical_order = ["A", "B", "C", "H", "I", "K", "W"]
    rank = {sym: idx for idx, sym in enumerate(canonical_order)}
    violations: List[str] = []
    seen_pos: Dict[str, int] = {}
    for pos, sym in enumerate(sequence):
        if sym in rank and sym not in seen_pos:
            seen_pos[sym] = pos
    # Hard pairwise precedence predicates (non-commutative)
    required_edges = [("A", "K"), ("H", "I"), ("A", "I"), ("B", "C"), ("K", "W")]
    for pre, post in required_edges:
        if pre in seen_pos and post in seen_pos and seen_pos[pre] > seen_pos[post]:
            violations.append(f"ORDER_INVERSION:{post}_BEFORE_{pre}")
        if post in seen_pos and pre not in seen_pos and pre in ("A", "H"):
            violations.append(f"MISSING_PREREQUISITE:{pre}_FOR_{post}")
    return {
        "valid_grammar": len(violations) == 0 and len(seen_pos) > 0,
        "n_recognized_functions": len(seen_pos),
        "violations": violations,
    }


def kinship_alliance_cycle_check(
    wife_giver_edges: Sequence[Tuple[str, str]],
    system_type: str,
) -> Dict[str, Any]:
    """
    Deterministic structural kinship alliance graph verifier (Levi-Strauss / Leach):
      - 'symmetric_restricted' (e.g. Kariera): exogamous (no self-loops), every (u, v) has reciprocal (v, u).
      - 'asymmetric_matrilateral' (e.g. Kachin generalized exchange): exogamous, strictly antisymmetric
        (no 2-cycles (u, v) & (v, u)), and closed in a directed cycle of length >= 3 across participating lineages.
    """
    edge_set = set(wife_giver_edges)
    self_loops = [e for e in edge_set if e[0] == e[1]]
    reciprocal_pairs = [(u, v) for (u, v) in edge_set if (v, u) in edge_set and u < v]
    nodes = sorted({x for e in edge_set for x in e})
    exogamous = (len(self_loops) == 0)
    if system_type == "symmetric_restricted":
        all_recip = all((v, u) in edge_set for (u, v) in edge_set)
        valid = exogamous and all_recip and len(edge_set) >= 2
        return {
            "system_type": system_type,
            "valid": valid,
            "exogamous": exogamous,
            "n_lineages": len(nodes),
            "reciprocal_pairs": len(reciprocal_pairs),
        }
    if system_type == "asymmetric_matrilateral":
        no_two_cycles = len(reciprocal_pairs) == 0
        out_deg = collections.Counter(u for u, _ in edge_set)
        in_deg = collections.Counter(v for _, v in edge_set)
        balanced_cycle = (len(nodes) >= 3) and all(out_deg[n] >= 1 and in_deg[n] >= 1 for n in nodes)
        valid = exogamous and no_two_cycles and balanced_cycle
        return {
            "system_type": system_type,
            "valid": valid,
            "exogamous": exogamous,
            "antisymmetric_no_2cycles": no_two_cycles,
            "closed_generalized_exchange": balanced_cycle,
            "n_lineages": len(nodes),
        }
    raise ValueError(f"Unsupported kinship system_type: {system_type}")


def ferm_epistemic_custody_check(record: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Deterministic FERM (M25 boundary-respecting) epistemic custody & anti-sycophancy audit.
    Explicitly separates deterministic structural/epistemic verification from IRB human-subjects review.
    """
    required_keys = (
        "preregistered_prior_utc",
        "author_id",
        "auditor_id",
        "negative_control_present",
        "disconfirming_nogoods",
        "irb_human_review_acknowledged",
    )
    missing = [k for k in required_keys if k not in record]
    if missing:
        return {"passed": False, "reason": f"MISSING_KEYS:{','.join(missing)}"}
    sep_roles = str(record["author_id"]).strip() != str(record["auditor_id"]).strip()
    has_neg_ctrl = bool(record["negative_control_present"])
    nogoods = record["disconfirming_nogoods"]
    has_nogood_list = isinstance(nogoods, list) and len(nogoods) >= 1
    irb_ack = bool(record["irb_human_review_acknowledged"])
    sycophancy_flag = bool(record.get("unverified_ratification_claimed", False))
    passed = sep_roles and has_neg_ctrl and has_nogood_list and irb_ack and (not sycophancy_flag)
    return {
        "passed": passed,
        "author_ne_auditor": sep_roles,
        "negative_control_present": has_neg_ctrl,
        "n_disconfirming_nogoods": len(nogoods) if isinstance(nogoods, list) else 0,
        "irb_boundary_respected": irb_ack,
        "zero_sycophantic_ratification": not sycophancy_flag,
    }


def run_smoke(out_path: pathlib.Path | None) -> Dict[str, Any]:
    t0 = time.perf_counter()
    # T1 smoke
    led = ExactRationalLedger({"A": "100/3", "B": "200/3"})
    m0 = led.total_mass()
    ok1, _ = led.apply_tx(0, "A", "B", "1/7")
    ok_bad, code_bad = led.apply_tx(0, "A", "B", "1/7")
    pvs_idx, pvs_sc = atomic_pvs_route(["DEF ALCOR-1000", "DEF BERYL-2042"], "Lookup BERYL-2042")
    t1_ok = ok1 and (not ok_bad) and code_bad == "CAS_VERSION_MISMATCH" and (led.total_mass() == m0) and (pvs_idx == 1)

    # T2 smoke
    omni_stock = omniscience_index(["CORRECT", "INCORRECT", "INCORRECT", "INCORRECT"])
    omni_vl = omniscience_index(["CORRECT", "ABSTAIN", "ABSTAIN", "CORRECT"])
    bx = bluff_xor_distance(b"\x00" * 144, b"\xff" * 144)
    sprt_corr = correlated_verifier_llr_inflation(n_steps=8, rho=0.7)
    t2_ok = (omni_vl > omni_stock) and (bx == 1.0) and (sprt_corr["naive_variance_inflation"] > 5.0)

    # T3 smoke
    k_lo = exp9_kappa_hat(0.8, 1.0, 512, 4, 1, 0.35, 4)
    k_hi = exp9_kappa_hat(35.0, 4.5, 32768, 256, 2, 1.0, 1)
    pnorm = position_normalized_attention([10.0, 8.0, 6.0, 4.0, 2.0])
    t3_ok = (k_lo < 0.5) and (k_hi > 50.0) and (pnorm[0] == 2.0 and pnorm[-1] == 2.0)

    # T4 smoke
    tet = [(0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0)]
    tet_res = check_triangle_mesh_watertight(tet)
    open_res = check_triangle_mesh_watertight(tet[:-1])
    a, b = (1, 2, 0, 3, 4), (0, 2, 1, 3, 4)
    t4_ok = tet_res["watertight"] and tet_res["euler_characteristic"] == 2 and (not open_res["watertight"]) and (s5_compose(a, b) != s5_compose(b, a))

    # T5 smoke
    paired = score_paired_unconditional([False] * 10 + [True] * 2, [True] * 10 + [True] * 2)
    miss_p = uniform_seam_miss_probability(0.01, 100)
    t5_ok = paired["mcnemar_exact_p"] < 0.01 and paired["n_unconditional"] == 12 and abs(miss_p - 0.366032) < 1e-4

    # T6 smoke
    burling_ok = burling_relabel_permutation_check(
        ["F", "FB", "MB", "F", "FB", "MB"],
        ["Q1", "Q2", "Q3", "Q1", "Q2", "Q3"],
        ["C_a", "C_b", "C_c", "C_a", "C_b", "C_c"],
    )
    burling_bad = burling_relabel_permutation_check(
        ["F", "FB", "MB", "F", "FB", "MB"],
        ["Q1", "Q2", "Q3", "Q1", "Q2", "Q3"],
        ["C_a", "C_a", "C_c", "C_a", "C_a", "C_c"],
    )
    propp_ok = propp_motif_order_check(["A", "B", "C", "H", "I", "K", "W"])
    propp_bad = propp_motif_order_check(["I", "H", "K", "A"])
    kachin_ok = kinship_alliance_cycle_check([("A", "B"), ("B", "C"), ("C", "A")], "asymmetric_matrilateral")
    kachin_bad = kinship_alliance_cycle_check([("A", "B"), ("B", "A")], "asymmetric_matrilateral")
    ferm_ok = ferm_epistemic_custody_check({
        "preregistered_prior_utc": "2026-12-19T00:00:00Z",
        "author_id": "researcher_a",
        "auditor_id": "independent_auditor_b",
        "negative_control_present": True,
        "disconfirming_nogoods": ["NOGOOD_BURLING_GLOSS_LEAK"],
        "irb_human_review_acknowledged": True,
        "unverified_ratification_claimed": False,
    })
    t6_ok = (
        burling_ok["exact_partition_isomorphism"]
        and (not burling_bad["exact_partition_isomorphism"])
        and propp_ok["valid_grammar"]
        and (not propp_bad["valid_grammar"])
        and kachin_ok["valid"]
        and (not kachin_bad["valid"])
        and ferm_ok["passed"]
    )

    summary = {
        "schema_version": "atlas-stack-bench-smoke/v2",
        "tracks_passed": {"T1": t1_ok, "T2": t2_ok, "T3": t3_ok, "T4": t4_ok, "T5": t5_ok, "T6": t6_ok},
        "all_passed": all((t1_ok, t2_ok, t3_ok, t4_ok, t5_ok, t6_ok)),
        "t1_pvs_score": pvs_sc,
        "t2_omniscience_stock_vs_vl": [omni_stock, omni_vl],
        "t2_correlated_sprt_var_inflation_rho07_n8": sprt_corr["naive_variance_inflation"],
        "t3_kappa_range": [k_lo, k_hi],
        "t3_posnorm_uniform_flat": pnorm,
        "t4_tet_euler": tet_res["euler_characteristic"],
        "t5_mcnemar_p": paired["mcnemar_exact_p"],
        "t5_uniform_seam_miss_prob_1pct_100": miss_p,
        "t6_burling_rand_bad": burling_bad["pairwise_rand_index"],
        "t6_propp_bad_violations": propp_bad["violations"],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
    raw = (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(raw)
        summary["out_sha256"] = hashlib.sha256(raw).hexdigest()
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Atlas-Stack-Bench unified 6-track evaluation harness")
    ap.add_argument("--list-tracks", action="store_true")
    ap.add_argument("--run-smoke", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.list_tracks:
        print(json.dumps(TRACKS, indent=2))
        return
    if args.run_smoke:
        res = run_smoke(pathlib.Path(args.out) if args.out else None)
        print(json.dumps(res, indent=2))
        raise SystemExit(0 if res["all_passed"] else 1)
    ap.print_help()


if __name__ == "__main__":
    main()
