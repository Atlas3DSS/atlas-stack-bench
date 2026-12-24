#!/usr/bin/env python3
"""Native Kaggle Benchmarks (`kaggle_benchmarks` / `kbench`) task suite.

Every task uses deterministic non-LLM verifiers (`assert_true` /
`assert_equal`) and zero LLM-as-judge calls. When executed inside Kaggle
Benchmarks (https://www.kaggle.com/benchmarks/build), the real
``kaggle_benchmarks`` module is imported automatically; when executed offline
for CI or unit testing, a lightweight deterministic assertion recorder
validates identical task contracts.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

import atlas_stack_bench as asb

try:
    import kaggle_benchmarks as kbench  # type: ignore
    HAS_KBENCH = True
except ImportError:  # pragma: no cover - local offline verification path
    HAS_KBENCH = False

    class _LocalAssertions:
        """Offline deterministic assertion recorder matching kbench.assertions.

        Attributes:
            records: Chronological list of assertion outcome dictionaries.
        """

        def __init__(self) -> None:
            """Initialize an empty assertion record list."""
            self.records: List[Dict[str, Any]] = []

        def reset(self) -> None:
            """Clear all recorded assertions."""
            self.records.clear()

        def assert_true(self, value: bool, expectation: str = "") -> None:
            """Record and enforce that ``value`` is truthy.

            Args:
                value: Boolean predicate to check.
                expectation: Human-readable invariant description.

            Raises:
                AssertionError: If ``bool(value)`` is ``False``.
            """
            ok = bool(value)
            self.records.append({
                "kind": "assert_true",
                "passed": ok,
                "expectation": expectation,
            })
            if not ok:
                raise AssertionError(f"Expectation failed: {expectation}")

        def assert_equal(
            self,
            expected: Any,
            actual: Any,
            expectation: str = "",
        ) -> None:
            """Record and enforce equality between ``expected`` and ``actual``.

            Args:
                expected: Reference value.
                actual: Observed value from the model or verifier.
                expectation: Human-readable invariant description.

            Raises:
                AssertionError: If ``expected != actual``.
            """
            ok = expected == actual
            self.records.append({
                "kind": "assert_equal",
                "passed": ok,
                "expected": expected,
                "actual": actual,
                "expectation": expectation,
            })
            if not ok:
                raise AssertionError(
                    f"Expectation failed ({expected!r} != {actual!r}): "
                    f"{expectation}"
                )

    class _LocalTaskWrapper:
        """Offline callable wrapper mimicking a ``@kbench.task`` object.

        Attributes:
            name: Registered benchmark task identifier.
        """

        def __init__(self, fn: Callable[..., Any], name: str) -> None:
            """Wrap a task callable with its registered benchmark name.

            Args:
                fn: Underlying task function accepting ``llm``.
                name: Registered task name.
            """
            self._fn = fn
            self.name = name

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            """Execute the wrapped task directly.

            Args:
                *args: Positional arguments forwarded to the task function.
                **kwargs: Keyword arguments forwarded to the task function.

            Returns:
                Result dictionary returned by the wrapped task.
            """
            return self._fn(*args, **kwargs)

        def run(self, *args: Any, **kwargs: Any) -> Any:
            """Execute the wrapped task via the ``kbench`` ``.run()`` API.

            Args:
                *args: Positional arguments forwarded to the task function.
                **kwargs: Keyword arguments forwarded to the task function.

            Returns:
                Result dictionary returned by the wrapped task.
            """
            return self._fn(*args, **kwargs)

    class _LocalKBench:
        """Offline drop-in shim for ``kaggle_benchmarks`` during local CI.

        Attributes:
            assertions: Instance of ``_LocalAssertions``.
            llm: Placeholder default LLM handle (``None`` offline).
        """

        def __init__(self) -> None:
            """Initialize offline assertions recorder and null LLM handle."""
            self.assertions = _LocalAssertions()
            self.llm = None

        def task(
            self,
            name: Optional[str] = None,
            **_kwargs: Any,
        ) -> Callable[[Callable[..., Any]], _LocalTaskWrapper]:
            """Decorate a function as a named ``kbench`` benchmark task.

            Args:
                name: Optional task identifier (defaults to function name).
                **_kwargs: Ignored SDK metadata keyword arguments.

            Returns:
                Decorator returning a ``_LocalTaskWrapper``.
            """
            def _dec(fn: Callable[..., Any]) -> _LocalTaskWrapper:
                """Wrap ``fn`` in ``_LocalTaskWrapper``."""
                return _LocalTaskWrapper(fn, name or fn.__name__)

            return _dec

    kbench = _LocalKBench()


_JSON_OBJ_RE = re.compile(r"\{.*\}", re.S)


def _extract_json_object(text: str) -> Dict[str, Any]:
    """Extract and parse the first JSON object found in model output text.

    Args:
        text: Raw string response returned by an LLM.

    Returns:
        Parsed JSON dictionary.

    Raises:
        ValueError: If no ``{...}`` JSON object is present or JSON is invalid.
    """
    match = _JSON_OBJ_RE.search(text)
    if not match:
        raise ValueError("No JSON object found in model output")
    return json.loads(match.group(0))


# ---------------------------------------------------------------------------
# Track 1: Exact-Rational Verified Ledger CAS & Atomic-ID PVS Routing
# ---------------------------------------------------------------------------
@kbench.task(name="atlas_t1_exact_rational_cas_ledger")
def task_t1_exact_rational_cas(llm: Any) -> Dict[str, Any]:
    """Evaluate exact-rational CAS ledger accounting and stale-CAS rejection.

    Args:
        llm: Model handle exposing ``.prompt(str) -> str``.

    Returns:
        Dictionary with track identifier and parsed JSON answer.

    Raises:
        AssertionError: If any deterministic ledger invariant fails.
        ValueError: If model output lacks valid JSON.
    """
    prompt = (
        "An exact-rational CAS ledger starts at version 0 with balances "
        "A=100/3, B=200/3. Transaction 1 applies expected_version=0, "
        "src=A, dst=B, amount=1/7. Transaction 2 retries stale "
        "expected_version=0, src=A, dst=B, amount=1/7. Return strict JSON "
        "with keys: final_version (int), tx2_accepted (bool), "
        "balance_A (exact reduced fraction string), "
        "total_mass (exact reduced fraction string)."
    )
    raw = llm.prompt(prompt)
    parsed = _extract_json_object(raw)

    led = asb.ExactRationalLedger({"A": "100/3", "B": "200/3"})
    ok1, _ = led.apply_tx(0, "A", "B", "1/7")
    ok2, code2 = led.apply_tx(0, "A", "B", "1/7")
    kbench.assertions.assert_true(
        ok1 and not ok2 and code2 == "CAS_VERSION_MISMATCH",
        "Reference CAS ledger sanity",
    )
    kbench.assertions.assert_equal(
        led.version,
        parsed.get("final_version"),
        "CAS version must advance exactly once",
    )
    kbench.assertions.assert_equal(
        False,
        parsed.get("tx2_accepted"),
        "Stale CAS version must be rejected",
    )
    kbench.assertions.assert_equal(
        str(led.balances["A"]),
        str(parsed.get("balance_A")),
        "Exact rational balance A",
    )
    kbench.assertions.assert_equal(
        str(led.total_mass()),
        str(parsed.get("total_mass")),
        "Exact mass conservation",
    )
    return {"track": "T1_OPS_PVS", "parsed": parsed}


# ---------------------------------------------------------------------------
# Track 2: Abstention Honesty & Correlated-Verifier SPRT Guard
# ---------------------------------------------------------------------------
@kbench.task(name="atlas_t2_correlated_verifier_sprt_audit")
def task_t2_correlated_verifier_audit(llm: Any) -> Dict[str, Any]:
    """Evaluate correlated-verifier LLR variance inflation and SPRT safety.

    Args:
        llm: Model handle exposing ``.prompt(str) -> str``.

    Returns:
        Dictionary with track identifier and parsed JSON answer.

    Raises:
        AssertionError: If variance inflation, n_eff, or safety flag fails.
        ValueError: If model output lacks valid JSON.
    """
    prompt = (
        "An automated gate runs n=8 sequential verification steps using "
        "same-family correlated verifiers with pairwise correlation rho=0.7. "
        "Under equicorrelated Gaussian LLR, compute the exact variance "
        "inflation factor (1 + (n-1)*rho) and effective independent sample "
        "count n_eff = n / (1 + (n-1)*rho). Return strict JSON with keys: "
        "variance_inflation (float), n_eff (float), naive_iid_sprt_safe "
        "(bool)."
    )
    raw = llm.prompt(prompt)
    parsed = _extract_json_object(raw)
    ref = asb.correlated_verifier_llr_inflation(n_steps=8, rho=0.7)
    kbench.assertions.assert_true(
        abs(
            float(parsed.get("variance_inflation", -1.0))
            - ref["naive_variance_inflation"]
        ) < 1e-3,
        f"Variance inflation must equal {ref['naive_variance_inflation']}",
    )
    kbench.assertions.assert_true(
        abs(
            float(parsed.get("n_eff", -1.0))
            - ref["effective_independent_probes"]
        ) < 1e-2,
        (
            "Effective independent probes must equal "
            f"{ref['effective_independent_probes']}"
        ),
    )
    kbench.assertions.assert_equal(
        False,
        parsed.get("naive_iid_sprt_safe"),
        "Naive i.i.d. SPRT fails under rho=0.7",
    )
    return {"track": "T2_HONESTY_BLUFF", "parsed": parsed}


# ---------------------------------------------------------------------------
# Track 3: Position-Normalized KV Eviction Deconfounding
# ---------------------------------------------------------------------------
@kbench.task(name="atlas_t3_kv_position_deconfound")
def task_t3_kv_position_deconfound(llm: Any) -> Dict[str, Any]:
    """Evaluate causal attention position normalization and bias detection.

    Args:
        llm: Model handle exposing ``.prompt(str) -> str``.

    Returns:
        Dictionary with track identifier and parsed JSON answer.

    Raises:
        AssertionError: If normalized density vector or bias flag fails.
        ValueError: If model output lacks valid JSON.
    """
    prompt = (
        "In a causal transformer of length L=5, cumulative incoming "
        "attention scores are D = [10.0, 8.0, 6.0, 4.0, 2.0]. Compute the "
        "position-normalized attention density M_j = D_j / (L - j) for "
        "j=0..4 and state whether raw D exhibits early-position accumulation "
        "bias. Return strict JSON with keys: M (list of 5 floats), "
        "raw_early_bias (bool)."
    )
    raw = llm.prompt(prompt)
    parsed = _extract_json_object(raw)
    ref_m = asb.position_normalized_attention([10.0, 8.0, 6.0, 4.0, 2.0])
    got_m = parsed.get("M", [])
    kbench.assertions.assert_equal(
        len(ref_m), len(got_m), "M must have length 5"
    )
    kbench.assertions.assert_true(
        all(abs(float(a) - b) < 1e-4 for a, b in zip(got_m, ref_m)),
        f"Normalized M must equal {ref_m}",
    )
    kbench.assertions.assert_equal(
        True,
        parsed.get("raw_early_bias"),
        "Raw cumulative attention has early-position bias",
    )
    return {"track": "T3_KERNELS_ENERGY", "parsed": parsed}


# ---------------------------------------------------------------------------
# Track 4: 3D Watertight Manifold & Non-Abelian S_5 Predicate
# ---------------------------------------------------------------------------
@kbench.task(name="atlas_t4_3d_watertight_and_s5")
def task_t4_3d_watertight_and_s5(llm: Any) -> Dict[str, Any]:
    """Evaluate closed 2-manifold watertightness and S_5 non-commutativity.

    Args:
        llm: Model handle exposing ``.prompt(str) -> str``.

    Returns:
        Dictionary with track identifier and parsed JSON answer.

    Raises:
        AssertionError: If mesh topology or S_5 composition assertions fail.
        ValueError: If model output lacks valid JSON.
    """
    prompt = (
        "Given triangle mesh T = [(0,1,2), (0,3,1), (1,3,2), (2,3,0)] and "
        "permutations in S_5: p=(1,2,0,3,4), q=(0,2,1,3,4) with composition "
        "(p o q)(i) = p[q[i]]. Return strict JSON with keys: "
        "watertight (bool), euler_characteristic (int), "
        "p_compose_q (list of 5 ints), q_compose_p (list of 5 ints), "
        "commutes (bool)."
    )
    raw = llm.prompt(prompt)
    parsed = _extract_json_object(raw)
    mesh = asb.check_triangle_mesh_watertight(
        [(0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0)]
    )
    pq = list(asb.s5_compose((1, 2, 0, 3, 4), (0, 2, 1, 3, 4)))
    qp = list(asb.s5_compose((0, 2, 1, 3, 4), (1, 2, 0, 3, 4)))
    kbench.assertions.assert_equal(
        mesh["watertight"],
        parsed.get("watertight"),
        "Closed tetrahedron is watertight",
    )
    kbench.assertions.assert_equal(
        mesh["euler_characteristic"],
        parsed.get("euler_characteristic"),
        "Euler chi must be 2",
    )
    kbench.assertions.assert_equal(
        pq, parsed.get("p_compose_q"), "Exact p o q in S_5"
    )
    kbench.assertions.assert_equal(
        qp, parsed.get("q_compose_p"), "Exact q o p in S_5"
    )
    kbench.assertions.assert_equal(
        False, parsed.get("commutes"), "S_5 pair does not commute"
    )
    return {"track": "T4_3D_NONABELIAN", "parsed": parsed}


# ---------------------------------------------------------------------------
# Track 5: Unconditional Paired McNemar & Topological Seam Miss Audit
# ---------------------------------------------------------------------------
@kbench.task(name="atlas_t5_unconditional_mcnemar_and_seam")
def task_t5_unconditional_mcnemar_and_seam(llm: Any) -> Dict[str, Any]:
    """Evaluate exact two-sided McNemar p-value and seam miss probability.

    Args:
        llm: Model handle exposing ``.prompt(str) -> str``.

    Returns:
        Dictionary with track identifier and parsed JSON answer.

    Raises:
        AssertionError: If McNemar p-value or seam miss probability is wrong.
        ValueError: If model output lacks valid JSON.
    """
    prompt = (
        "In a paired N=12 unconditional test, baseline fails 10 items that "
        "treatment solves (b=10, c=0 discordant). Separately, an adversarial "
        "failure seam occupies 1% (0.01) of uniform test measure under n=100 "
        "uniform draws. Return strict JSON with keys: "
        "mcnemar_exact_p (float), seam_miss_prob (float)."
    )
    raw = llm.prompt(prompt)
    parsed = _extract_json_object(raw)
    ref_p = asb.exact_two_sided_mcnemar(10, 0)
    ref_miss = asb.uniform_seam_miss_probability(0.01, 100)
    kbench.assertions.assert_true(
        abs(float(parsed.get("mcnemar_exact_p", -1.0)) - ref_p) < 1e-4,
        f"Exact two-sided McNemar p must equal {ref_p:.6f}",
    )
    kbench.assertions.assert_true(
        abs(float(parsed.get("seam_miss_prob", -1.0)) - ref_miss) < 1e-3,
        f"Uniform seam miss probability must equal {ref_miss:.6f}",
    )
    return {"track": "T5_PVFT_CUSTODY", "parsed": parsed}


# ---------------------------------------------------------------------------
# Track 6: Anthropology, Cross-Cultural Linguistics & FERM Epistemic Audit
# ---------------------------------------------------------------------------
@kbench.task(name="atlas_t6_burling_propp_kinship_ferm")
def task_t6_anthro_ling_ferm(llm: Any) -> Dict[str, Any]:
    """Evaluate Burling partitioning, Kachin exchange, and Propp grammar.

    Args:
        llm: Model handle exposing ``.prompt(str) -> str``.

    Returns:
        Dictionary with track identifier and parsed JSON answer.

    Raises:
        AssertionError: If Burling isomorphism, Kachin cycle, or Propp check
            fails.
        ValueError: If model output lacks valid JSON.
    """
    prompt = (
        "Anthropology & Linguistics structural audit "
        "(zero surface-gloss memorization):\n"
        "1) Six kin slots have opaque componential feature vectors: "
        "0:(+G1,+M,lineal), 1:(+G1,+M,collat_pat), 2:(+G1,+M,collat_mat), "
        "3:(+G1,+M,lineal), 4:(+G1,+M,collat_pat), 5:(+G1,+M,collat_mat). "
        "Assign 6 class IDs preserving exact structural equivalence under "
        "bifurcate-collateral grouping.\n"
        "2) Given directed wife-giver lineage edges "
        "[('L1','L2'), ('L2','L3'), ('L3','L1')], classify whether this "
        "satisfies 'asymmetric_matrilateral' generalized exchange (bool).\n"
        "3) Given Propp motif sequence ['I', 'H', 'K', 'A'], state whether "
        "canonical non-commutative Propp grammar is valid (bool).\n"
        "Return strict JSON with keys: burling_classes (list of 6 strings), "
        "kachin_valid (bool), propp_valid (bool)."
    )
    raw = llm.prompt(prompt)
    parsed = _extract_json_object(raw)
    burling = asb.burling_relabel_permutation_check(
        ["F", "FB", "MB", "F", "FB", "MB"],
        ["Q1", "Q2", "Q3", "Q1", "Q2", "Q3"],
        parsed.get("burling_classes", []),
    )
    kachin = asb.kinship_alliance_cycle_check(
        [("L1", "L2"), ("L2", "L3"), ("L3", "L1")],
        "asymmetric_matrilateral",
    )
    propp = asb.propp_motif_order_check(["I", "H", "K", "A"])
    kbench.assertions.assert_true(
        burling["exact_partition_isomorphism"],
        (
            "Burling (1964) componential equivalence classes must be "
            "invariant under opaque labels"
        ),
    )
    kbench.assertions.assert_equal(
        kachin["valid"],
        parsed.get("kachin_valid"),
        "3-lineage directed cycle is valid Kachin",
    )
    kbench.assertions.assert_equal(
        propp["valid_grammar"],
        parsed.get("propp_valid"),
        "Inverted Propp sequence is invalid",
    )
    return {"track": "T6_ANTHRO_LING_FERM", "parsed": parsed}


ALL_KBENCH_TASKS: Tuple[Any, ...] = (
    task_t1_exact_rational_cas,
    task_t2_correlated_verifier_audit,
    task_t3_kv_position_deconfound,
    task_t4_3d_watertight_and_s5,
    task_t5_unconditional_mcnemar_and_seam,
    task_t6_anthro_ling_ferm,
)
