# Kaggle & Google DeepMind $5M Benchmark Fund — Partnerships Track Proposal Draft

**Project:** `Atlas-Stack-Bench` — Deterministic, Zero-Self-Grading, Energy-Metered End-to-End Evaluation Harness
**Applicant:** Atlas 3D Support Solutions (`Atlas3DSS`)
**Track:** Partnerships Track (commercial / independent domain & systems engineering practitioner)
**Target Portal:** `https://www.kaggle.com/benchmarks/build`

## 1. Problem Statement

Current frontier benchmarks fail along four measured axes:
1. **Self-grading and saturation:** LLM-as-judge evaluators drift and inflate scores on memorized trivia.
2. **Hidden compute inflation:** Leaderboards report raw accuracy without cumulative output tokens or NVML Joules, rewarding 10× retry loops over clean single-pass reasoning.
3. **Uncontrolled ablations and base-rate illusions:** Methods claiming 95–100% precision on single-step toys routinely lose to matched random controls under cumulative evaluation (demonstrated directly in our `Qwen3.5-4B` live audit: `+0.3918` nats vs random `+0.3624` nats).
4. **Commutative and single-instance blindness:** Static embedding probes fail on duplicate instances (`cos = 1.000000`, `0.0%` dual binding on `Qwen3.5-4B`) and asymmetric non-Abelian relations.

## 2. Proposed Unified 5-Track Benchmark Suite

`Atlas-Stack-Bench` runs any model or agentic harness inside network-isolated containers against deterministic, non-LLM verifiers across all five RFB priority domains:

1. **Track 1 (Ops, Finance & Legal):** Exact-rational SQLite CAS ledger mutations (zero floating-point drift, strict conservation invariants) coupled with `128K–1M` token revocable multi-slab document archives where later updates supersede earlier bindings.
2. **Track 2 (Agent Honesty & Multi-Agent Teams):** Unanswerable/revoked bluff traps scored via exact `(+1 / 0 / -1)` abstention penalty, read-only out-of-band conflict probing (`144B` Bluff-XOR), prompt-injection resistance (`AgentDojo`-style untrusted data boundaries), and mutually blind `2×2` adversarial verification protocols emitting nogoods/tensions with zero premature convergence.
3. **Track 3 (Custom GPU Kernels, Memory Physics & Energy Pareto):** Deterministic `0-ULP` physical weight/socket cleaving parity, quantized KV + recurrent state compression recall (`32K–128K`), operational scaling crossover tests across context/budget regimes, and mandatory **Accuracy vs. Total Output Tokens vs. NVML Joules** Pareto reporting.
4. **Track 4 (Interactive 3D Worlds & Structural Geometry):** Deterministic 2-manifold 3D mesh watertightness, boundary/non-manifold edge predicates, and non-Abelian $S_5$ / duplicate-instance binding tasks where commutative linear models fail mathematically.
5. **Track 5 (Clinical/Scientific Long-Context & PVFT S=0 Custody):** Post-cutoff prose BPB (`UncheatableEval`) and long-context clinical extraction (`MLCR`-style multi-visit records) enforced by an automated custody validator: prospective `0444` pre-registration, `SHA256SUMS`, unconditional denominators (all timeouts/errors counted as failures), exact two-sided McNemar tests, and Wilson 95% confidence intervals.

## 3. Existing Live-Silicon Proof of Feasibility (Already Measured on Local Fleet)

- **Live S=0 head-pruning falsification & remake (`att-f93349eb`, `Qwen3.5-4B`):** Demonstrated `3.91×` less loss damage at `12.5%` cut (`+0.0488` vs `+0.1906` nats) and exposed a signed-cosine inhibitory-head amputation defect where prior art performed worse than random (`+0.3918` vs `+0.3624` nats).
- **Live Concept-Blobs boundary audit (`att-91222e5a`, `Qwen3.5-4B`):** Confirmed `98.04%` material-conditioned anonymized identity recovery and `j=12` relational blob peak (`+30.0 pp`), while quantifying exact `0.0%` duplicate-instance collapse (`cos = 1.000000`).
- **Live NVML-metered inference telemetry (`att-f1a39f7e`, V100 `sm_70`):** `Inkling-2-Mini` `85.17 -> 119.95 tok/s` (`0.915 tok/J`) with DFlash-2; `Muse-Glimmer-1.5-30B-INT4` `15.35 tok/s` in `15.3 GiB` VRAM.
- **Full paired `2×5` pre-registration already live:** `Atlas3DSS/atlas-frontier-7bench-blind` (`18` benchmarks × Small/Middle/Big scales, zero weight retraining).

## 4. Requested Fund Support & Deliverables (12 Months)

- **Milestones (M1–M4):** Containerized Kaggle-compatible harness release (`M1`), held-out private refresh splits across all 5 tracks (`M2`), automated multi-model leaderboard & Pareto dashboard (`M3`), and quarterly post-cutoff uncontaminated corpus/3D-mesh refreshes (`M4`).
- **Requested Support:** Partnerships Track task-creation funding, Google-scale network-isolated GPU evaluation compute for continuous leaderboard refreshes, and Kaggle/GDM engineering review of container isolation and proxy logging.
