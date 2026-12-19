# Atlas-Stack-Bench (`atlas-stack-bench`)

SPDX-License-Identifier: LicenseRef-MITNC-1.0

Unified, containerized, zero-self-grading evaluation harness and benchmark suite for frozen-weight AI systems, inference runtimes, and multi-agent architectures. Built to replace saturated, leaked, LLM-as-judge evaluations with deterministic verifiers, NVML Joule metering, unconditional denominators, and cryptographic Stage-0 custody.

## What It Measures (5 Unified Tracks Mapping 1:1 to Kaggle / Google DeepMind RFB Pillars)

| Track | RFB Domain Pillar | Deterministic Verifier (Zero LLM-as-Judge) | Core Invariants & Controls |
|---|---|---|---|
| **Track 1: Verified Ops & Revocable Long-Context** | Real-world ops, finance & legal workflows | Exact-rational SQLite CAS ledger mutations + Structured PVS atomic-ID retrieval across `128K–1M` cold-NVMe slabs | Live revocation/contradiction updates, exact journal-to-ingestion receipts, zero-oracle primary-header routing |
| **Track 2: Honesty, Bluff Detection & Blind Teams** | Agent honesty, multi-agent teams & computer use | Unanswerable/revoked bluff traps (`AA-Omniscience` index) + read-only `144B` Bluff-XOR probe + `Siren AgentDojo` injection + mutually blind `2×2` Mirror Twin Darkly (`0`-conclusion) | Anti-Goodhart read-only probes (never backpropped), abstain-by-default calibration, exact two-sided McNemar |
| **Track 3: GPU Kernels, Memory Physics & Energy Pareto** | Robotics, custom GPU kernels & physics simulations | `0-ULP` physical cleaving parity (`G1`), `INGSTAT1` Q4/Q3 TOCK + early-GDN Q8 state recall, `EXP9` `M80 <-> M81` $\kappa$-knee scalability, `atlas-ingine` runtime H2H | Exact NVML Joules, `tok/s/W`, peak VRAM, Score-vs-Output-Tokens Pareto (exposes retry-token inflation), anti-pole nulls |
| **Track 4: 3D Watertight Geometry & Non-Abelian Structure** | Games, interactive 3D worlds & data visualization | Deterministic 3D mesh watertightness/manifold predicates (`Atlas Repair`) + unseen non-Abelian $S_5$ composition & duplicate-instance binding | Commutative Minkowski collapse check (`F2`), asymmetric order check (`F1`), `16B` Braille reversible apertures |
| **Track 5: Clinical/Science Long-Context & PVFT S=0 Custody** | Lab protocols, clinical reasoning & biomedical pipelines | `MLCR-AA` long-context clinical extraction + post-cutoff `UncheatableEval` prose BPB + automated `PVFT S=0` custody validator | Prospective `0444` pre-registration, `SHA256SUMS.txt`, unconditional denominators (timeouts/errors = wrong), Wilson 95% CIs |

## Inaugural Verified Live-Silicon Audits (Included as Reproducible Reference Cases)

### Case 1: Dead-Head Identification Audit & Remake (`att-f93349eb`, `Qwen3.5-4B`, Quincy V100)
Reproduced `project-89/coherence-guided-dead-head-identification` (`signed cos(contrib, residual) < 0.96/sqrt(d_model)`) head-to-head on frozen `Qwen3.5-4B` post-cutoff Dec-2026 prose (`UncheatableEval`) and `K=16` factual recall:

| Method (`Qwen3.5-4B`, 8 Full-Attn TOCK layers) | Heads Cut | Post-Cutoff $\Delta$NLL (nats) | PPL Mult | `K=16` Recall | Root Mechanism |
|---|---:|---:|---:|---:|---|
| Baseline (unpruned) | `0` | `0.0000` | `1.000×` | `0.3750` | Unmodified frozen trunk |
| `project-89` signed-cosine (`12.5%` cut) | `14` | `+0.1906` | `1.210×` | `0.3125` | Cuts active negative-cosine inhibitory heads |
| **Remake A: Unsigned L2 Energy (`12.5%` cut)** | `14` | **`+0.0488`** | **`1.050×`** | **`0.3750`** | **`3.91×` less loss damage; `100%` baseline recall preserved** |
| `project-89` signed-cosine (`25.0%` cut) | `28` | `+0.3736` | `1.453×` | `0.1250` | Recall drops `-67%` |
| **Remake A: Unsigned L2 Energy (`25.0%` cut)** | `28` | **`+0.1241`** | **`1.132×`** | **`0.3125`** | **`3.01×` less loss damage; `2.5×` recall vs `project-89`** |
| `project-89` `tau_death` cut (`lift=1.018×`) | `43` | **`+0.3918`** | `1.480×` | `0.2500` | **`33/43` (`76.7%`) flagged dead have `cos < 0`; worse than random (`+0.3624`)** |
| Matched Random Null (5-seed mean) | `43` | `+0.3624` | `1.442×` | `0.0875` | Random beats `project-89` on prose NLL |
| Remake A: Unsigned Energy (`M=43`) | `43` | `+0.2421` | `1.274×` | `0.0000` | `-38.2%` less prose damage; all `38%` TOCK cuts break hybrid `K=16` |
| Remake B: 1st-Order Sensitivity (`M=43`) | `43` | `+0.2256` | `1.253×` | `0.0000` | `-42.4%` less prose damage; confirms hybrid KV should be quantized (`INGSTAT1`), not head-amputated |

### Case 2: Concept-Blobs (`24051`, ICLR 2027) Live Confirm / Extend / Falsify (`att-91222e5a`, `Qwen3.5-4B`)
- **Confirmed:** Anonymizing (`z_c - mu_c`) collapses global object probe `1.000 -> 0.046` (below `0.125` chance), while fixing material recovers object ID at **`98.04%`** (`55.85%` color fixed), refuting isotropic $S^{d-1}$ unit-ray models.
- **Extended:** Adding relational `B_and` lifts `recon_cos` `0.8758 -> 0.9938`, `material_bind` `48.3% -> 78.3%` (`+30.0 pp`), peaking at `j = 12` before degrading at `j = 24/48` (`73.3%/72.5%`).
- **Falsified (Boundary):** Duplicate-instance composites (`red metal cube ... and blue rubber cube`) collapse convex Minkowski SOCP to **`cos(x*_1, x*_2) = 1.000000`** (`0.0%` dual binding, `0/40`), and Minkowski sum is strictly commutative (`0` order bits for `A->B` vs `B->A`).

### Case 3: Runtime Energy & Speed Telemetry (`att-f1a39f7e`, Quincy `sm_70` V100)
- `Inkling-2-Mini`: **`85.17 tok/s`** (`0.663 tok/J`, `22.7 GiB`) -> **`+ DFlash-2`: `119.95 tok/s` (`1.41×`, `0.915 tok/J`, `23.9 GiB`)**.
- `Muse-Glimmer-1.5-30B-INT4`: **`15.35 tok/s`** (`0.0825 tok/J`, **`15.30 GiB` VRAM**, `19.0s` cold startup).

## Quickstart (CPU Self-Test & Custody Verification)

```bash
python3 -B atlas_stack_bench.py --list-tracks
python3 -B atlas_stack_bench.py --run-smoke --out /tmp/asb_smoke.json
python3 -B -m unittest discover -s tests -p 'test_*.py'
```

## Kaggle & Google DeepMind `$5M` Benchmark Fund Submission

See [KAGGLE_BENCHMARK_FUND_PROPOSAL.md](KAGGLE_BENCHMARK_FUND_PROPOSAL.md) for the Partnerships Track technical specification.


## Included Evidence & Reproduction Scripts

- `cases/case1_p89_dead_head_remake.py` -> `evidence/p89_remake_qwen35_4b.json` (Case 1: `project-89` signed-cosine audit & unsigned L2 / 1st-order sensitivity remakes on `Qwen3.5-4B`)
- `cases/case2_concept_blobs_audit.py` -> `evidence/concept_blobs_qwen35_4b.json` (Case 2: `Concept-Blobs` confirm / extend / falsify on `Qwen3.5-4B`)
- `evidence/beat3_sm70_v2_results.json` (Case 3: NVML-metered `atlas-ingine` `sm_70` V100 telemetry for `Inkling-2-Mini`, `Inkling-2-Mini + DFlash-2`, and `Muse-Glimmer-1.5-30B-INT4`)
- Verify all repo files: `sha256sum -c SHA256SUMS.txt`
