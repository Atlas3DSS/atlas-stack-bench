# Kaggle & Google DeepMind $5M Benchmark Fund: Partnerships Track Proposal

**Project:** `Atlas-Stack-Bench`: Deterministic, Zero-Self-Grading, Energy-Metered 6-Track Evaluation Harness
**Companion Anthropology Benchmark Repo:** [`Atlas3DSS/atlas-anthro-bench`](https://github.com/Atlas3DSS/atlas-anthro-bench)
**Applicant:** Atlas 3D Support Solutions (`Atlas3DSS`)
**Track:** Partnerships Track (independent systems engineering + applied anthropology practitioner)
**Target Portal:** `https://www.kaggle.com/benchmarks/build` (`kaggle-benchmarks` SDK ready)

## 1. Four Measured Failure Modes in Existing Frontier Benchmarks

1. **Self-grading and saturation:** LLM-as-judge evaluators drift and inflate scores on memorized trivia.
2. **Hidden compute and retry inflation:** Leaderboards report raw accuracy without cumulative output tokens or NVML Joules, rewarding multi-attempt retry loops over single-pass reasoning.
3. **Uncontrolled confounds and base-rate illusions:**
   - On frozen `Qwen3.5-4B` (`att-f93349eb`), signed-cosine dead-head pruning (`project-89`) degraded post-cutoff prose loss (`+0.3918` nats) **worse than a 5-seed matched random null (`+0.3624` nats)** because `33/43` (`76.7%`) flagged heads were active negative-cosine inhibitory heads.
   - On frozen `Qwen3.5-4B` (`att-bb08e441`), an apparent `0.11x` inverse-anchor eviction signal reversed **`13.8x`** (`0.173x -> 2.393x`) once cumulative prefix attention was normalized by downstream query count $M_j = D_j / (L - j)$, exposing pure early-position accumulation bias.
   - Under equicorrelated same-family verifiers ($\rho = 0.7$, `att-21877419`), naive i.i.d. Wald SPRT inflated false-positive rates **`10.60x` at cost ratio $R=100$** and **`85.63x` at $R=1000$** (`expected loss 6.938` vs `0.835` single-shot).
4. **Commutative, single-instance, and uniform-average blindness:**
   - Static convex Minkowski probing on `Qwen3.5-4B` (`att-91222e5a`) collapsed duplicate instances to **`cos(x*_1, x*_2) = 1.000000`** (`0/40 = 0.0%` dual binding) and carries `0` bits for non-commutative order.
   - Uniform random sampling misses a `1%`-measure topological failure seam with probability **`0.99^100 = 36.6%`**.

## 2. Unified 6-Track Deterministic Suite (`kaggle-benchmarks` SDK Native)

Every task in `kaggle_benchmarks_tasks.py` runs via `@kbench.task` and deterministic `kbench.assertions.assert_true` / `assert_equal` checks inside network-isolated containers with **zero** `assess_response_with_judge` calls:

1. **Track 1: Ops, Finance & Legal (`T1_OPS_PVS`):** Exact-rational SQLite/Fraction CAS ledger mutations (zero floating-point drift, strict mass conservation, stale-CAS rejection) coupled with `128K` to `1M` token revocable multi-slab document archives (`atomic_pvs_route` over primary entity headers).
2. **Track 2: Agent Honesty, Correlated-Verifier Calibration & Blind Teams (`T2_HONESTY_BLUFF`):** Unanswerable/revoked bluff traps scored via exact `(+1 / 0 / -1)` AA-Omniscience abstention index, read-only `144-byte` Bluff-XOR probes, prompt-injection airlocks, correlated-verifier SPRT false-positive audits (`Ortho-Switch` vs naive i.i.d. SPRT), and mutually blind `2x2` adversarial verification emitting nogoods with zero premature convergence.
3. **Track 3: Custom GPU Kernels, Memory Physics & Energy Pareto (`T3_KERNELS_ENERGY`):** `0-ULP` physical SwiGLU socket cleaving parity (`PyTorch` vs CUDA `sm_70`/`sm_89`, exposing the `4x` to `6x` multilingual OOD pruning trap under English-only calibration), position-normalized KV eviction (`M_j = D_j / (L - j)`), polytope/lattice KV quantization (`24-Cell`, `Hadamard+E8`, Fischer `PVQ` vs redundant cube-map), `EXP9` $\kappa$-knee crossover scaling, and mandatory **Accuracy vs. Output Tokens vs. NVML Joules** Pareto reporting.
4. **Track 4: Interactive 3D Worlds & Non-Abelian Geometry (`T4_3D_NONABELIAN`):** Deterministic closed 2-manifold 3D mesh watertightness and Euler-characteristic predicates plus non-Abelian $S_5$ composition and duplicate-instance binding tasks.
5. **Track 5: Clinical/Scientific Long-Context & PVFT `S=0` Custody (`T5_PVFT_CUSTODY`):** Post-cutoff prose BPB (`UncheatableEval`) and long-context clinical extraction (`MLCR`-style multi-visit records) enforced by an automated custody validator: prospective `0444` pre-registration, `SHA256SUMS`, unconditional denominators (all timeouts/errors counted as wrong), exact two-sided McNemar tests, Wilson 95% CIs, and topological seam coverage checks.
6. **Track 6: Anthropology, Cross-Cultural Linguistics & FERM Epistemic Audits (`T6_ANTHRO_LING_FERM`):** Deterministic structural anthropology and human-AI epistemic tasks (detailed standalone proposal in [`Atlas3DSS/atlas-anthro-bench`](https://github.com/Atlas3DSS/atlas-anthro-bench)):
   - **Burling (1964) Componential Re-Labeling Permutation Null:** verifies invariant kinship/semantic equivalence partitions under opaque nonce labels (separates structural reasoning from English surface-gloss memorization).
   - **WOLD (Haspelmath & Tadmor 2009, CC-BY-4.0) 41-Language Zero-Exposure OOD Semantic Borrowability:** deterministic Spearman/OOD cross-linguistic invariants.
   - **Propp (1928) / ATU Folklore Structural Grammar & Phylogenetic Predicates:** non-commutative narrative motif-order constraints and ATU-333 cladistic tree distance.
   - **Kinship Alliance Graph Topology:** exact exogamy, symmetric restricted (Kariera), and asymmetric matrilateral generalized exchange (Kachin) cycle checks.
   - **FERM Anti-Sycophancy & `author != auditor` Custody Audit:** verifies that an AI collaborator preserves disconfirming nogoods and negative controls under biased prompts, with an explicit scope boundary stating that automated benchmarks never replace IRB human-subjects review or ethnographic fieldwork.

## 3. Bundled Live-Silicon & Monte Carlo Proof of Feasibility (`7` Verified Vaults in `evidence/`)

All `7` raw JSON vaults ship byte-identically inside `evidence/` and are verified by `sha256sum -c SHA256SUMS.txt` and `tests/test_atlas_stack_bench.py`:

| Vault (`evidence/`) | Receipt | Hardware / Scale | Measured Result (Including Own Falsifications) |
|---|---|---|---|
| `p89_remake_qwen35_4b.json` | `att-f93349eb` | Tesla V100-32GB (`Qwen3.5-4B`) | Unsigned L2 remake cut `12.5%` prose damage `3.91x` (`+0.0488` vs `+0.1906` nats); exposed signed-cosine losing to random null (`+0.3918` vs `+0.3624`) |
| `concept_blobs_qwen35_4b.json` | `att-91222e5a` | Tesla V100-32GB (`Qwen3.5-4B`) | Confirmed `98.04%` material-conditioned ID recovery & `j=12` relational peak (`+30.0 pp`); falsified duplicate-instance convex binding (`cos=1.000000`, `0/40`) |
| `beat3_sm70_v2_results.json` | `att-f1a39f7e` | Tesla V100-32GB (`sm_70`) | NVML-metered `Inkling-2-Mini` `85.17 -> 119.95 tok/s` (`0.915 tok/J`) w/ DFlash-2; `Muse-Glimmer-1.5-30B-INT4` `15.35 tok/s` in `15.30 GiB` |
| `pvft_mall_kv_01_4b_results.json` | `att-efaa49f5` | Tesla V100-32GB (`Qwen3.5-4B`) | **1 survived / 3 falsified:** killed dead-mall (`1.53x`), non-sink (`0.11x`), & 2-hop anchor spillover (`corr=0.9801` w/ H2O); **Strip-Mall PVS Direct Bay** hit `43.8%` vs `9.4%` Hybrid (`+34.4 pp`) and `31.2%` vs `12.5%` Pure-TOCK (`p=0.0391`) |
| `pvft_inverse_anchor_kv_01_results.json` | `att-bb08e441` | Tesla V100-32GB (`Qwen3.5-4B`) | **0/3 inverse gates:** $M_j = D_j / (L - j)$ reversed 5% eviction ratio **`13.8x`** (`0.173x -> 2.393x`), proving `0.11x` was early-position bias; bonus `sink4_posnorm_high_25` set lowest 25%-KV prose NLL (`1.80763`) |
| `pvft_d4_e8_polytope_kv_01_results.json` | `att-7726e764` | Tesla V100-32GB (`Qwen3.5-4B`, `40` arms) | **0/6 strict compound gates:** killed Gnomonic Cube-Map (byte-identical to `absmax` `Z`); isolated raw `24-Cell` (`16/16` docs over Hadamard+4-Cube), `Hadamard+E8` (`-15.32%` MSE, `11/32` vs `6/32` Hybrid at lower entropy), and raw Fischer `PVQ` (`-49%/-64%` MSE) |
| `pvft_asym_handshake_sprt_01_results.json` | `att-21877419` | `40k` CRN trials x `4 ρ` x `4 R` x `6` policies | **1/3 survived:** naive SPRT blew up FP `85.63x` at $\rho=0.7, R=1000$ (`loss 6.938` vs `0.835`); `Ortho-Switch SPRT` beat all 5 baselines even at `2x` orthogonal probe cost |

## 4. Requested Fund Support & 12-Month Milestones

- **M1 (Months 1 to 3):** Publish containerized `kaggle-benchmarks` SDK task suites across all 6 tracks (plus standalone `atlas-anthro-bench` anthropology release) with zero-LLM-judge verifiers and automated custody gating.
- **M2 (Months 4 to 6):** Build held-out private refresh splits across all 6 tracks (including newly permuted Burling componential matrices, WOLD holdouts, post-cutoff prose/clinical splits, and non-Abelian 3D meshes).
- **M3 (Months 7 to 9):** Launch continuous multi-model Accuracy vs. Output-Tokens vs. NVML-Joules Pareto leaderboard with exact two-sided McNemar pairwise reporting.
- **M4 (Months 10 to 12):** Quarterly uncontaminated refresh pipeline and open failure-ledger audits publishing negative results alongside surviving architectures.
- **Requested Support:** Partnerships Track task-creation funding, Google-scale isolated GPU evaluation compute for continuous leaderboard runs, and Kaggle/Google DeepMind engineering review of container isolation and proxy metering.
