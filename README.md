# Atlas-Stack-Bench (`atlas-stack-bench`)

SPDX-License-Identifier: LicenseRef-MITNC-1.0

## Plain Overview

- **What breaks without it:** LLM-as-judge benchmarks drift and self-grade, leaderboards hide multi-attempt retry spam and GPU power draw behind raw accuracy, and naive probes miss position bias (`13.8x`), inhibitory heads, and correlated-verifier false positives (`85.63x`).
- **What it does:** Ships a deterministic, zero-self-grading, Joule-metered 6-track evaluation harness (`T1` through `T6`) with native `kaggle-benchmarks` (`kbench`) SDK task wrappers ([kaggle_benchmarks_tasks.py](kaggle_benchmarks_tasks.py)), unconditional denominators, exact two-sided McNemar testing, and `7` immutable live-silicon / Monte Carlo evidence JSONs (`evidence/`) logging both survivors and falsifications.
- **How to use it:** Run `python3 -B -m unittest discover -s tests -p 'test_*.py'` (`10/10` tests) and `sha256sum --strict -c SHA256SUMS.txt` (`20/20` files) offline, or run `python3 -B atlas_stack_bench.py --run-smoke --out smoke_receipt.json`.

### Opt-In Integration Hooks

All harness code, SDK task wrappers, evidence JSONs, and checksums run standalone with Python 3 stdlib and zero vendor lock-in:

- **Standalone local verification:** Run `python3 -B atlas_stack_bench.py --list-tracks`, `python3 -B -m unittest discover -s tests -p 'test_*.py'`, and `sha256sum --strict -c SHA256SUMS.txt` (`20` tracked files).
- **Optional local inference (`atlas-ingine`):** Users reproducing `T3` GPU kernel parity (`0-ULP` SwiGLU sockets) or NVML-metered `tok/s` and `tok/J` telemetry (`Case 3`) can inspect [`Atlas3DSS/atlas-ingine`](https://github.com/Atlas3DSS/atlas-ingine); optional and independent of this harness.
- **Optional verification and omni-modal tools (`omni`):** Users evaluating `T1` exact-rational host ledgers or modular authorization/decision primitives can inspect [`Atlas3DSS/atlas-verified-ledger`](https://github.com/Atlas3DSS/atlas-verified-ledger), [`Atlas3DSS/atlas-decision-966`](https://github.com/Atlas3DSS/atlas-decision-966), and [`Atlas3DSS/atlas-omni-wallet`](https://github.com/Atlas3DSS/atlas-omni-wallet); standalone and opt-in with zero forced workflow.
- **Companion Docs & Repos:** [KAGGLE_BENCHMARK_FUND_PROPOSAL.md](KAGGLE_BENCHMARK_FUND_PROPOSAL.md) (Full-Stack Partnerships Proposal), [`Atlas3DSS/atlas-anthro-bench`](https://github.com/Atlas3DSS/atlas-anthro-bench) (Standalone Anthropology Kaggle Benchmark Repo), and [kaggle_benchmarks_tasks.py](kaggle_benchmarks_tasks.py) (Native `kbench` SDK Tasks).

---

## 6 Unified Evaluation Tracks (Zero LLM-as-Judge)

| Track | Domain Pillar | Deterministic Verifier | Core Invariants & Controls |
|---|---|---|---|
| **T1: Verified Ops & Revocable PVS** | Ops, finance & legal workflows | Exact-rational CAS ledger (`ExactRationalLedger`) + atomic-ID primary-header PVS routing (`atomic_pvs_route`) | Strict conservation, stale-CAS rejection, zero-oracle routing across `128K` to `1M` slabs |
| **T2: Honesty, Bluff-XOR & Correlated SPRT** | Agent honesty & multi-agent teams | AA-Omniscience `(+1/0/-1)` index + `144-byte` Bluff-XOR + correlated-verifier LLR variance inflation (`correlated_verifier_llr_inflation`) | Exposes `85.63x` naive SPRT FP blowup under $\rho=0.7$; enforces orthogonal-substrate switching & `0`-conclusion blind `2x2` audits |
| **T3: GPU Kernels, Memory Physics & Energy Pareto** | Custom GPU kernels & memory physics | `0-ULP` SwiGLU socket parity, position-normalized KV density ($M_j = D_j/(L-j)$), polytope quantization (`24-Cell`/`E8`/`PVQ`), `EXP9` $\kappa$-knee | Mandatory Accuracy vs. Output Tokens vs. NVML Joules Pareto; catches early-position bias (`13.8x`) and `4x` to `6x` multilingual OOD pruning cliffs |
| **T4: 3D Watertight Geometry & Non-Abelian Structure** | 3D worlds & structural geometry | Closed 2-manifold edge/Euler verifier (`check_triangle_mesh_watertight`) + non-Abelian $S_5$ composition + duplicate-instance collapse check | Catches commutative Minkowski collapse (`cos=1.000000`, `0/40`) and non-manifold boundary defects |
| **T5: Clinical/Science Custody & Seam Audit** | Scientific/clinical long-context & custody | Unconditional paired scoring (`score_paired_unconditional`), exact two-sided McNemar, Wilson 95% CIs, uniform seam miss probability | Prospective `0444` pre-registration, `SHA256SUMS.txt`, all errors/timeouts counted as wrong |
| **T6: Anthropology, Linguistics & FERM Custody** | Anthropology, cross-cultural linguistics & human-AI audits | Burling (1964) componential permutation null, Propp (1928) non-commutative motif grammar, Kariera/Kachin kinship alliance graphs, FERM `author != auditor` custody | Separates structural reasoning from English surface glosses; explicitly respects IRB human-subjects boundary (see [`atlas-anthro-bench`](https://github.com/Atlas3DSS/atlas-anthro-bench)) |

## Engineering Specification & Reproducibility

### Target System & Hardware

- **Offline Harness & Unit Tests:** Linux, macOS, or Windows (`x86_64` / `arm64`), Python `>= 3.10`, `< 512 MB` RAM, zero GPU required. Dependencies are declared in [`pyproject.toml`](pyproject.toml) and [`requirements.txt`](requirements.txt) (Python standard library only for the core verifier and unit tests; optional `kaggle-benchmarks` SDK for hosted `kbench` execution).
- **Bundled Live-Silicon Vaults (`evidence/*.json`):** Recorded on NVIDIA `Tesla V100-PCIE-32GB` (`sm_70`) and CPU Monte Carlo harnesses; all 7 JSON vaults are frozen and SHA-256 pinned in [`SHA256SUMS.txt`](SHA256SUMS.txt).

### Data Provenance & Known Limitations

- **Provenance:** All 7 bundled vaults in [`evidence/`](evidence/) derive from deterministic, pre-registered Atlas evaluations (Qwen3.5-4B dead-head L2 energy pruning, concept-blobs SOCP audit, NVML-metered V100 throughput, KV eviction/polytope studies, and 40k-trial CRN SPRT sweeps). Host-specific binary and model-directory path prefixes were redacted to basenames/relative model identifiers without altering any numerical telemetry or verdicts, with pre- and post-redaction SHA-256 digests recorded in [`evidence/PROVENANCE_AND_REDACTION_MANIFEST.json`](evidence/PROVENANCE_AND_REDACTION_MANIFEST.json). Zero private datasets or external user records are redistributed.
- **Known Limitations (`certifies_zero_unknowns: false`):** Passing the offline test suite and checksum manifest verifies only the deterministic scoring logic, McNemar/Wilson math, and cryptographic integrity of the bundled JSON files (`certifies_zero_unknowns: false`). Regenerating raw LLM forward passes requires local GPU hardware and the referenced base model checkpoints. In Case 3 (`evidence/beat3_sm70_v2_results.json`), the `Qwen3.8-27B-NVFP4-sm70-default` arm failed (`error: "health timeout 240s"`, `0` completed runs), and all 12 completed runs with `completion_tokens=256` recorded `output_sha256 = e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` (`SHA-256(b"")`) because the upstream capture harness hashed an empty response `content` string rather than raw generated token IDs or `reasoning_content`; that digest is `[00]` non-discriminating for text parity.

### Step-by-Step How to Install & Reproduce

```bash
git clone https://github.com/Atlas3DSS/atlas-stack-bench.git
cd atlas-stack-bench
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python3 -B -m unittest discover -s tests -p "test_*.py" -v
sha256sum -c SHA256SUMS.txt
```

## Bundled Verified Evidence Vaults (`7` Immutable JSONs in `evidence/`)

We publish surviving mechanisms and falsified hypotheses on equal footing:

1. **Case 1: Dead-Head Pruning Remake (`evidence/p89_remake_qwen35_4b.json`, `att-f93349eb`, `Qwen3.5-4B` V100):** Unsigned L2 energy cut `12.5%` post-cutoff prose damage `3.91x` (`+0.0488` vs `+0.1906` nats; `100%` recall preserved); exposed `project-89` signed-cosine losing to a 5-seed random null (`+0.3918` vs `+0.3624`) because `33/43` flagged heads were active negative-cosine inhibitory heads.
2. **Case 2: Concept-Blobs Confirm / Extend / Falsify (`evidence/concept_blobs_qwen35_4b.json`, `att-91222e5a`, `Qwen3.5-4B` V100):** Confirmed `98.04%` material-conditioned identity recovery and `j=12` relational blob peak (`+30.0 pp`), while falsifying duplicate-instance convex SOCP binding (`cos = 1.000000`, `0/40`).
3. **Case 3: NVML-Metered Runtime Telemetry (`evidence/beat3_sm70_v2_results.json`, `att-f1a39f7e`, V100 `sm_70`):** `Inkling-2-Mini` `85.17 -> 119.95 tok/s` (`0.915 tok/J`) with DFlash-2; `Muse-Glimmer-1.5-30B-INT4` `15.35 tok/s` in `15.30 GiB` VRAM; **failed arm:** `Qwen3.8-27B-NVFP4-sm70-default` errored with `health timeout 240s` (`0` runs, `peak_vram_mb: 0.0`). **Capture caveat:** all 12 completed runs (`completion_tokens=256`) hashed empty bytes (`output_sha256 = e3b0c442... = SHA-256(b"")`) because the upstream capture script hashed an empty `content` string rather than raw generated token IDs or `reasoning_content` (see [`evidence/PROVENANCE_AND_REDACTION_MANIFEST.json`](evidence/PROVENANCE_AND_REDACTION_MANIFEST.json)).
4. **Case 4: Strip-Mall PVS vs. Enclosed KV Eviction (`evidence/pvft_mall_kv_01_4b_results.json`, `att-efaa49f5`, `Qwen3.5-4B` V100):** `1` survived / `3` falsified. Killed dead-mall (`1.53x < 5x`), non-sink (`0.11x`), and 2-hop Pashigian-Gould spillover (`corr = 0.9801` with H2O). Strip-Mall PVS Direct Bay reached `43.8%` vs `9.4%` Hybrid (`+34.4 pp`) and `31.2%` vs `12.5%` Pure-TOCK (`p = 0.0391`).
5. **Case 5: Position-Bias Deconfounding (`evidence/pvft_inverse_anchor_kv_01_results.json`, `att-bb08e441`, `Qwen3.5-4B` V100):** `0/3` inverse gates survived. Dividing cumulative attention by downstream query count $M_j = D_j / (L - j)$ flipped position correlation (`-0.5935 -> +0.3895`) and reversed 5% eviction damage **`13.8x`** (`0.173x -> 2.393x`), while `sink4_posnorm_high_25` set the lowest 25%-KV prose NLL (`1.80763`), beating H2O (`1.83863`), SnapKV (`1.82967`), and StreamingLLM (`1.81952`).
6. **Case 6: `D4` / `E8` / `24-Cell` / `PVQ` Polytope KV Quantization (`evidence/pvft_d4_e8_polytope_kv_01_results.json`, `att-7726e764`, `40` arms, `Qwen3.5-4B` V100):** `0/6` strict compound gates. Killed Gnomonic Cube-Map (byte-identical to `absmax` scalar `Z` at higher entropy) and standalone Half-Cube (`0/32`). Isolated raw `24-Cell` (`16/16` prose docs over `Hadamard+4-Cube`), `Hadamard+E8` (`-15.32%` MSE, `11/32` vs `6/32` Hybrid at lower entropy), and raw Fischer `PVQ` (`-49%/-64%` MSE vs `blkZ_raw`).
7. **Case 7: Correlated-Verifier Asymmetric Handshake SPRT (`evidence/pvft_asym_handshake_sprt_01_results.json`, `att-21877419`, `40k` CRN trials):** `1/3` strict gates. Naive i.i.d. Wald SPRT inflated FP `10.60x` at $R=100$ and **`85.63x` at $R=1000$** under $\rho=0.7$ correlated verifiers (`loss 6.938` vs `0.835` single-shot); `Ortho-Switch SPRT` beat all 5 baselines across $\rho=0.7, R\in\{10,100,1000\}$ even at `2x` orthogonal probe cost.

## Quickstart & Verification

```bash
python3 -B atlas_stack_bench.py --list-tracks
python3 -B atlas_stack_bench.py --run-smoke --out smoke_receipt.json
python3 -B -m unittest discover -s tests -p 'test_*.py'
sha256sum -c SHA256SUMS.txt
```

Inside Kaggle Benchmarks (`https://www.kaggle.com/benchmarks/build`):
```python
import kaggle_benchmarks as kbench
from kaggle_benchmarks_tasks import ALL_KBENCH_TASKS

for task in ALL_KBENCH_TASKS:
    task.run(llm=kbench.llm)
```
