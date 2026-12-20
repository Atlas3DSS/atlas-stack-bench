#!/usr/bin/env python3
"""PVFT-PROJECT89-THANK-BREAK-REMAKE-01 live real-weight audit and remake.

Reproduces, falsifies, and remakes
``project-89/coherence-guided-dead-head-identification``
(``cos(contrib, residual) < 0.96 / sqrt(d_model)``) on frozen hybrid
weights (``Qwen3.5-4B``: 24 GDN + 8 Full-Attention TOCK layers) evaluated on
post-cutoff Dec 2026 prose (UncheatableEval) and exact ``K=16`` multi-entity
factual recall.

Compares matched head-removal count ``M`` across:
  1. Baseline (unpruned frozen trunk).
  2. Project-89 Signed-Cosine BKT threshold.
  3. Matched-count random pruning null (5 seeds averaged).
  4. Remake A: Unsigned residual-energy ratio
     (``E[||contrib||_2^2] / E[||x||_2^2]``).
  5. Remake B: First-order single-head delta-NLL ablation sensitivity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import random
import re
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


# Exact constant from project-89/coherence-guided-dead-head-identification.
CHI_C_P89 = 0.679 * math.sqrt(2.0)


def find_full_attn_layers(model: nn.Module) -> List[int]:
    """Identify transformer layer indices using full self-attention.

    Args:
        model: Loaded Hugging Face causal language model.

    Returns:
        Sorted list of integer layer indices containing full attention.
    """
    cfg = getattr(model, "config", None)
    tc = getattr(cfg, "text_config", cfg)
    ltypes = getattr(tc, "layer_types", None)
    if ltypes:
        idx = [i for i, lt in enumerate(ltypes) if "full" in str(lt)]
        if idx:
            return idx
    return [
        i
        for i, ly in enumerate(model.model.layers)
        if hasattr(ly, "self_attn")
    ]


def make_k16_factual_eval(
    tokenizer: Any,
    seed: int = 20261219,
) -> Tuple[List[int], List[Tuple[str, str]]]:
    """Generate a deterministic K=16 multi-entity auth-code recall benchmark.

    Args:
        tokenizer: Hugging Face tokenizer compatible with the target model.
        seed: Deterministic PRNG seed for generating 6-character auth codes.

    Returns:
        Tuple ``(prefix_toks, qa)`` where ``prefix_toks`` is the tokenized
        16-record prefix and ``qa`` is a list of ``(query_text, gold_code)``
        pairs.
    """
    rng = random.Random(seed)
    roots = [
        "Alcor", "Beryl", "Calyx", "Dorian", "Eryx", "Faelen", "Gavril",
        "Helion", "Iskra", "Jorvik", "Kestrel", "Lumen", "Myrren", "Nadir",
        "Orrin", "Pyxis",
    ]
    alpha = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    lines = []
    qa = []
    for i, root in enumerate(roots):
        eid = f"{root.upper()}-{2000 + i * 11:04d}"
        code = "".join(rng.choice(alpha) for _ in range(6))
        lines.append(f"[VL-RECORD] ENTITY={eid} | AUTH_CODE={code}")
        qa.append((
            f"\nQUERY: For entity {eid}, output ONLY its exact "
            "6-character AUTH_CODE.\nANSWER: ",
            code,
        ))
    prefix_toks = tokenizer(
        "\n".join(lines) + "\n", add_special_tokens=False
    )["input_ids"]
    return prefix_toks, qa


@torch.no_grad()
def eval_nll(
    model: nn.Module,
    batches: List[torch.Tensor],
    device: torch.device,
) -> float:
    """Compute token-weighted mean negative log-likelihood over batches.

    Args:
        model: Causal language model in eval mode.
        batches: List of ``(1, seq_len)`` token-ID tensors.
        device: Target compute device.

    Returns:
        Mean per-token cross-entropy NLL in nats.
    """
    tot_nll = 0.0
    tot_tok = 0
    for ids in batches:
        x = ids.to(device)
        out = model(input_ids=x, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        targets = x[:, 1:]
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            reduction="sum",
        )
        tot_nll += float(loss.item())
        tot_tok += int(targets.numel())
    return tot_nll / max(1, tot_tok)


@torch.no_grad()
def eval_k16_recall(
    model: nn.Module,
    tokenizer: Any,
    prefix_toks: List[int],
    qa: List[Tuple[str, str]],
    device: torch.device,
) -> float:
    """Evaluate exact-match greedy recall on the K=16 auth-code probe.

    Args:
        model: Causal language model in eval mode.
        tokenizer: Tokenizer used to encode queries and decode predictions.
        prefix_toks: Pre-tokenized 16-entity record block.
        qa: List of ``(query_text, gold_code)`` tuples.
        device: Target compute device.

    Returns:
        Fraction of queries answered with the exact 6-character gold code.
    """
    hits = 0
    for q_txt, gold in qa:
        q_toks = tokenizer(q_txt, add_special_tokens=False)["input_ids"]
        ids = torch.tensor(
            [prefix_toks + q_toks], device=device, dtype=torch.long
        )
        out = model(input_ids=ids, use_cache=True)
        pkv = out.past_key_values
        gen = [int(out.logits[0, -1].argmax().item())]
        for _ in range(6):
            next_in = torch.tensor([[gen[-1]]], device=device)
            o2 = model(
                input_ids=next_in, past_key_values=pkv, use_cache=True
            )
            pkv = o2.past_key_values
            gen.append(int(o2.logits[0, -1].argmax().item()))
        pred_txt = tokenizer.decode(gen, skip_special_tokens=True).upper()
        match = re.search(r"\b([A-Z0-9]{6})\b", pred_txt)
        if match and match.group(1) == gold:
            hits += 1
    return hits / max(1, len(qa))


class HeadMaskManager:
    """Reversibly zero selected ``(layer, head)`` slices before ``o_proj``.

    Attributes:
        model: Target transformer model.
        full_layers: Layer indices containing full self-attention.
        n_heads: Number of query attention heads per full-attention layer.
        head_dim: Dimension per attention head.
        active_mask: Per-layer binary head masks currently installed.
        handles: Registered PyTorch forward pre-hook handles.
    """

    def __init__(
        self,
        model: nn.Module,
        full_layers: List[int],
        n_heads: int,
        head_dim: int,
    ) -> None:
        """Initialize the reversible head-mask manager.

        Args:
            model: Target causal language model.
            full_layers: List of full-attention layer indices.
            n_heads: Attention head count per layer.
            head_dim: Hidden dimension per head.
        """
        self.model = model
        self.full_layers = full_layers
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.active_mask: Dict[int, torch.Tensor] = {}
        self.handles: List[Any] = []

    def activate(
        self,
        pruned_pairs: List[Tuple[int, int]],
        device: torch.device,
    ) -> None:
        """Install forward pre-hooks that zero the specified attention heads.

        Args:
            pruned_pairs: List of ``(layer_idx, head_idx)`` pairs to ablate.
            device: Compute device for mask tensors.
        """
        self.clear()
        by_layer: Dict[int, List[int]] = {}
        for layer_i, head_i in pruned_pairs:
            by_layer.setdefault(layer_i, []).append(head_i)
        for l_idx, h_list in by_layer.items():
            mask = torch.ones(
                (1, 1, self.n_heads, 1), device=device, dtype=torch.float32
            )
            for head_i in h_list:
                mask[0, 0, head_i, 0] = 0.0
            self.active_mask[l_idx] = mask
            o_proj = self.model.model.layers[l_idx].self_attn.o_proj

            def _pre(
                _mod: nn.Module,
                inp: Tuple[torch.Tensor, ...],
                li: int = l_idx,
            ) -> Tuple[torch.Tensor, ...]:
                """Mask out ablated heads in ``o_proj`` input activations."""
                x = inp[0]
                bsz, seq_t, dim = x.shape
                m = self.active_mask[li].to(dtype=x.dtype, device=x.device)
                x2 = (x.view(bsz, seq_t, self.n_heads, self.head_dim) * m)
                return (x2.view(bsz, seq_t, dim),) + inp[1:]

            self.handles.append(o_proj.register_forward_pre_hook(_pre))

    def clear(self) -> None:
        """Remove all installed head-ablation hooks and reset active masks."""
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.active_mask.clear()


@torch.no_grad()
def measure_head_anatomy(
    model: nn.Module,
    full_layers: List[int],
    cal_batches: List[torch.Tensor],
    device: torch.device,
) -> List[Dict[str, Any]]:
    """Scan signed cosine, unsigned energy, and orthogonal energy per head.

    Args:
        model: Causal language model in eval mode.
        full_layers: Layer indices containing full self-attention.
        cal_batches: Disjoint calibration token-ID batches.
        device: Target compute device.

    Returns:
        List of per-head anatomy dictionaries across all full-attention layers.
    """
    tc = getattr(model.config, "text_config", model.config)
    hidden_size = int(tc.hidden_size)
    n_heads = int(tc.num_attention_heads)
    head_dim = int(getattr(tc, "head_dim", hidden_size // n_heads))
    tau_p89 = CHI_C_P89 / math.sqrt(hidden_size)

    residuals: Dict[int, torch.Tensor] = {}
    per_batch_cos: Dict[int, List[np.ndarray]] = {
        li: [] for li in full_layers
    }
    per_batch_abscos: Dict[int, List[np.ndarray]] = {
        li: [] for li in full_layers
    }
    per_batch_energy: Dict[int, List[np.ndarray]] = {
        li: [] for li in full_layers
    }
    per_batch_orth_energy: Dict[int, List[np.ndarray]] = {
        li: [] for li in full_layers
    }
    handles = []

    for l_idx in full_layers:
        blk = model.model.layers[l_idx]
        o_proj = blk.self_attn.o_proj
        w_o = o_proj.weight.detach().T.reshape(n_heads, head_dim, hidden_size)

        def _blk_pre(
            _mod: nn.Module,
            inp: Tuple[torch.Tensor, ...],
            li: int = l_idx,
        ) -> None:
            """Capture the incoming block residual stream for layer ``li``."""
            residuals[li] = inp[0].detach()

        def _oproj_pre(
            _mod: nn.Module,
            inp: Tuple[torch.Tensor, ...],
            li: int = l_idx,
            wo: torch.Tensor = w_o,
        ) -> None:
            """Compute per-head signed cosine and residual energy ratios."""
            res = residuals.get(li)
            if res is None:
                return
            x = inp[0]
            bsz, seq_t, _ = x.shape
            hv = x.reshape(bsz, seq_t, n_heads, head_dim)
            contrib = torch.einsum(
                "bthd,hdo->btho",
                hv,
                wo.to(dtype=x.dtype, device=x.device),
            )
            ref = res.unsqueeze(2).expand(bsz, seq_t, n_heads, hidden_size)
            cos = F.cosine_similarity(
                contrib.float(), ref.float(), dim=-1, eps=1e-8
            )
            c_norm2 = (contrib.float() ** 2).sum(dim=-1)
            r_norm2 = (ref.float() ** 2).sum(dim=-1).clamp(min=1e-8)
            e_ratio = c_norm2 / r_norm2
            orth_ratio = e_ratio * (1.0 - cos ** 2).clamp(min=0.0)
            per_batch_cos[li].append(cos.mean(dim=(0, 1)).cpu().numpy())
            per_batch_abscos[li].append(
                cos.abs().mean(dim=(0, 1)).cpu().numpy()
            )
            per_batch_energy[li].append(e_ratio.mean(dim=(0, 1)).cpu().numpy())
            per_batch_orth_energy[li].append(
                orth_ratio.mean(dim=(0, 1)).cpu().numpy()
            )

        handles.append(blk.register_forward_pre_hook(_blk_pre))
        handles.append(o_proj.register_forward_pre_hook(_oproj_pre))

    try:
        for ids in cal_batches:
            residuals.clear()
            model(input_ids=ids.to(device), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()

    rows: List[Dict[str, Any]] = []
    n_total_layers = len(model.model.layers)
    for l_idx in full_layers:
        c_arr = np.stack(per_batch_cos[l_idx], axis=0)
        ac_arr = np.stack(per_batch_abscos[l_idx], axis=0)
        e_arr = np.stack(per_batch_energy[l_idx], axis=0)
        oe_arr = np.stack(per_batch_orth_energy[l_idx], axis=0)
        is_boundary = (l_idx < 2) or (l_idx >= n_total_layers - 1)
        for h_idx in range(n_heads):
            mc = float(c_arr[:, h_idx].mean())
            bdf = float((c_arr[:, h_idx] < tau_p89).mean())
            p89_dead = (mc < tau_p89) and (bdf >= 0.5) and (not is_boundary)
            rows.append({
                "layer": l_idx,
                "head": h_idx,
                "is_boundary": is_boundary,
                "p89_signed_cos": round(mc, 6),
                "p89_chi": round(mc * math.sqrt(hidden_size), 4),
                "p89_batch_death_frac": round(bdf, 4),
                "p89_flagged_dead": p89_dead,
                "is_inhibitory_neg_cos": mc < 0.0,
                "abs_cos": round(float(ac_arr[:, h_idx].mean()), 6),
                "energy_ratio": round(float(e_arr[:, h_idx].mean()), 6),
                "orth_energy_ratio": round(float(oe_arr[:, h_idx].mean()), 6),
            })
    return rows


def main() -> None:
    """Run the Case 1 dead-head pruning audit and write the evidence JSON."""
    ap = argparse.ArgumentParser(
        description="Run Case 1 dead-head pruning audit and remake on GPU"
    )
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--corpus-jsonl", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="fp32")
    ap.add_argument("--seed", type=int, default=20261219)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir, local_files_only=True, trust_remote_code=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        local_files_only=True,
        dtype=dtype,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).eval()

    tc = getattr(model.config, "text_config", model.config)
    hidden_size = int(tc.hidden_size)
    n_heads = int(tc.num_attention_heads)
    head_dim = int(getattr(tc, "head_dim", hidden_size // n_heads))
    full_layers = find_full_attn_layers(model)

    # Disjoint calibration (docs 0..7) and held-out prose eval (docs 8..23).
    raw_lines = pathlib.Path(args.corpus_jsonl).read_text(
        encoding="utf-8"
    ).splitlines()
    docs = [json.loads(line)["text"] for line in raw_lines if line.strip()]
    cal_batches = [
        torch.tensor(
            [tokenizer(t, add_special_tokens=False)["input_ids"][:256]],
            dtype=torch.long,
        )
        for t in docs[:8]
    ]
    eval_batches = [
        torch.tensor(
            [tokenizer(t, add_special_tokens=False)["input_ids"][:384]],
            dtype=torch.long,
        )
        for t in docs[8:24]
    ]
    prefix_toks, qa = make_k16_factual_eval(tokenizer, args.seed)

    base_nll = eval_nll(model, eval_batches, device)
    base_k16 = eval_k16_recall(model, tokenizer, prefix_toks, qa, device)

    anatomy = measure_head_anatomy(model, full_layers, cal_batches, device)

    masker = HeadMaskManager(model, full_layers, n_heads, head_dim)
    cal_base_nll = eval_nll(model, cal_batches[:4], device)
    for row in anatomy:
        masker.activate([(row["layer"], row["head"])], device)
        dnll = eval_nll(model, cal_batches[:4], device) - cal_base_nll
        masker.clear()
        row["single_head_delta_nll"] = round(dnll, 6)
        row["single_head_safe_0p02"] = bool(dnll <= 0.02)

    pool = [r for r in anatomy if not r["is_boundary"]]
    p89_dead = [r for r in pool if r["p89_flagged_dead"]]
    m_remove = len(p89_dead)
    n_p89_neg_cos = sum(1 for r in p89_dead if r["is_inhibitory_neg_cos"])

    base_safe_rate = (
        sum(1 for r in pool if r["single_head_safe_0p02"])
        / max(1, len(pool))
    )
    p89_safe_rate = (
        sum(1 for r in p89_dead if r["single_head_safe_0p02"])
        / max(1, len(p89_dead))
        if p89_dead
        else 1.0
    )
    p89_lift = p89_safe_rate / max(1e-9, base_safe_rate)

    energy_median = float(np.median([r["energy_ratio"] for r in pool]))
    p89_high_energy_casualties = sum(
        1 for r in p89_dead if r["energy_ratio"] > energy_median
    )

    def eval_subset(pairs: List[Tuple[int, int]]) -> Dict[str, Any]:
        """Evaluate held-out prose NLL and K=16 recall for an ablated subset.

        Args:
            pairs: List of ``(layer_idx, head_idx)`` pairs to zero out.

        Returns:
            Metrics dictionary with NLL, delta NLL, PPL multiplier, and recall.
        """
        masker.activate(pairs, device)
        nll = eval_nll(model, eval_batches, device)
        k16 = eval_k16_recall(model, tokenizer, prefix_toks, qa, device)
        masker.clear()
        dn = nll - base_nll
        return {
            "n_pruned": len(pairs),
            "eval_nll": round(nll, 6),
            "delta_nll": round(dn, 6),
            "ppl_multiplier": round(math.exp(min(20.0, dn)), 4),
            "k16_recall": round(k16, 4),
        }

    p89_pairs = [(r["layer"], r["head"]) for r in p89_dead]
    res_p89 = eval_subset(p89_pairs)

    remake_energy_sorted = sorted(pool, key=lambda r: r["energy_ratio"])
    res_remake_energy = eval_subset(
        [(r["layer"], r["head"]) for r in remake_energy_sorted[:m_remove]]
    )

    remake_sens_sorted = sorted(pool, key=lambda r: r["single_head_delta_nll"])
    res_remake_sens = eval_subset(
        [(r["layer"], r["head"]) for r in remake_sens_sorted[:m_remove]]
    )

    rng_r = random.Random(args.seed + 42)
    rand_runs = []
    for _ in range(5):
        samp = rng_r.sample(pool, k=min(m_remove, len(pool)))
        rand_runs.append(
            eval_subset([(r["layer"], r["head"]) for r in samp])
        )
    res_random_mean = {
        "n_pruned": m_remove,
        "eval_nll_mean": round(
            float(np.mean([x["eval_nll"] for x in rand_runs])), 6
        ),
        "delta_nll_mean": round(
            float(np.mean([x["delta_nll"] for x in rand_runs])), 6
        ),
        "ppl_multiplier_mean": round(
            float(np.mean([x["ppl_multiplier"] for x in rand_runs])), 4
        ),
        "k16_recall_mean": round(
            float(np.mean([x["k16_recall"] for x in rand_runs])), 4
        ),
        "seeds": rand_runs,
    }

    curve = []
    p89_ranked = sorted(pool, key=lambda r: r["p89_signed_cos"])
    for frac in (0.125, 0.25, 0.375, 0.50):
        k_cut = max(1, int(round(len(pool) * frac)))
        curve.append({
            "frac_pool": frac,
            "k_pruned": k_cut,
            "project89_signed_cos": eval_subset(
                [(r["layer"], r["head"]) for r in p89_ranked[:k_cut]]
            ),
            "remake_unsigned_energy": eval_subset(
                [(r["layer"], r["head"]) for r in remake_energy_sorted[:k_cut]]
            ),
            "remake_ablation_sens": eval_subset(
                [(r["layer"], r["head"]) for r in remake_sens_sorted[:k_cut]]
            ),
        })

    report = {
        "schema_version": "atlas-pvft-project89-thank-break-remake/v1",
        "model_dir": args.model_dir,
        "hidden_size": hidden_size,
        "n_full_attn_layers": len(full_layers),
        "n_heads_per_layer": n_heads,
        "total_full_attn_heads": len(anatomy),
        "pool_heads": len(pool),
        "tau_p89": round(CHI_C_P89 / math.sqrt(hidden_size), 6),
        "baseline": {
            "eval_nll": round(base_nll, 6),
            "k16_recall": round(base_k16, 4),
        },
        "p89_audit": {
            "flagged_dead_count": m_remove,
            "flagged_dead_with_negative_cos_inhibitory": n_p89_neg_cos,
            "flagged_dead_above_median_energy": p89_high_energy_casualties,
            "base_safe_rate_0p02": round(base_safe_rate, 6),
            "p89_safe_rate_0p02": round(p89_safe_rate, 6),
            "p89_lift_over_random": round(p89_lift, 6),
        },
        "matched_m_comparison": {
            "project89_signed_cos_bkt": res_p89,
            "random_null_5seed": res_random_mean,
            "remake_unsigned_energy": res_remake_energy,
            "remake_ablation_sensitivity": res_remake_sens,
        },
        "pareto_curve": curve,
        "head_anatomy": anatomy,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    out_p = pathlib.Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(report, indent=2) + "\n").encode("utf-8")
    out_p.write_bytes(raw)
    print(
        json.dumps({
            "status": "P89_BREAK_REMAKE_COMPLETE",
            "out_json": str(out_p),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "m_remove": m_remove,
            "p89_neg_cos": n_p89_neg_cos,
            "p89_high_energy_casualties": p89_high_energy_casualties,
            "p89_lift": round(p89_lift, 4),
            "p89_delta_nll": res_p89["delta_nll"],
            "p89_k16": res_p89["k16_recall"],
            "remake_energy_delta_nll": res_remake_energy["delta_nll"],
            "remake_energy_k16": res_remake_energy["k16_recall"],
            "remake_sens_delta_nll": res_remake_sens["delta_nll"],
            "remake_sens_k16": res_remake_sens["k16_recall"],
            "random_delta_nll": res_random_mean["delta_nll_mean"],
            "random_k16": res_random_mean["k16_recall_mean"],
            "elapsed_s": report["elapsed_s"],
        }),
        flush=True,
    )


if __name__ == "__main__":
    main()
