#!/usr/bin/env python3
"""PVFT-CONCEPT-BLOBS-CONFIRM-EXTEND-FALSIFY-01 live real-weight audit.

Empirically confirms, extends, and falsifies boundary conditions of
Concept-Blobs (``mu_c, Sigma_c, tau_c``, scaled Minkowski sum, and relational
``and`` blob) directly on frozen ``Qwen3.5-4B`` text hidden states:

  1. Confirm (Anisotropic Blobs & Table-2 Anonymization): Extracts 576
     single-object embeddings (8 objects x 6 colors x 4 materials x 3
     positions), subtracts concept means, and measures conditional recovery
     under fixed material or color.
  2. Extend (Scaled Minkowski Decomposition & Rank-j Sweep): Evaluates
     2-object composites via projected-gradient convex SOCP with relational
     ``B_and`` swept over ``j in {0, 4, 12, 24, 48, 72}``.
  3. Falsify:
     - F1 (Non-Abelian Order Blindness): ``A authorizes B`` vs.
       ``B authorizes A`` has zero order bits under commutative Minkowski sums.
     - F2 (Duplicate-Instance Collapse): Two instances of the same concept
       collapse to identical SOCP components (``cos(x*_1, x*_2) = 1.0``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import random
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


OBJECTS = [
    "cube", "sphere", "cylinder", "pyramid",
    "cone", "prism", "torus", "helix",
]
COLORS = ["red", "blue", "green", "yellow", "purple", "orange"]
MATERIALS = ["metal", "rubber", "glass", "wood"]
POSITIONS = ["on the left", "on the right", "in the center"]


@torch.no_grad()
def encode_texts(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: List[str],
    device: torch.device,
    layer_frac: float = 0.75,
) -> np.ndarray:
    """Extract last-token hidden states at a fractional transformer depth.

    Args:
        model: Frozen causal language model in eval mode.
        tokenizer: Tokenizer matching ``model``.
        texts: List of input prompt strings.
        device: Compute device for forward passes.
        layer_frac: Fractional depth in ``(0, 1]`` selecting the hidden layer.

    Returns:
        Array of shape ``(len(texts), hidden_size)`` containing float32
        last-token representations.
    """
    vecs = []
    n_layers = len(model.model.layers)
    target_layer = max(
        1, min(n_layers - 1, int(round(n_layers * layer_frac)))
    )
    for txt in texts:
        ids = tokenizer(txt, return_tensors="pt").input_ids.to(device)
        out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
        h = (
            out.hidden_states[target_layer][0, -1, :]
            .detach()
            .float()
            .cpu()
            .numpy()
        )
        vecs.append(h)
    return np.stack(vecs, axis=0)


def ridge_probe_acc(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    n_cls: int,
    lam: float = 1.0,
) -> float:
    """Fit a dual ridge linear classifier and return test accuracy.

    Args:
        x_tr: Training feature matrix of shape ``(n_train, d)``.
        y_tr: Training integer class labels of shape ``(n_train,)``.
        x_te: Evaluation feature matrix of shape ``(n_test, d)``.
        y_te: Evaluation integer class labels of shape ``(n_test,)``.
        n_cls: Total number of target classes.
        lam: L2 regularization coefficient.

    Returns:
        Classification accuracy in ``[0.0, 1.0]``.
    """
    y_mat = np.zeros((len(y_tr), n_cls), dtype=np.float64)
    y_mat[np.arange(len(y_tr)), y_tr] = 1.0
    kernel = x_tr @ x_tr.T + lam * np.eye(len(x_tr))
    alpha = np.linalg.solve(kernel, y_mat)
    scores = (x_te @ x_tr.T) @ alpha
    preds = scores.argmax(axis=1)
    return float((preds == y_te).mean())


def fit_blob(zs: np.ndarray, k_pcs: int = 32) -> Dict[str, Any]:
    """Fit an anisotropic Mahalanobis ellipsoid blob to embedding samples.

    Args:
        zs: Embedding matrix of shape ``(n_samples, d)``.
        k_pcs: Maximum number of principal components to retain.

    Returns:
        Dictionary containing ``mu`` (centroid), ``U`` (basis), ``var`` and
        ``std`` (eigenvalue variance/std), and ``tau`` (95th-percentile
        Mahalanobis radius).
    """
    mu = zs.mean(axis=0)
    zc = zs - mu
    _, sing, vt = np.linalg.svd(zc, full_matrices=False)
    k = min(k_pcs, vt.shape[0])
    basis = vt[:k].T
    var = (sing[:k] ** 2) / max(1, len(zs) - 1)
    var = np.maximum(var, 1e-6)
    coords = zc @ basis
    rhos = np.linalg.norm(coords / np.sqrt(var)[None, :], axis=1)
    tau = float(np.percentile(rhos, 95))
    return {
        "mu": mu,
        "U": basis,
        "var": var,
        "std": np.sqrt(var),
        "tau": tau,
    }


def solve_minkowski_socp_pgd(
    e: np.ndarray,
    blobs: List[Dict[str, Any]],
    w_min: float = 0.1,
    w_max: float = 1.5,
    steps: int = 180,
    lr: float = 0.08,
) -> Tuple[List[np.ndarray], List[float], float]:
    """Solve the Concept-Blobs scaled Minkowski convex SOCP via PGD.

    Minimizes ``||e - sum_c (w_c mu_c + U_c beta_c)||^2`` subject to
    ``||Lambda_c^{-1/2} beta_c|| <= tau_c * w_c`` with
    ``w_min <= w_c <= w_max``.

    Args:
        e: Target composite embedding vector of shape ``(d,)``.
        blobs: List of fitted blob dictionaries from ``fit_blob``.
        w_min: Lower bound on scalar blob weight ``w_c``.
        w_max: Upper bound on scalar blob weight ``w_c``.
        steps: Number of projected gradient descent iterations.
        lr: Gradient step size.

    Returns:
        Tuple ``(xs, ws, cos_rec)`` containing recovered per-blob vectors,
        scalar weights, and cosine similarity between reconstruction and ``e``.
    """
    m = len(blobs)
    ws = [0.5 for _ in range(m)]
    betas = [np.zeros(b["U"].shape[1], dtype=np.float64) for b in blobs]

    for _ in range(steps):
        recon = np.zeros_like(e)
        for i, blob in enumerate(blobs):
            recon += ws[i] * blob["mu"] + blob["U"] @ betas[i]
        diff = recon - e
        for i, blob in enumerate(blobs):
            gw = float(np.dot(diff, blob["mu"]))
            gb = blob["U"].T @ diff
            mu_n2 = float(np.dot(blob["mu"], blob["mu"])) + 1e-6
            ws[i] = float(np.clip(ws[i] - (lr / mu_n2) * gw, w_min, w_max))
            betas[i] = betas[i] - lr * gb
            scaled = betas[i] / blob["std"]
            nrm = float(np.linalg.norm(scaled))
            lim = blob["tau"] * ws[i]
            if nrm > lim and nrm > 1e-12:
                betas[i] *= lim / nrm

    recon = np.zeros_like(e)
    xs = []
    for i, blob in enumerate(blobs):
        recon += ws[i] * blob["mu"] + blob["U"] @ betas[i]
        alpha = betas[i] / max(1e-6, ws[i])
        xs.append(blob["mu"] + blob["U"] @ alpha)
    denom = max(1e-12, float(np.linalg.norm(recon) * np.linalg.norm(e)))
    cos_rec = float(np.dot(recon, e) / denom)
    return xs, ws, cos_rec


def main() -> None:
    """Run the Case 2 Concept-Blobs audit and write the evidence JSON."""
    ap = argparse.ArgumentParser(
        description="Run Case 2 Concept-Blobs confirm/extend/falsify audit"
    )
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="fp32")
    ap.add_argument("--seed", type=int, default=20261219)
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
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

    # 1. Single-object dataset: 8 x 6 x 4 x 3 = 576 samples.
    single_texts: List[str] = []
    s_obj: List[int] = []
    s_col: List[int] = []
    s_mat: List[int] = []
    for oi, obj in enumerate(OBJECTS):
        for ci, col in enumerate(COLORS):
            for mi, mat in enumerate(MATERIALS):
                for pos in POSITIONS:
                    single_texts.append(
                        f"A {col} {mat} {obj} located {pos}."
                    )
                    s_obj.append(oi)
                    s_col.append(ci)
                    s_mat.append(mi)
    z_mat = encode_texts(model, tokenizer, single_texts, device)
    s_obj_a = np.array(s_obj)
    s_col_a = np.array(s_col)
    s_mat_a = np.array(s_mat)

    z_anon = z_mat.copy()
    blobs_by_obj: Dict[int, Dict[str, Any]] = {}
    for oi in range(len(OBJECTS)):
        idx = np.where(s_obj_a == oi)[0]
        blobs_by_obj[oi] = fit_blob(z_mat[idx], k_pcs=32)
        z_anon[idx] = z_mat[idx] - blobs_by_obj[oi]["mu"]

    all_idx = list(range(len(z_mat)))
    rng.shuffle(all_idx)
    cut = int(0.7 * len(all_idx))
    tr, te = np.array(all_idx[:cut]), np.array(all_idx[cut:])

    confirm_table2 = {
        "raw_object_acc": round(
            ridge_probe_acc(
                z_mat[tr], s_obj_a[tr], z_mat[te], s_obj_a[te], len(OBJECTS)
            ),
            4,
        ),
        "raw_color_acc": round(
            ridge_probe_acc(
                z_mat[tr], s_col_a[tr], z_mat[te], s_col_a[te], len(COLORS)
            ),
            4,
        ),
        "raw_material_acc": round(
            ridge_probe_acc(
                z_mat[tr], s_mat_a[tr], z_mat[te], s_mat_a[te], len(MATERIALS)
            ),
            4,
        ),
        "anon_object_acc": round(
            ridge_probe_acc(
                z_anon[tr], s_obj_a[tr], z_anon[te], s_obj_a[te], len(OBJECTS)
            ),
            4,
        ),
        "anon_color_acc": round(
            ridge_probe_acc(
                z_anon[tr], s_col_a[tr], z_anon[te], s_col_a[te], len(COLORS)
            ),
            4,
        ),
        "anon_material_acc": round(
            ridge_probe_acc(
                z_anon[tr], s_mat_a[tr], z_anon[te], s_mat_a[te],
                len(MATERIALS),
            ),
            4,
        ),
        "chance_object": round(1.0 / len(OBJECTS), 4),
    }

    fixed_mat_accs = []
    for mi in range(len(MATERIALS)):
        tr_m = tr[s_mat_a[tr] == mi]
        te_m = te[s_mat_a[te] == mi]
        if len(tr_m) > 8 and len(te_m) > 4:
            fixed_mat_accs.append(
                ridge_probe_acc(
                    z_anon[tr_m],
                    s_obj_a[tr_m],
                    z_anon[te_m],
                    s_obj_a[te_m],
                    len(OBJECTS),
                )
            )
    fixed_col_accs = []
    for ci in range(len(COLORS)):
        tr_c = tr[s_col_a[tr] == ci]
        te_c = te[s_col_a[te] == ci]
        if len(tr_c) > 8 and len(te_c) > 4:
            fixed_col_accs.append(
                ridge_probe_acc(
                    z_anon[tr_c],
                    s_obj_a[tr_c],
                    z_anon[te_c],
                    s_obj_a[te_c],
                    len(OBJECTS),
                )
            )
    confirm_table2["anon_object_given_material_fixed"] = round(
        float(np.mean(fixed_mat_accs)), 4
    )
    confirm_table2["anon_object_given_color_fixed"] = round(
        float(np.mean(fixed_col_accs)), 4
    )

    def fit_dual_probe(
        x_in: np.ndarray,
        y_in: np.ndarray,
        n_cls: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Fit a full-data dual ridge probe for SOCP component scoring.

        Args:
            x_in: Feature matrix of shape ``(n, d)``.
            y_in: Class label array of shape ``(n,)``.
            n_cls: Number of classes.

        Returns:
            Tuple ``(x_in, alpha)`` storing dual weights.
        """
        y_mat = np.zeros((len(y_in), n_cls), dtype=np.float64)
        y_mat[np.arange(len(y_in)), y_in] = 1.0
        kernel = x_in @ x_in.T + 1.0 * np.eye(len(x_in))
        alpha = np.linalg.solve(kernel, y_mat)
        return x_in, alpha

    def apply_dual_probe(
        probe: Tuple[np.ndarray, np.ndarray],
        x_vec: np.ndarray,
    ) -> int:
        """Predict class index for a single vector using a fitted dual probe.

        Args:
            probe: ``(x_in, alpha)`` tuple from ``fit_dual_probe``.
            x_vec: Feature vector of shape ``(d,)``.

        Returns:
            Predicted integer class index.
        """
        x_in, alpha = probe
        return int(((x_vec[None, :] @ x_in.T) @ alpha).argmax())

    col_probe = fit_dual_probe(z_mat, s_col_a, len(COLORS))
    mat_probe = fit_dual_probe(z_mat, s_mat_a, len(MATERIALS))

    # 2. Dual-object composites: 80 calibration pairs, 60 disjoint eval pairs.
    def make_pair_sample() -> (
        Tuple[int, int, int, int, int, int, str, str, str]
    ):
        """Sample a distinct-concept two-object composite prompt triple.

        Returns:
            Tuple ``(o1, c1, m1, o2, c2, m2, t1, t2, tc_txt)``.
        """
        o1, o2 = rng.sample(range(len(OBJECTS)), 2)
        c1, c2 = rng.sample(range(len(COLORS)), 2)
        m1, m2 = rng.sample(range(len(MATERIALS)), 2)
        t1 = (
            f"A {COLORS[c1]} {MATERIALS[m1]} {OBJECTS[o1]} "
            "located on the left."
        )
        t2 = (
            f"A {COLORS[c2]} {MATERIALS[m2]} {OBJECTS[o2]} "
            "located on the right."
        )
        tc_txt = (
            f"A {COLORS[c1]} {MATERIALS[m1]} {OBJECTS[o1]} on the left and "
            f"a {COLORS[c2]} {MATERIALS[m2]} {OBJECTS[o2]} on the right."
        )
        return (o1, c1, m1, o2, c2, m2, t1, t2, tc_txt)

    and_cal = [make_pair_sample() for _ in range(80)]
    and_eval = [make_pair_sample() for _ in range(60)]
    e_cal_1 = encode_texts(model, tokenizer, [x[6] for x in and_cal], device)
    e_cal_2 = encode_texts(model, tokenizer, [x[7] for x in and_cal], device)
    e_cal_c = encode_texts(model, tokenizer, [x[8] for x in and_cal], device)
    residuals_and = []
    dark_matter_cos = []
    for i in range(len(and_cal)):
        basis_pair = np.stack([e_cal_1[i], e_cal_2[i]], axis=1)
        weights, _, _, _ = np.linalg.lstsq(
            basis_pair, e_cal_c[i], rcond=None
        )
        approx = basis_pair @ weights
        residuals_and.append(e_cal_c[i] - approx)
        denom = float(np.linalg.norm(approx) * np.linalg.norm(e_cal_c[i]))
        dark_matter_cos.append(float(np.dot(approx, e_cal_c[i]) / denom))
    r_and = np.stack(residuals_and, axis=0)

    e_eval_c = encode_texts(
        model, tokenizer, [x[8] for x in and_eval], device
    )
    rank_sweep = []
    for j_rank in [0, 4, 12, 24, 48, 72]:
        b_and = fit_blob(r_and, k_pcs=j_rank) if j_rank > 0 else None
        col_hits = mat_hits = both_hits = 0
        cos_recs = []
        for i, (o1, c1, m1, o2, c2, m2, *_rest) in enumerate(and_eval):
            blist = [blobs_by_obj[o1], blobs_by_obj[o2]]
            if b_and is not None:
                blist.append(b_and)
            xs, _, crec = solve_minkowski_socp_pgd(e_eval_c[i], blist)
            cos_recs.append(crec)
            pc1 = apply_dual_probe(col_probe, xs[0])
            pm1 = apply_dual_probe(mat_probe, xs[0])
            pc2 = apply_dual_probe(col_probe, xs[1])
            pm2 = apply_dual_probe(mat_probe, xs[1])
            c_ok = int(pc1 == c1) + int(pc2 == c2)
            m_ok = int(pm1 == m1) + int(pm2 == m2)
            col_hits += c_ok
            mat_hits += m_ok
            both_hits += int(c_ok == 2 and m_ok == 2)
        rank_sweep.append({
            "and_blob_rank_j": j_rank,
            "color_bind_acc": round(col_hits / (2.0 * len(and_eval)), 4),
            "material_bind_acc": round(mat_hits / (2.0 * len(and_eval)), 4),
            "joint_both_bind_acc": round(both_hits / len(and_eval), 4),
            "mean_recon_cos": round(float(np.mean(cos_recs)), 5),
        })

    # 3. Falsifier F1: Non-Abelian asymmetric order blindness.
    asym_pairs = []
    for _ in range(40):
        o1, o2 = rng.sample(range(len(OBJECTS)), 2)
        txt_ab = (
            f"In the ledger, the {OBJECTS[o1]} authorizes the {OBJECTS[o2]}."
        )
        txt_ba = (
            f"In the ledger, the {OBJECTS[o2]} authorizes the {OBJECTS[o1]}."
        )
        asym_pairs.append((o1, o2, txt_ab, txt_ba))
    e_ab = encode_texts(model, tokenizer, [x[2] for x in asym_pairs], device)
    e_ba = encode_texts(model, tokenizer, [x[3] for x in asym_pairs], device)
    real_cos_ab_ba = [
        float(
            np.dot(e_ab[i], e_ba[i])
            / (np.linalg.norm(e_ab[i]) * np.linalg.norm(e_ba[i]))
        )
        for i in range(len(asym_pairs))
    ]
    causal_order_hits = 0
    for o1, _o2, txt_ab, _txt_ba in asym_pairs[:20]:
        q = (
            f"{txt_ab} Question: which object is the authorizer? "
            "Answer in one word: "
        )
        ids = tokenizer(q, return_tensors="pt").input_ids.to(device)
        out = model(input_ids=ids, use_cache=False)
        pred_tok = tokenizer.decode(
            [int(out.logits[0, -1].argmax().item())]
        ).strip().lower()
        if (
            OBJECTS[o1].startswith(pred_tok)
            or pred_tok.startswith(OBJECTS[o1][:3])
        ):
            causal_order_hits += 1

    # 4. Falsifier F2: Duplicate-instance collapse.
    dup_samples = []
    for _ in range(40):
        oi = rng.randrange(len(OBJECTS))
        c1, c2 = rng.sample(range(len(COLORS)), 2)
        m1, m2 = rng.sample(range(len(MATERIALS)), 2)
        txt = (
            f"A {COLORS[c1]} {MATERIALS[m1]} {OBJECTS[oi]} on the left and "
            f"a {COLORS[c2]} {MATERIALS[m2]} {OBJECTS[oi]} on the right."
        )
        dup_samples.append((oi, c1, m1, c2, m2, txt))
    e_dup = encode_texts(
        model, tokenizer, [x[5] for x in dup_samples], device
    )
    b_and_best = fit_blob(r_and, k_pcs=12)
    dup_distinct_bind_hits = 0
    dup_identical_component_cos = []
    for i, (oi, c1, m1, c2, m2, _txt) in enumerate(dup_samples):
        xs, _, _ = solve_minkowski_socp_pgd(
            e_dup[i], [blobs_by_obj[oi], blobs_by_obj[oi], b_and_best]
        )
        denom = max(
            1e-12, float(np.linalg.norm(xs[0]) * np.linalg.norm(xs[1]))
        )
        dup_identical_component_cos.append(
            float(np.dot(xs[0], xs[1]) / denom)
        )
        pc1 = apply_dual_probe(col_probe, xs[0])
        pm1 = apply_dual_probe(mat_probe, xs[0])
        pc2 = apply_dual_probe(col_probe, xs[1])
        pm2 = apply_dual_probe(mat_probe, xs[1])
        ok_fwd = pc1 == c1 and pm1 == m1 and pc2 == c2 and pm2 == m2
        ok_swp = pc1 == c2 and pm1 == m2 and pc2 == c1 and pm2 == m1
        dup_distinct_bind_hits += int(ok_fwd or ok_swp)

    norm_single_mean = float(np.linalg.norm(z_mat, axis=1).mean())
    norm_comp_mean = float(np.linalg.norm(e_eval_c, axis=1).mean())
    norm_single_std = float(np.linalg.norm(z_mat, axis=1).std())

    report = {
        "schema_version": "atlas-pvft-concept-blobs-audit/v1",
        "paper_ref": (
            "24051_Concept_Blobs_The_Geomet.pdf (ICLR 2027 submission)"
        ),
        "model_dir": args.model_dir,
        "confirm_table2_anonymization": confirm_table2,
        "norm_geometry_vs_p89_unit_sphere": {
            "single_norm_mean": round(norm_single_mean, 4),
            "single_norm_std": round(norm_single_std, 4),
            "composite_norm_mean": round(norm_comp_mean, 4),
            "dark_matter_baseline_cos_mean": round(
                float(np.mean(dark_matter_cos)), 5
            ),
        },
        "extend_minkowski_and_rank_sweep": rank_sweep,
        "falsifier_f1_nonabelian_order": {
            "n_pairs": len(asym_pairs),
            "minkowski_unordered_set_symmetry": (
                "EXACT_COMMUTATIVE_0_ORDER_BITS "
                "(w1*B_A + w2*B_B == w2*B_B + w1*B_A)"
            ),
            "hidden_state_ab_vs_ba_cos_mean": round(
                float(np.mean(real_cos_ab_ba)), 5
            ),
            "causal_llm_order_acc": round(causal_order_hits / 20.0, 4),
        },
        "falsifier_f2_duplicate_instance_collapse": {
            "n_samples": len(dup_samples),
            "socp_component_cos_x1_vs_x2_mean": round(
                float(np.mean(dup_identical_component_cos)), 6
            ),
            "socp_distinct_dual_bind_acc": round(
                dup_distinct_bind_hits / len(dup_samples), 4
            ),
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    out_p = pathlib.Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(report, indent=2) + "\n").encode("utf-8")
    out_p.write_bytes(raw)
    print(
        json.dumps({
            "status": "CONCEPT_BLOBS_AUDIT_COMPLETE",
            "out_json": str(out_p),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "confirm_table2": confirm_table2,
            "rank_sweep": rank_sweep,
            "f1_causal_order_acc": (
                report["falsifier_f1_nonabelian_order"]["causal_llm_order_acc"]
            ),
            "f2_dup_x1_x2_cos": (
                report["falsifier_f2_duplicate_instance_collapse"][
                    "socp_component_cos_x1_vs_x2_mean"
                ]
            ),
            "f2_dup_bind_acc": (
                report["falsifier_f2_duplicate_instance_collapse"][
                    "socp_distinct_dual_bind_acc"
                ]
            ),
            "elapsed_s": report["elapsed_s"],
        }),
        flush=True,
    )


if __name__ == "__main__":
    main()
