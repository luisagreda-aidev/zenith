"""Read-only pilot: does the trained Zenith v5 loop behave like the Lean contraction theorem says?

Uses only the `val` split. Writes nothing into the repo.
"""

import argparse
import json
import sys
import time

import numpy as np
import torch


def auc_binary(score: np.ndarray, pos: np.ndarray) -> float:
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), dtype=np.float64)
    s_sorted = score[order]
    i = 0
    r = np.empty(len(score), dtype=np.float64)
    while i < len(score):
        j = i
        while j + 1 < len(score) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        r[i : j + 1] = 0.5 * (i + j) + 1.0
        i = j + 1
    ranks[order] = r
    n_pos = int(pos.sum())
    n_neg = len(pos) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def auc_macro(probs: np.ndarray, y: np.ndarray) -> float:
    if probs.shape[1] == 2:
        return auc_binary(probs[:, 1], y == 1)
    vals = [auc_binary(probs[:, c], y == c) for c in range(probs.shape[1])]
    return float(np.nanmean(vals))


def load_val(npz: str, n: int):
    d = np.load(npz)
    imgs = d["val_images"][:n]
    y = d["val_labels"][:n].reshape(len(imgs), -1)[:, 0].astype(np.int64)
    if imgs.ndim == 3:
        imgs = np.repeat(imgs[..., None], 3, axis=-1)
    x = (imgs.astype(np.float32) / 127.5 - 1.0).transpose(0, 3, 1, 2).copy()
    return torch.from_numpy(x), y


@torch.no_grad()
def stage4_input(bb, x):
    h = bb.stem(x)
    h = bb.stage1(h)
    h = bb.down12(h)
    h = bb.stage2(h)
    h = bb.down23(h)
    h = bb.stage3(h)
    return bb.down34(h)


def step_params(stage, idx):
    a = torch.sigmoid(stage.alpha_logits[idx]).item()
    b = 0.5 * torch.sigmoid(stage.beta_logits[idx]).item()
    return a, b


def auto_step(stage, h, x0, idx):
    """Autonomous, undamped map: fixed (alpha, beta, e) of step `idx`, repeated."""
    a = torch.sigmoid(stage.alpha_logits[idx])
    b = 0.5 * torch.sigmoid(stage.beta_logits[idx])
    h_in = (1.0 - b) * h + b * x0 + stage.step_embed[idx]
    upd = stage.bound_scale * torch.tanh(stage.cell(h_in) / stage.bound_scale)
    return (1.0 - a) * h + a * upd


def spectral_norm_of_map(fn, h, iters=20):
    """Largest singular value of d fn / d h at h (power iteration on J^T J)."""
    v = torch.randn_like(h)
    v = v / v.norm()
    sigma = 0.0
    for _ in range(iters):
        _, jv = torch.autograd.functional.jvp(fn, h, v)
        sigma = jv.norm().item()
        _, jtjv = torch.autograd.functional.vjp(fn, h, jv)
        nrm = jtjv.norm().item()
        if nrm == 0.0:
            break
        v = jtjv / nrm
    return sigma


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data", nargs="+", required=True, help="name=path.npz (val split is used)")
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--jac_samples", type=int, default=6)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    sys.path.insert(0, a.repo)
    from zenith_core.frontier.multigrid_v5 import ZenithMedFoundV5

    torch.manual_seed(0)
    torch.set_num_threads(8)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = ZenithMedFoundV5(
        dataset_specs=ck["dataset_specs"],
        base_dim=ck["base_dim"],
        stage_loops=tuple(ck["stage_loops"]),
        test_extra_loops=ck["test_extra_loops"],
    )
    model.backbone.load_state_dict(ck["backbone_state_dict"], strict=True)
    model.heads.load_state_dict(ck["heads_state_dict"], strict=True)
    model.eval()
    bb = model.backbone
    st4 = bb.stage4
    K = st4.num_loops
    out = {"stage_loops": list(bb.stage_loops), "test_extra_loops": bb.test_extra_loops}

    # (a) trained step sizes and the theoretical contraction rate 1 - alpha*beta
    table = {}
    for name in ("stage1", "stage2", "stage3", "stage4"):
        st = getattr(bb, name)
        rows = []
        for t in range(st.max_loops):
            al, be = step_params(st, t)
            rows.append(
                {
                    "t": t,
                    "trained": t < st.num_loops,
                    "alpha": round(al, 4),
                    "beta": round(be, 4),
                    "rho_theory": round(1 - al * be, 4),
                }
            )
        table[name] = rows
    out["step_params"] = table
    for name, rows in table.items():
        print(
            name,
            [(r["alpha"], r["beta"], r["rho_theory"]) for r in rows if r["trained"]],
            flush=True,
        )

    datasets = {}
    for item in a.data:
        nm, path = item.split("=", 1)
        datasets[nm] = load_val(path, a.n)

    res = {}
    for nm, (x, y) in datasets.items():
        t0 = time.time()
        head = model.heads[nm]
        # (b) per-loop val AUC: code path (damped extra loops) vs autonomous undamped map
        T = a.steps
        probs_code = [[] for _ in range(T)]
        probs_auto = [[] for _ in range(T)]
        resid_code = np.zeros(T)
        resid_auto = np.zeros(T)
        per_sample_resid_K = []
        per_sample_conf_K = []
        nb = 0
        with torch.no_grad():
            for i in range(0, len(x), a.bs):
                xb = x[i : i + a.bs]
                x0 = stage4_input(bb, xb)
                h = x0
                for t in range(T):
                    h_new = st4.step_update(h, x0, t)
                    rel = (h_new - h).flatten(1).norm(dim=1) / h_new.flatten(1).norm(
                        dim=1
                    ).clamp_min(1e-8)
                    resid_code[t] += rel.sum().item()
                    h = h_new
                    lg = head(bb._pool(h))
                    probs_code[t].append(torch.softmax(lg, -1).numpy())
                    if t == K - 1:
                        per_sample_resid_K.append(rel.numpy())
                        per_sample_conf_K.append(torch.softmax(lg, -1).max(-1).values.numpy())
                # autonomous: trained steps 0..K-1 as trained, then repeat step K-1 undamped
                h = x0
                for t in range(T):
                    h_new = st4.step_update(h, x0, t) if t < K else auto_step(st4, h, x0, K - 1)
                    rel = (h_new - h).flatten(1).norm(dim=1) / h_new.flatten(1).norm(
                        dim=1
                    ).clamp_min(1e-8)
                    resid_auto[t] += rel.sum().item()
                    h = h_new
                    probs_auto[t].append(torch.softmax(head(bb._pool(h)), -1).numpy())
                nb += len(xb)
        auc_code = [round(auc_macro(np.concatenate(pc), y), 4) for pc in probs_code]
        auc_auto = [round(auc_macro(np.concatenate(pc), y), 4) for pc in probs_auto]
        acc_code = [
            round(float((np.concatenate(pc).argmax(1) == y).mean()), 4) for pc in probs_code
        ]
        acc_auto = [
            round(float((np.concatenate(pc).argmax(1) == y).mean()), 4) for pc in probs_auto
        ]
        pr = np.concatenate(per_sample_resid_K)
        pcf = np.concatenate(per_sample_conf_K)
        pK = np.concatenate(probs_code[K - 1])
        wrong = pK.argmax(1) != y
        res[nm] = {
            "n": int(len(x)),
            "res": int(x.shape[-1]),
            "K_trained": K,
            "val_auc_code_path": auc_code,
            "val_auc_autonomous": auc_auto,
            "val_acc_code_path": acc_code,
            "val_acc_autonomous": acc_auto,
            "rel_residual_code_path": [round(float(v / nb), 5) for v in resid_code],
            "rel_residual_autonomous": [round(float(v / nb), 5) for v in resid_auto],
            "error_detection_auroc_residual": round(auc_binary(pr, wrong), 4)
            if wrong.any()
            else None,
            "error_detection_auroc_1_minus_maxprob": round(auc_binary(1 - pcf, wrong), 4)
            if wrong.any()
            else None,
            "n_wrong": int(wrong.sum()),
            "resid_K_per_sample": pr.tolist(),
            "maxprob_K_per_sample": pcf.tolist(),
        }
        print(f"\n[{nm}] n={len(x)} res={x.shape[-1]} ({time.time() - t0:.0f}s)")
        print("  loops        :", list(range(1, T + 1)))
        print("  AUC code path:", auc_code)
        print("  AUC autonom. :", auc_auto)
        print("  ACC code path:", acc_code)
        print("  ACC autonom. :", acc_auto)
        print("  resid code   :", res[nm]["rel_residual_code_path"])
        print("  resid autonom:", res[nm]["rel_residual_autonomous"])
        print(
            "  error-detect AUROC: residual",
            res[nm]["error_detection_auroc_residual"],
            "| 1-maxprob",
            res[nm]["error_detection_auroc_1_minus_maxprob"],
            "| n_wrong",
            int(wrong.sum()),
            flush=True,
        )

        # (c) measured contraction factor of the step map vs theory, and Lipschitz of the cell
        jac = []
        for s in range(min(a.jac_samples, len(x))):
            xb = x[s : s + 1]
            with torch.no_grad():
                x0 = stage4_input(bb, xb)
                hs = [x0]
                for t in range(K):
                    hs.append(st4.step_update(hs[-1], x0, t))
            for t in (0, K - 1):
                al, be = step_params(st4, t)
                h_t = hs[t].clone()

                def f_step(hh, t=t, x0=x0):
                    return st4.step_update(hh, x0, t)

                h_in = ((1 - be) * h_t + be * x0 + st4.step_embed[t]).detach()

                def f_cell(aa):
                    return st4.bound_scale * torch.tanh(st4.cell(aa) / st4.bound_scale)

                jac.append(
                    {
                        "sample": s,
                        "t": t,
                        "rho_theory": round(1 - al * be, 4),
                        "rho_measured_step": round(spectral_norm_of_map(f_step, h_t), 4),
                        "lipschitz_cell_local": round(spectral_norm_of_map(f_cell, h_in), 4),
                    }
                )
        res[nm]["jacobian"] = jac
        for t in (0, K - 1):
            rs = [j for j in jac if j["t"] == t]
            print(
                f"  step t={t}: rho_theory={rs[0]['rho_theory']} | rho_measured min/med/max = "
                f"{min(r['rho_measured_step'] for r in rs)}/{sorted(r['rho_measured_step'] for r in rs)[len(rs) // 2]}/{max(r['rho_measured_step'] for r in rs)}"
                f" | Lip(cell) min/med/max = {min(r['lipschitz_cell_local'] for r in rs)}/{sorted(r['lipschitz_cell_local'] for r in rs)[len(rs) // 2]}/{max(r['lipschitz_cell_local'] for r in rs)}",
                flush=True,
            )

    # (d) OOD: images of dataset B through the pipeline, residual at loop K vs ID images
    names = list(datasets)
    ood = {}
    for nm in names:
        for other in names:
            if other == nm or datasets[other][0].shape[-1] != datasets[nm][0].shape[-1]:
                continue
            r_id = np.array(res[nm]["resid_K_per_sample"])
            c_id = np.array(res[nm]["maxprob_K_per_sample"])
            head = model.heads[nm]
            r_o, c_o = [], []
            xo = datasets[other][0]
            with torch.no_grad():
                for i in range(0, len(xo), a.bs):
                    xb = xo[i : i + a.bs]
                    x0 = stage4_input(bb, xb)
                    h = x0
                    for t in range(K):
                        h_new = st4.step_update(h, x0, t)
                        rel = (h_new - h).flatten(1).norm(dim=1) / h_new.flatten(1).norm(
                            dim=1
                        ).clamp_min(1e-8)
                        h = h_new
                    r_o.append(rel.numpy())
                    c_o.append(torch.softmax(head(bb._pool(h)), -1).max(-1).values.numpy())
            r_o, c_o = np.concatenate(r_o), np.concatenate(c_o)
            lab = np.concatenate([np.zeros(len(r_id), bool), np.ones(len(r_o), bool)])
            ood[f"{nm}<-{other}"] = {
                "auroc_residual": round(auc_binary(np.concatenate([r_id, r_o]), lab), 4),
                "auroc_1_minus_maxprob": round(
                    auc_binary(np.concatenate([1 - c_id, 1 - c_o]), lab), 4
                ),
                "mean_resid_id": round(float(r_id.mean()), 5),
                "mean_resid_ood": round(float(r_o.mean()), 5),
            }
            print(f"OOD {nm}<-{other}:", ood[f"{nm}<-{other}"], flush=True)
    out["ood"] = ood
    for nm in res:
        res[nm].pop("resid_K_per_sample")
        res[nm].pop("maxprob_K_per_sample")
    out["datasets"] = res
    out["provenance"] = {
        "torch": torch.__version__,
        "device": "cpu",
        "split": "val",
        "ckpt": a.ckpt,
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print("written", a.out)


if __name__ == "__main__":
    main()
