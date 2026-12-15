#!/usr/bin/env python3
"""
Stratified Bootstrap 95% Confidence Intervals & Paired Statistical Tests (DeLong + Paired Bootstrap)
for H4 ("beats" significance rule) and H6 (external clinical validation).

Rule (H4): Model A "beats" reference R ONLY if the lower bound of A's 95% CI is strictly > R.
Otherwise the difference is classified as "comparable" (or "below" if upper CI < R).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
from scipy.stats import norm, rankdata


def _binary_roc_auc_fast(y_bin: np.ndarray, scores: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney ROC-AUC (matches sklearn.metrics.roc_auc_score to 1e-15)."""
    y = y_bin.reshape(-1)
    n_pos = int(np.sum(y == 1))
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores.reshape(-1), method="average")
    sum_pos = float(np.sum(ranks[y == 1]))
    return (sum_pos - n_pos * (n_pos + 1) * 0.5) / float(n_pos * n_neg)


def compute_auc(probs: np.ndarray, targets: np.ndarray, is_multilabel: bool) -> float:
    if is_multilabel:
        aucs = []
        for c in range(targets.shape[1]):
            v = _binary_roc_auc_fast(targets[:, c], probs[:, c])
            if np.isfinite(v):
                aucs.append(v)
        return float(np.mean(aucs)) if aucs else float("nan")

    y_true = targets.reshape(-1).astype(np.int64)
    n_classes = probs.shape[1]
    if n_classes == 2:
        return _binary_roc_auc_fast(y_true, probs[:, 1])
    aucs = []
    for c in range(n_classes):
        v = _binary_roc_auc_fast((y_true == c).astype(np.int32), probs[:, c])
        if np.isfinite(v):
            aucs.append(v)
    return float(np.mean(aucs)) if aucs else float("nan")


def compute_acc(probs: np.ndarray, targets: np.ndarray, is_multilabel: bool) -> float:
    if is_multilabel:
        return float(((probs >= 0.5).astype(np.float32) == targets).mean() * 100.0)
    y_true = targets.reshape(-1).astype(np.int64)
    return float((probs.argmax(axis=1) == y_true).mean() * 100.0)


def _stratified_sample_indices(
    targets: np.ndarray,
    is_multilabel: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    n = len(targets)
    if is_multilabel:
        # Stratify by whether any positive label is present + resample indices
        has_pos = (targets.sum(axis=1) > 0).astype(np.int64)
        idx_parts = []
        for cls in (0, 1):
            pool = np.where(has_pos == cls)[0]
            if len(pool) > 0:
                idx_parts.append(rng.choice(pool, size=len(pool), replace=True))
        return np.concatenate(idx_parts)

    y_flat = targets.reshape(-1).astype(np.int64)
    idx_parts = []
    for cls in np.unique(y_flat):
        pool = np.where(y_flat == cls)[0]
        idx_parts.append(rng.choice(pool, size=len(pool), replace=True))
    return np.concatenate(idx_parts)


def stratified_bootstrap_auc(
    probs: np.ndarray,
    targets: np.ndarray,
    is_multilabel: bool,
    n_resamples: int = 2000,
    seed: int = 2026,
    cluster_ids: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Compute point AUC + 95% percentile CI via stratified (or patient-clustered) bootstrap."""
    point_auc = compute_auc(probs, targets, is_multilabel)
    point_acc = compute_acc(probs, targets, is_multilabel)
    rng = np.random.default_rng(seed)
    boot_aucs = np.empty(n_resamples, dtype=np.float64)

    if cluster_ids is not None:
        unique_clusters = np.unique(cluster_ids)
        cluster_to_idx = {c: np.where(cluster_ids == c)[0] for c in unique_clusters}
        n_cl = len(unique_clusters)
        for b in range(n_resamples):
            sampled_cl = rng.choice(unique_clusters, size=n_cl, replace=True)
            idx = np.concatenate([cluster_to_idx[c] for c in sampled_cl])
            val = compute_auc(probs[idx], targets[idx], is_multilabel)
            boot_aucs[b] = val
    else:
        for b in range(n_resamples):
            idx = _stratified_sample_indices(targets, is_multilabel, rng)
            boot_aucs[b] = compute_auc(probs[idx], targets[idx], is_multilabel)

    valid = boot_aucs[np.isfinite(boot_aucs)]
    ci_lo, ci_hi = np.percentile(valid, [2.5, 97.5])
    return {
        "n_samples": int(len(targets)),
        "n_resamples": int(len(valid)),
        "auc": round(float(point_auc), 5),
        "ci95_low": round(float(ci_lo), 5),
        "ci95_high": round(float(ci_hi), 5),
        "boot_std": round(float(np.std(valid, ddof=1)), 5),
        "acc": round(float(point_acc), 2),
    }


def _delong_midranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    sorted_x = x[order]
    n = len(x)
    mid = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        mid[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    out = np.empty(n, dtype=np.float64)
    out[order] = mid
    return out


def delong_paired_test_binary(
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
) -> dict[str, float]:
    """Exact two-sided paired DeLong test (Sun & Xu 2014 fast algorithm) for binary ROC-AUC."""
    y = y_true.reshape(-1).astype(np.int64)
    pos_mask = y == 1
    neg_mask = y == 0
    m = int(pos_mask.sum())
    n = int(neg_mask.sum())
    if m < 2 or n < 2:
        return {"auc_a": float("nan"), "auc_b": float("nan"), "diff": float("nan"), "z": float("nan"), "p_value": float("nan")}

    preds = np.vstack([score_a.astype(np.float64), score_b.astype(np.float64)])
    k = preds.shape[0]
    tx = np.empty((k, m), dtype=np.float64)
    ty = np.empty((k, n), dtype=np.float64)
    tz = np.empty((k, m + n), dtype=np.float64)

    for r in range(k):
        px = preds[r, pos_mask]
        py = preds[r, neg_mask]
        tx[r] = _delong_midranks(px)
        ty[r] = _delong_midranks(py)
        tz[r] = _delong_midranks(np.concatenate([px, py]))

    aucs = (tz[:, :m].sum(axis=1) / m - (m + 1.0) / 2.0) / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    cov = sx / m + sy / n
    diff = float(aucs[0] - aucs[1])
    var_diff = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var_diff <= 1e-18:
        z = 0.0
        p_val = 1.0
    else:
        z = diff / np.sqrt(var_diff)
        p_val = float(2.0 * norm.sf(abs(z)))
    return {
        "auc_a": round(float(aucs[0]), 5),
        "auc_b": round(float(aucs[1]), 5),
        "diff": round(diff, 5),
        "se": round(float(np.sqrt(max(var_diff, 0.0))), 5),
        "z": round(float(z), 4),
        "p_value": float(f"{p_val:.4e}"),
    }


def paired_bootstrap_auc_test(
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    targets: np.ndarray,
    is_multilabel: bool,
    n_resamples: int = 2000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Paired stratified bootstrap comparing Model A vs Model B on the exact same test samples."""
    auc_a = compute_auc(probs_a, targets, is_multilabel)
    auc_b = compute_auc(probs_b, targets, is_multilabel)
    obs_diff = auc_a - auc_b
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples, dtype=np.float64)

    for b in range(n_resamples):
        idx = _stratified_sample_indices(targets, is_multilabel, rng)
        diffs[b] = compute_auc(probs_a[idx], targets[idx], is_multilabel) - compute_auc(
            probs_b[idx], targets[idx], is_multilabel
        )

    valid = diffs[np.isfinite(diffs)]
    ci_lo, ci_hi = np.percentile(valid, [2.5, 97.5])
    # Two-sided bootstrap p-value for H0: delta = 0
    p_le0 = float(np.mean(valid <= 0.0))
    p_ge0 = float(np.mean(valid >= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_le0, p_ge0)))

    out: dict[str, Any] = {
        "auc_a": round(float(auc_a), 5),
        "auc_b": round(float(auc_b), 5),
        "diff_a_minus_b": round(float(obs_diff), 5),
        "diff_ci95_low": round(float(ci_lo), 5),
        "diff_ci95_high": round(float(ci_hi), 5),
        "p_value_paired_bootstrap": round(p_two, 5),
        "significant_95": bool((ci_lo > 0.0) or (ci_hi < 0.0)),
    }
    if (not is_multilabel) and probs_a.shape[1] == 2:
        out["delong_binary"] = delong_paired_test_binary(targets, probs_a[:, 1], probs_b[:, 1])
    return out


def beats_reference_rule(ci_low: float, ci_high: float, ref_auc: float) -> str:
    """H4 strict rule: 'beats' ONLY if 95% CI lower bound > ref_auc; 'below' if CI upper < ref_auc."""
    if ci_low > ref_auc:
        return "beats"
    if ci_high < ref_auc:
        return "below"
    return "comparable"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute stratified bootstrap 95% CI and paired test from saved .npz probs.")
    parser.add_argument("--probs_a", type=str, required=True, help="Path to model A *_probs.npz")
    parser.add_argument("--probs_b", type=str, default="", help="Optional path to model B *_probs.npz for paired comparison")
    parser.add_argument("--mode", type=str, choices=("raw", "tta"), default="raw")
    parser.add_argument("--n_resamples", type=int, default=2000)
    parser.add_argument("--ref_auc", type=float, default=-1.0)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    da = np.load(args.probs_a)
    pa = da["raw_probs" if args.mode == "raw" else "tta_probs"]
    ya = da["targets"]
    is_ml = bool(da["is_multilabel"].item())
    res_a = stratified_bootstrap_auc(pa, ya, is_ml, n_resamples=args.n_resamples, seed=args.seed)
    out: dict[str, Any] = {"model_a": res_a}
    if args.ref_auc > 0:
        out["vs_ref"] = {
            "ref_auc": args.ref_auc,
            "verdict": beats_reference_rule(res_a["ci95_low"], res_a["ci95_high"], args.ref_auc),
        }
    if args.probs_b:
        db = np.load(args.probs_b)
        pb = db["raw_probs" if args.mode == "raw" else "tta_probs"]
        res_b = stratified_bootstrap_auc(pb, ya, is_ml, n_resamples=args.n_resamples, seed=args.seed)
        out["model_b"] = res_b
        out["paired_a_vs_b"] = paired_bootstrap_auc_test(
            pa, pb, ya, is_ml, n_resamples=args.n_resamples, seed=args.seed
        )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
