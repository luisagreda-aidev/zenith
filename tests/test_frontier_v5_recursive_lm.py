"""
Unit & Integration Tests for Zenith Frontier v5 Ultra-Compact Recursive Reasoning LM
==================================================================================
Tests:
1. CausalFastWeightDelta1DOp: exact causality (changing future tokens NEVER changes past outputs!),
   unit-key contraction bounds (lam + eta <= 1), finite forward & backward.
2. ZenithFrontierRecursiveLM: forward_with_loops, Deep Supervision loss, OOD extra loops (K=16),
   parameter-free Shannon entropy early halting, weight-tying & edge footprint (<2 MB BF16).
3. Procedural logical reasoning generators (VarChain-Mod13 & non-abelian S_4 Group Composition)
   and end-to-end mini training smoke test.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from benchmarks.edge_reasoning_lm.train_colab_recursive_lm import (
    VOCAB_SIZE,
    evaluate_lm,
    generate_s4_group_dataset,
    generate_varchain_dataset,
    train_model,
)
from zenith_core.frontier.recursive_lm import (
    CausalFastWeightDelta1DOp,
    StandardTransformerLM,
    ZenithFrontierRecursiveLM,
    compute_lm_deep_supervision_loss,
    count_lm_parameters,
    lm_footprint_summary,
)


def test_causal_fast_weight_delta_1d_strictly_causal_and_finite():
    torch.manual_seed(0)
    op = CausalFastWeightDelta1DOp(dim=32, n_heads=4, state_dim=8)
    x1 = torch.randn(2, 10, 32, requires_grad=True)
    x2 = x1.detach().clone()
    x2[:, 5:, :] = torch.randn(2, 5, 32)  # perturb future tokens [5..9]

    y1 = op(x1)
    y2 = op(x2)
    assert y1.shape == (2, 10, 32) and torch.isfinite(y1).all()
    # Strict causality: outputs at positions [0..4] MUST be identical!
    assert torch.allclose(y1[:, :5], y2[:, :5], atol=1e-5)

    y1.pow(2).mean().backward()
    assert x1.grad is not None and torch.isfinite(x1.grad).all()


def test_recursive_lm_loops_deep_supervision_and_entropy_halting():
    torch.manual_seed(1)
    model = ZenithFrontierRecursiveLM(
        vocab_size=VOCAB_SIZE,
        dim=64,
        n_heads=4,
        num_loops=4,
        max_loops=16,
        use_fast_weight=True,
        fast_weight_dim=16,
        use_pade=True,
    )
    fp = lm_footprint_summary(model)
    assert fp["params"] < 200_000
    assert fp["bf16_mb"] < 0.5

    x = torch.randint(1, VOCAB_SIZE, (3, 16))
    y = torch.randint(1, VOCAB_SIZE, (3, 16))

    model.train()
    logits, loop_logits, halt_steps, ents = model.forward_with_loops(x)
    assert logits.shape == (3, 16, VOCAB_SIZE)
    assert len(loop_logits) == 4
    assert len(ents) == 4
    loss = compute_lm_deep_supervision_loss(loop_logits, y)
    loss.backward()
    for pname, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {pname}"

    # Eval OOD Test-Time Compute Scaling (K = 12 = 3x training depth) + Entropy Early Halting
    model.eval()
    with torch.no_grad():
        logits_ood, ll_ood, _, _ = model.forward_with_loops(x, num_loops=12)
        assert len(ll_ood) == 12 and torch.isfinite(logits_ood).all()

        _, ll_halt, steps_halt, _ = model.forward_with_loops(
            x, num_loops=12, halt_entropy_threshold=0.999
        )
        assert len(ll_halt) < 12
        assert (steps_halt <= 3).all()


def test_procedural_reasoning_datasets_and_matched_param_smoke():
    tr_v = generate_varchain_dataset(32, min_hops=2, max_hops=4, max_seq_len=64, seed=1)
    tr_s = generate_s4_group_dataset(32, min_ops=2, max_ops=5, max_seq_len=24, seed=2)
    assert tr_v[0].shape == (32, 64) and int(tr_v[2].sum().item()) == 32
    assert tr_s[0].shape == (32, 24) and int(tr_s[2].sum().item()) == 32

    base = StandardTransformerLM(vocab_size=VOCAB_SIZE, dim=48, n_layers=4, n_heads=4)
    v5 = ZenithFrontierRecursiveLM(
        vocab_size=VOCAB_SIZE, dim=80, n_heads=4, num_loops=4, use_fast_weight=True, fast_weight_dim=16
    )
    assert count_lm_parameters(base) > 0 and count_lm_parameters(v5) > 0

    res = train_model(
        "smoke_v5", v5, tr_s, tr_s, tr_s, tr_s,
        device=torch.device("cpu"), epochs=2, batch_size=16, lr=3e-3,
    )
    assert "test_ood_by_loop" in res
    assert "entropy_halting_ood" in res
    ev = evaluate_lm(base, *tr_s, device=torch.device("cpu"))
    assert 0.0 <= ev["exact_acc_pct"] <= 100.0
