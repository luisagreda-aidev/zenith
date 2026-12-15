"""Unit tests for the experimental Zenith v5 V-cycle (top-down feedback) and loop-loss modes."""

import os

import pytest
import torch
import torch.nn.functional as F

from zenith_core.frontier.architectures import count_parameters
from zenith_core.frontier.multigrid_v5 import ZenithMedFoundV5, ZenithMultigridV5Net
from zenith_core.frontier.vcycle_v5 import TopDownFeedback, ZenithVCycleV5Net

try:  # the benchmark package imports scikit-learn, which some machines cannot load
    from benchmarks.medmnist_2d.frontier_multigrid.loop_utility import loop_supervision_loss
    from benchmarks.medmnist_2d.frontier_multigrid.pretrain_medfound import (
        deep_supervision_soft_loss,
    )

    _HAVE_BENCH = True
except ImportError:
    _HAVE_BENCH = False

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_FOUNDATION = os.path.join(_REPO, "paper", "hf_release", "pytorch", "zenith_medfound_v5_297k.pt")


def _randomize_feedback(v: ZenithVCycleV5Net) -> None:
    with torch.no_grad():
        for lin in v.feedback.film:
            lin.weight.normal_(0.0, 1.0)
            lin.bias.normal_(0.0, 1.0)
        v.feedback.where_gain.fill_(1.5)


def _parent(base_dim: int = 16, num_classes: int = 5, is_multilabel: bool = False):
    torch.manual_seed(0)
    return ZenithMultigridV5Net(
        in_channels=3, num_classes=num_classes, base_dim=base_dim, is_multilabel=is_multilabel
    )


@pytest.mark.parametrize("res", [28, 64, 128, 224])
def test_vcycle_is_the_parent_at_init_and_with_one_cycle(res):
    net = _parent().eval()
    v = ZenithVCycleV5Net.from_specialist(net, cycles=2).eval()
    x = torch.randn(2, 3, res, res)
    with torch.no_grad():
        ref, ref_loops = net.forward_with_loops(x)
        out, loops = v.forward_with_loops(x)
        # zero-init feedback: two cycles reproduce the parent bit for bit
        assert torch.equal(out, ref)
        assert len(loops) == len(ref_loops)
        assert all(torch.equal(a, b) for a, b in zip(loops, ref_loops, strict=True))
        assert torch.equal(v(x), net(x))

        # once the feedback is non-trivial: 1 cycle is still the parent, 2 cycles are not
        _randomize_feedback(v)
        one, one_loops = v.forward_with_loops(x, cycles=1)
        assert torch.equal(one, ref)
        assert all(torch.equal(a, b) for a, b in zip(one_loops, ref_loops, strict=True))
        two, _ = v.forward_with_loops(x, cycles=2)
        assert torch.isfinite(two).all()
        assert not torch.equal(two, ref)


def test_vcycle_train_mode_matches_parent_shapes_and_extra_loops():
    net = _parent()
    v = ZenithVCycleV5Net.from_specialist(net, cycles=2)
    x = torch.randn(2, 3, 64, 64)
    v.train()
    logits, loops = v.forward_with_loops(x)
    assert logits.shape == (2, 5)
    assert len(loops) == net.backbone.stage_loops[3]
    v.eval()
    with torch.no_grad():
        _, ev_loops = v.forward_with_loops(x)
        _, more = v.forward_with_loops(x, extra_loops=4)
    assert len(ev_loops) == net.backbone.stage_loops[3] + net.backbone.test_extra_loops
    assert len(more) == net.backbone.stage_loops[3] + 4


def test_forward_all_cycles_agrees_with_forward():
    net = _parent().eval()
    v = ZenithVCycleV5Net.from_specialist(net, cycles=3).eval()
    _randomize_feedback(v)
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        per_cycle = v.forward_all_cycles(x)
        assert len(per_cycle) == 3
        assert torch.equal(per_cycle[0], net(x))  # cycle 1 never sees feedback
        assert torch.allclose(per_cycle[-1], v(x), atol=0.0, rtol=0.0)
        assert torch.equal(
            v.forward_all_cycles(x, cycles=2)[-1], v.forward_with_loops(x, cycles=2)[0]
        )


def test_feedback_parameter_budget():
    net = _parent(base_dim=26, num_classes=8)
    base = count_parameters(net)
    v = ZenithVCycleV5Net.from_specialist(net, cycles=2, feedback_rank=4)
    extra = count_parameters(v) - base
    c1, c2, c3, c4, r = 26, 52, 78, 104, 4
    expected = (c4 * r + r) + sum(r * 2 * c + 2 * c for c in (c1, c2, c3)) + 3 * (c4 + 1) + 3
    assert extra == expected == 2298
    assert extra == sum(p.numel() for p in v.feedback_parameters())
    assert extra / base < 0.01  # under 1% of the 297K specialist

    only12 = ZenithVCycleV5Net.from_specialist(_parent(base_dim=26), feedback_stages=(1, 2))
    assert sum(p.numel() for p in only12.feedback_parameters()) < extra
    with pytest.raises(ValueError):
        ZenithVCycleV5Net.from_specialist(_parent(), feedback_stages=(4,))


def test_feedback_gets_gradient_at_init_and_moves():
    net = _parent()
    v = ZenithVCycleV5Net.from_specialist(net, cycles=2).train()
    x = torch.randn(4, 3, 64, 64)
    y = torch.randint(0, 5, (4,))
    _, loops = v.forward_with_loops(x)
    loss = F.cross_entropy(loops[-1], y)
    loss.backward()
    for lin in v.feedback.film:
        assert lin.weight.grad is not None and lin.weight.grad.abs().sum() > 0
    assert v.feedback.where_gain.grad is not None
    assert (v.feedback.where_gain.grad.abs() > 0).all()
    # the backbone still trains through both cycles
    assert v.backbone.stage1.cell is not None
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in v.backbone.stage1.parameters()
    )

    opt = torch.optim.SGD(v.feedback_parameters(), lr=0.5)
    opt.step()
    assert v.feedback.where_gain.detach().abs().sum() > 0
    v.eval()
    with torch.no_grad():
        assert not torch.equal(
            v.forward_with_loops(x, cycles=2)[0], v.forward_with_loops(x, cycles=1)[0]
        )


def test_feedback_modulation_is_bounded():
    torch.manual_seed(0)
    fb = TopDownFeedback(top_channels=32, stage_channels=[8, 16], rank=4, max_gain=0.5)
    with torch.no_grad():
        for p in fb.parameters():
            p.normal_(0.0, 50.0)  # adversarially large weights
    top = torch.randn(3, 32, 7, 7) * 10.0
    for slot, c, hw in ((0, 8, 56), (1, 16, 28)):
        x0 = torch.randn(3, c, hw, hw)
        out = fb(top, slot, x0)
        assert torch.isfinite(out).all()
        assert (out.abs() <= 2.25 * x0.abs() + 0.5 + 1e-5).all()


def test_vcycle_backbone_keys_still_load_into_a_plain_backbone():
    net = _parent()
    v = ZenithVCycleV5Net.from_specialist(net, cycles=2)
    sd = v.state_dict()
    assert any(k.startswith("feedback.") for k in sd)
    plain = _parent()
    missing, unexpected = plain.load_state_dict(sd, strict=False)
    assert not missing
    assert all(k.startswith("feedback.") for k in unexpected)


@pytest.mark.skipif(not _HAVE_BENCH, reason="benchmark package (scikit-learn) not importable here")
@pytest.mark.parametrize("is_multilabel", [False, True])
def test_loop_supervision_loss_modes(is_multilabel):
    torch.manual_seed(0)
    loops = [torch.randn(6, 4) for _ in range(4)]
    target = torch.rand(6, 4)
    if not is_multilabel:
        target = target / target.sum(dim=-1, keepdim=True)
    deep = loop_supervision_loss(loops, target, is_multilabel=is_multilabel, mode="deep")
    ref = deep_supervision_soft_loss(loops, target, is_multilabel=is_multilabel)
    assert torch.equal(deep, ref)
    last = loop_supervision_loss(loops, target, is_multilabel=is_multilabel, mode="last")
    if is_multilabel:
        expected = F.binary_cross_entropy_with_logits(loops[-1], target)
    else:
        expected = -(target * F.log_softmax(loops[-1], dim=-1)).sum(dim=-1).mean()
    assert torch.allclose(last, expected)
    with pytest.raises(ValueError):
        loop_supervision_loss(loops, target, is_multilabel=is_multilabel, mode="progressive")


@pytest.mark.skipif(
    not os.path.exists(_FOUNDATION), reason="published foundation checkpoint not on disk"
)
def test_published_foundation_specialist_converts_without_changing_predictions():
    ck = torch.load(_FOUNDATION, map_location="cpu", weights_only=False)
    found = ZenithMedFoundV5(
        dataset_specs=ck["dataset_specs"],
        base_dim=ck["base_dim"],
        stage_loops=tuple(ck["stage_loops"]),
        test_extra_loops=ck["test_extra_loops"],
    )
    found.backbone.load_state_dict(ck["backbone_state_dict"], strict=True)
    found.heads.load_state_dict(ck["heads_state_dict"], strict=True)
    spec = found.export_specialist("dermamnist").eval()
    v = ZenithVCycleV5Net.from_specialist(spec, cycles=2).eval()
    torch.manual_seed(0)
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        assert torch.equal(v(x), spec(x))
    assert count_parameters(v) - count_parameters(spec) == 2298
