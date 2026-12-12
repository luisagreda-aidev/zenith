"""Unit tests for Zenith Frontier v5 Multigrid (28->64->128->224) & MedFound-v5."""

import torch

from benchmarks.medmnist_2d.frontier_multigrid.multigrid_data import (
    apply_mixup_cutmix_gpu,
    augment_medical_gpu,
)
from benchmarks.medmnist_2d.frontier_multigrid.pretrain_medfound import (
    FusedModelEMA,
    deep_supervision_soft_loss,
)
from zenith_core.frontier.architectures import count_parameters
from zenith_core.frontier.multigrid_v5 import (
    ConvNeXtMedFound,
    ConvNeXtMultigridBaseline,
    ZenithMedFoundV5,
    ZenithMultigridV5Net,
    calibrate_convnext_base_dim,
    calibrate_multigrid_base_dim,
)


def test_multigrid_v5_all_four_resolutions_and_cap():
    base_dim, params = calibrate_multigrid_base_dim(max_params=298_000, num_classes=14)
    assert params <= 298_000
    assert 162_900_000 / params >= 543.0

    model = ZenithMultigridV5Net(in_channels=3, num_classes=14, base_dim=base_dim)
    assert count_parameters(model) <= 298_000
    assert model.effective_depth(eval_mode=False) == 13
    assert model.effective_depth(eval_mode=True) == 15

    for res in (28, 64, 128, 224):
        x = torch.randn(2, 3, res, res)
        model.train()
        logits, loops = model.forward_with_loops(x)
        assert logits.shape == (2, 14)
        assert len(loops) == 4
        assert torch.isfinite(logits).all()

        model.eval()
        with torch.no_grad():
            ev_logits, ev_loops = model.forward_with_loops(x)
        assert ev_logits.shape == (2, 14)
        assert len(ev_loops) == 6
        assert torch.isfinite(ev_logits).all()


def test_medfound_v5_multi_dataset_export_and_deep_supervision():
    specs = {"breastmnist": (2, False), "chestmnist": (14, True)}
    found = ZenithMedFoundV5(dataset_specs=specs, base_dim=16)
    ema = FusedModelEMA(found, decay=0.95)

    for ds_name, (n_cls, is_ml) in specs.items():
        x = torch.randn(4, 3, 64, 64)
        x = augment_medical_gpu(x, isotropic=(ds_name == "breastmnist"), strength=0.8)
        y = torch.randint(0, 2, (4, n_cls)).float() if is_ml else torch.randint(0, n_cls, (4,))
        xm, ys = apply_mixup_cutmix_gpu(x, y, num_classes=n_cls, is_multilabel=is_ml)
        _, loops = found.forward_dataset(xm, ds_name)
        loss = deep_supervision_soft_loss(loops, ys, is_multilabel=is_ml)
        assert torch.isfinite(loss)
        loss.backward()
    ema.update(found)

    spec_net = found.export_specialist("breastmnist")
    x224 = torch.randn(2, 3, 224, 224)
    found.eval()
    spec_net.eval()
    with torch.no_grad():
        f_lg, _ = found.forward_dataset(x224, "breastmnist")
        s_lg = spec_net(x224)
    assert f_lg.shape == s_lg.shape == (2, 2)
    assert torch.isfinite(s_lg).all()


def test_convnext_multigrid_baseline_parity():
    base = ConvNeXtMultigridBaseline(in_channels=3, num_classes=9, base_dim=22)
    assert count_parameters(base) <= 305_000
    for res in (64, 224):
        out = base(torch.randn(2, 3, res, res))
        assert out.shape == (2, 9)
        assert torch.isfinite(out).all()


def test_v55_precision_strike_1m2_domain_rand_and_convnext_medfound():
    # 1. Zenith v5.5 (~1.2M params, >= 130x smaller than MedViTV2-L 162.9M)
    dim_v55, params_v55 = calibrate_multigrid_base_dim(max_params=1_250_000, num_classes=14)
    assert 900_000 <= params_v55 <= 1_250_000
    assert 162_900_000 / params_v55 >= 130.0

    # Domain randomization produces bounded finite outputs
    x_raw = torch.rand(4, 3, 64, 64) * 2.0 - 1.0
    x_dr = augment_medical_gpu(x_raw, isotropic=True, strength=1.0, domain_rand=True)
    assert x_dr.shape == x_raw.shape
    assert torch.isfinite(x_dr).all()
    assert x_dr.abs().max().item() <= 1.501

    # 2. ConvNeXt-MedFound-300K matched-pretraining ablation
    cn_dim, cn_params = calibrate_convnext_base_dim(max_params=301_500, num_classes=14)
    assert cn_params <= 301_500
    specs = {"dermamnist": (7, False), "bloodmnist": (8, False)}
    cn_found = ConvNeXtMedFound(dataset_specs=specs, base_dim=cn_dim)
    lg, loops = cn_found.forward_dataset(x_dr, "dermamnist")
    assert lg.shape == (4, 7)
    assert len(loops) == 1
    assert torch.isfinite(lg).all()

    cn_spec = ConvNeXtMultigridBaseline(in_channels=3, num_classes=7, base_dim=cn_dim)
    cn_spec.backbone.load_state_dict(cn_found.backbone.state_dict(), strict=True)
    cn_spec.classifier.load_state_dict(cn_found.heads["dermamnist"].state_dict(), strict=True)
    cn_found.eval()
    cn_spec.eval()
    with torch.no_grad():
        a, _ = cn_found.forward_dataset(x_raw, "dermamnist")
        b = cn_spec(x_raw)
    assert (a - b).abs().max().item() < 1e-5
