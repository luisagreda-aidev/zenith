"""Read-only: how much does each looped stage contribute? Val split only."""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h10b_loop_contraction_pilot import auc_macro, load_val  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--n", type=int, default=1024)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    sys.path.insert(0, a.repo)
    from zenith_core.frontier.multigrid_v5 import ZenithMedFoundV5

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
    K = tuple(bb.stage_loops)
    configs = {
        "trained " + str(K): K,
        "stage1 -> 1 loop": (1, K[1], K[2], K[3]),
        "stage2 -> 1 loop": (K[0], 1, K[2], K[3]),
        "stage3 -> 1 loop": (K[0], K[1], 1, K[3]),
        "stage4 -> 1 loop": (K[0], K[1], K[2], 1),
        "all stages 1 loop": (1, 1, 1, 1),
    }
    out = {}
    for item in a.data:
        nm, path = item.split("=", 1)
        x, y = load_val(path, a.n)
        head = model.heads[nm]
        row = {}
        t0 = time.time()
        for cname, ks in configs.items():
            probs = []
            with torch.no_grad():
                for i in range(0, len(x), a.bs):
                    h = bb.stem(x[i : i + a.bs])
                    h = bb.stage1(h, loops=ks[0])
                    h = bb.down12(h)
                    h = bb.stage2(h, loops=ks[1])
                    h = bb.down23(h)
                    h = bb.stage3(h, loops=ks[2])
                    h = bb.down34(h)
                    h = bb.stage4(h, loops=ks[3])
                    probs.append(torch.softmax(head(bb._pool(h)), -1).numpy())
            pr = np.concatenate(probs)
            row[cname] = {
                "val_auc": round(auc_macro(pr, y), 4),
                "val_acc": round(float((pr.argmax(1) == y).mean()), 4),
            }
        out[nm] = {"n": len(x), "res": int(x.shape[-1]), "configs": row}
        print(f"[{nm}] n={len(x)} res={x.shape[-1]} ({time.time() - t0:.0f}s)")
        for c, v in row.items():
            print(f"   {c:26s} AUC {v['val_auc']:.4f}  ACC {v['val_acc']:.4f}", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
