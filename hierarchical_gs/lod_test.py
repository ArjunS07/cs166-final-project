"""Zero-training-cost level-of-detail test on a trained (vanilla) 3DGS model.

Question: does vanilla 3DGS already contain a usable frequency LOD? Vanilla fits
coarse-to-fine, so if Gaussians are ordered (by birth step, size, ...) and only a
prefix is rendered, the prefix might render a clean low-pass version of the scene.

For each ordering and kept fraction k, renders the val views with the first k of the
Gaussians and compares against the ground truth band by band:
  - band_ratio[l]   mean |B_l(render) - B_l(gt)| / mean |B_l(gt)|    (1 = band missing)
  - lowpass_psnr[j] PSNR(G_j(render), G_j(gt)), G_j = image low-passed to octave j
                    (j = 0 is the full image, j = L the pyramid residual)
  - coverage        mean rendered alpha (holes show up here)
A good LOD prefix has small band ratios at coarse l and high low-pass PSNR at coarse j
even for small k. `random` is the control.

It also renders every saved checkpoint in full ("time" curve): what vanilla had at
step t, with N(t) Gaussians. Comparing a birth-order prefix of the final model against
the checkpoint with the same count shows what co-adaptation after birth costs.

Usage:
    python hierarchical_gs/lod_test.py --run-dir <run> --data-dir <scene> --factor 4
Writes <run>/lod/lod.json and <run>/lod/strip_<ordering>.jpg.
"""

import argparse
import json
import math
import pathlib
import re
import time

import imageio.v2 as imageio
import numpy as np
import torch
from gsplat.rendering import rasterization

from hierarchical_gs.datasets.colmap import Dataset, Parser
from hierarchical_gs.pyramid import build_pyramid_fullres, calc_l_max

ORDERINGS = ("birth", "scale", "opacity", "random")
FRACTIONS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 1.0)


def ordering(name: str, splats: dict, tracking: dict, seed: int = 0) -> torch.Tensor:
    """Indices of the Gaussians, most important (kept first) first."""
    n = splats["means"].shape[0]
    dev = splats["means"].device
    max_scale = splats["scales"].max(dim=-1).values  # log scale
    if name == "birth":
        # Earliest born first; ties (e.g. all SfM init points) broken by size, big first
        birth = tracking["birth_step"].to(dev).long()
        assert birth.shape[0] == n, "tracking state does not match the splats"
        rank_size = torch.argsort(torch.argsort(-max_scale))  # 0 = biggest
        return torch.argsort(birth * n + rank_size)
    if name == "scale":
        return torch.argsort(-max_scale)
    if name == "opacity":
        return torch.argsort(-splats["opacities"])
    if name == "random":
        g = torch.Generator(device="cpu").manual_seed(seed)
        return torch.randperm(n, generator=g).to(dev)
    raise ValueError(name)


def render(splats: dict, idx, data: dict, sh_degree: int, device):
    sel = (lambda t: t) if idx is None else (lambda t: t[idx])
    colors = torch.cat([sel(splats["sh0"]), sel(splats["shN"])], 1)
    img, alpha, _ = rasterization(
        means=sel(splats["means"]),
        quats=sel(splats["quats"]),
        scales=torch.exp(sel(splats["scales"])),
        opacities=torch.sigmoid(sel(splats["opacities"])),
        colors=colors,
        viewmats=torch.linalg.inv(data["camtoworld"].to(device)),
        Ks=data["K"].to(device),
        width=data["image"].shape[2],
        height=data["image"].shape[1],
        sh_degree=sh_degree,
        near_plane=0.01,
        far_plane=1e10,
        packed=False,
        rasterize_mode="classic",
    )
    return img.clamp(0, 1), alpha  # [1, H, W, 3], [1, H, W, 1]


def psnr(a, b) -> float:
    mse = (a - b).pow(2).mean().item()
    return 10 * math.log10(1.0 / max(mse, 1e-12))


class Accumulator:
    """Averages per-view metrics against the cached ground-truth pyramids."""

    def __init__(self, gts, l_max):
        self.gts = gts  # list of (gt image [1,3,H,W], bands, residual)
        self.l_max = l_max

    def metrics(self, renders_alphas) -> dict:
        L = self.l_max + 1
        band_err = np.zeros(L)
        band_gt = np.zeros(L)
        lp = np.zeros(L + 1)
        full, cov = 0.0, 0.0
        for (img, alpha), (gt, gb, gr) in zip(renders_alphas, self.gts):
            x = img.permute(0, 3, 1, 2)
            rb, rr = build_pyramid_fullres(x, l_max=self.l_max)
            band_err += (rb - gb).abs().mean(dim=(1, 2, 3, 4)).cpu().numpy()
            band_gt += gb.abs().mean(dim=(1, 2, 3, 4)).cpu().numpy()
            # G_j = residual + sum of bands j..L-1
            r_low, g_low = rr.clone(), gr.clone()
            lp[L] += psnr(r_low, g_low)
            for j in range(L - 1, -1, -1):
                r_low += rb[j]
                g_low += gb[j]
                lp[j] += psnr(r_low, g_low)
            full += psnr(x, gt)
            cov += alpha.mean().item()
        n = len(self.gts)
        return {
            "psnr": full / n,
            "coverage": cov / n,
            "band_ratio": (band_err / band_gt).tolist(),
            "lowpass_psnr": (lp / n).tolist(),
        }


def ckpt_step(p: pathlib.Path) -> int:
    return int(re.search(r"ckpt_(\d+)_rank", p.name).group(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--factor", type=int, default=4)
    ap.add_argument("--test-every", type=int, default=8)
    ap.add_argument("--views", type=int, default=0, help="0 = all val views")
    ap.add_argument("--orderings", default=",".join(ORDERINGS))
    ap.add_argument("--fractions", default=",".join(map(str, FRACTIONS)))
    ap.add_argument("--no-time-curve", action="store_true")
    ap.add_argument("--strip-view", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    device = torch.device("cuda")
    run = pathlib.Path(args.run_dir)
    out = pathlib.Path(args.out) if args.out else run / "lod"
    out.mkdir(parents=True, exist_ok=True)
    ckpts = sorted((run / "ckpts").glob("ckpt_*_rank0.pt"), key=ckpt_step)
    assert ckpts, f"no checkpoints in {run / 'ckpts'}"
    final = ckpts[-1]
    print("final checkpoint:", final)

    parser = Parser(
        data_dir=args.data_dir,
        factor=args.factor,
        normalize=True,
        test_every=args.test_every,
    )
    valset = Dataset(parser, split="val")
    ids = range(len(valset))
    if args.views:
        ids = np.unique(np.linspace(0, len(valset) - 1, args.views).round().astype(int))
    views = [torch.utils.data.default_collate([valset[int(i)]]) for i in ids]
    H, W = views[0]["image"].shape[1:3]
    l_max = calc_l_max(H=H, W=W)
    print(f"{len(views)} val views, {W}x{H}, l_max={l_max}")

    gts = []
    for d in views:
        gt = (d["image"].to(device) / 255.0).permute(0, 3, 1, 2)
        gb, gr = build_pyramid_fullres(gt, l_max=l_max)
        gts.append((gt, gb, gr))
    acc = Accumulator(gts, l_max)

    def load(path):
        ck = torch.load(path, map_location=device, weights_only=False)
        splats = {k: v.to(device) for k, v in ck["splats"].items()}
        return splats, ck.get("tracking", {})

    def evaluate(splats, idx):
        with torch.no_grad():
            ra = [render(splats, idx, d, 3, device) for d in views]
            return acc.metrics(ra)

    result = {
        "run": str(run),
        "final_ckpt": final.name,
        "l_max": l_max,
        "views": [int(i) for i in ids],
        "prefix": {},
        "time": [],
    }

    splats, tracking = load(final)
    n = splats["means"].shape[0]
    result["n_final"] = n
    fracs = [float(f) for f in args.fractions.split(",")]
    sd = views[min(args.strip_view, len(views) - 1)]
    for name in [n for n in args.orderings.split(",") if n]:  # "" = time curve only
        if name == "birth" and "birth_step" not in tracking:
            print("no birth tracking in checkpoint; skipping birth ordering")
            continue
        t0 = time.time()
        order = ordering(name, splats, tracking)
        rows, strip = [], []
        for f in fracs:
            k = max(1, round(f * n))
            idx = order[:k]
            m = evaluate(splats, idx)
            m.update(frac=f, n=k)
            if name == "birth":
                m["max_birth_step"] = int(tracking["birth_step"][idx.cpu()].max())
            rows.append(m)
            with torch.no_grad():
                img, _ = render(splats, idx, sd, 3, device)
            strip.append((img[0].cpu().numpy() * 255).astype(np.uint8)[::2, ::2])
            print(
                f"{name:8s} k={f:5.2f} psnr={m['psnr']:6.2f} cov={m['coverage']:.3f} "
                "ratio=" + " ".join(f"{r:.2f}" for r in m["band_ratio"])
            )
        result["prefix"][name] = rows
        gt_small = (sd["image"][0].numpy()).astype(np.uint8)[::2, ::2]
        grid = [
            np.concatenate(
                strip[i : i + 4]
                + [np.zeros_like(gt_small)] * (4 - len(strip[i : i + 4])),
                1,
            )
            for i in range(0, len(strip), 4)
        ]
        grid[-1][:, -gt_small.shape[1] :] = (
            gt_small  # GT in the last free slot (or last)
        )
        imageio.imwrite(out / f"strip_{name}.jpg", np.concatenate(grid, 0), quality=85)
        print(f"{name}: {time.time() - t0:.0f}s")

    if not args.no_time_curve:
        for p in ckpts:
            s, _ = load(p)
            m = evaluate(s, None)
            m.update(step=ckpt_step(p) + 1, n=s["means"].shape[0])
            result["time"].append(m)
            print(f"time step={m['step']:6d} n={m['n']:8d} psnr={m['psnr']:6.2f}")
            del s
            torch.cuda.empty_cache()

    (out / "lod.json").write_text(json.dumps(result, indent=1))
    print("wrote", out / "lod.json")


if __name__ == "__main__":
    main()
