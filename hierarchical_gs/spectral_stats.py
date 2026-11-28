"""Measure the constants behind the spectral Fermi estimates (no training).

1. Visibility / coverage (occlusion-aware), from the final checkpoint:
   render every training view with per-Gaussian RGB colours; the gradient of the
   summed image w.r.t. a Gaussian's colour is its total blending weight in that view
   (in pixels). A Gaussian "contributes" to a view if that weight > thr px.
     f_i       fraction of training views Gaussian i contributes to
     coverage  N / mean #contributing Gaussians per view  (= 1 / mean f)
   Also: Gaussians that contribute to no view, and each Gaussian's octave
   (weight-averaged log2 of its screen sigma), so counts per octave can be compared
   with the image content per octave.
2. COLMAP reprojection error (sparse/0 points3D), in COLMAP and training pixels.
3. Image content per octave (training images, a trous bands):
     p_l(thr)  fraction of pixels with |band_l| > thr  (luminance; absolute thresholds
               and 3x a noise estimate from the finest band)
     edge_frac energy-weighted fraction of band_l with structure-tensor coherence > 0.5
               (1-D edge-like vs texture), structure tensor smoothed at the band's scale

Usage:
    python hierarchical_gs/spectral_stats.py --run-dir <run> --data-dir <scene> --factor 4
Writes <run>/spectral_stats/spectral_stats.json.
"""

import argparse
import json
import pathlib
import re

import numpy as np
import pycolmap
import torch
import torch.nn.functional as F

from hierarchical_gs.datasets.colmap import Dataset, Parser
from hierarchical_gs.pyramid import build_pyramid_fullres, calc_l_max, h2d

ABS_THRS = (0.005, 0.01, 0.02, 0.05)
CONTRIB_THRS = (0.1, 1.0)


def ckpt_step(p: pathlib.Path) -> int:
    return int(re.search(r"ckpt_(\d+)_rank", p.name).group(1))


def blur_to(x: torch.Tensor, level: int) -> torch.Tensor:
    """Gaussian-pyramid blur G_level (a trous), x: (N, C, H, W)."""
    C = x.shape[1]
    k = h2d.to(x).expand(C, 1, 5, 5)
    for l in range(level):
        d = 2**l
        x = F.conv2d(F.pad(x, (2 * d,) * 4, mode="reflect"), k, dilation=d, groups=C)
    return x


def content_stats(lum: torch.Tensor, l_max: int) -> dict:
    """lum: (1, 1, H, W) in [0, 1]. Per-band p_l and edge fraction."""
    bands, _ = build_pyramid_fullres(lum, l_max=l_max)  # (L, 1, 1, H, W)
    L = bands.shape[0]
    sigma_n = (bands[0].abs().median() / 0.6745).item()  # noise estimate, finest band
    out = {
        "sigma_noise": sigma_n,
        "p": [],
        "p_noise3": [],
        "edge_frac": [],
        "energy": [],
    }
    for l in range(L):
        b = bands[l]  # (1, 1, H, W)
        a = b.abs()
        out["p"].append([(a > t).float().mean().item() for t in ABS_THRS])
        out["p_noise3"].append((a > 3 * sigma_n).float().mean().item())
        gy, gx = torch.gradient(b[0, 0])
        J = torch.stack([gx * gx, gx * gy, gy * gy])[None]  # (1, 3, H, W)
        J = blur_to(J, l + 1)  # integrate at the band's scale
        jxx, jxy, jyy = J[0]
        tr = jxx + jyy
        disc = ((jxx - jyy) ** 2 + 4 * jxy**2).sqrt()
        coh = (disc / tr.clamp_min(1e-12)) ** 2  # ((l1 - l2) / (l1 + l2))^2
        e = b[0, 0] ** 2
        out["edge_frac"].append(((coh > 0.5).float() * e).sum().item() / e.sum().item())
        out["energy"].append(e.mean().item())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--factor", type=int, default=4)
    ap.add_argument("--test-every", type=int, default=8)
    ap.add_argument("--max-views", type=int, default=0, help="0 = all training views")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    dev = torch.device("cuda")
    run = pathlib.Path(args.run_dir)
    out = pathlib.Path(args.out) if args.out else run / "spectral_stats"
    out.mkdir(parents=True, exist_ok=True)
    result = {"run": str(run)}

    # ---- 2. COLMAP reprojection error -------------------------------------------
    sparse = pathlib.Path(args.data_dir) / "sparse" / "0"
    if not sparse.exists():
        sparse = pathlib.Path(args.data_dir) / "sparse"
    recon = pycolmap.Reconstruction(str(sparse))
    cam0 = next(iter(recon.cameras.values()))
    err = np.array([p.error for p in recon.points3D.values()], dtype=np.float64)
    track = np.array(
        [p.track.length() for p in recon.points3D.values()], dtype=np.float64
    )

    parser = Parser(
        data_dir=args.data_dir,
        factor=args.factor,
        normalize=True,
        test_every=args.test_every,
    )
    W, H = next(iter(parser.imsize_dict.values()))
    to_train_px = W / cam0.width
    result["colmap"] = {
        "colmap_width": cam0.width,
        "train_width": W,
        "n_points": len(err),
        "err_mean_colmap_px": float(err.mean()),
        "err_median_colmap_px": float(np.median(err)),
        "err_mean_train_px": float(err.mean() * to_train_px),
        "err_median_train_px": float(np.median(err) * to_train_px),
        "err_weighted_by_track_train_px": float(
            (err * track).sum() / track.sum() * to_train_px
        ),
        "track_length_median": float(np.median(track)),
    }
    print("colmap:", json.dumps(result["colmap"]))

    # ---- load final checkpoint --------------------------------------------------
    ckpts = sorted((run / "ckpts").glob("ckpt_*_rank0.pt"), key=ckpt_step)
    ck = torch.load(ckpts[-1], map_location=dev, weights_only=False)
    sp = {k: v.to(dev).float() for k, v in ck["splats"].items()}
    N = sp["means"].shape[0]
    means, quats = sp["means"], sp["quats"]
    scales = torch.exp(sp["scales"])
    max_scale = scales.max(dim=-1).values
    opac = torch.sigmoid(sp["opacities"])
    from gsplat.rendering import rasterization

    trainset = Dataset(parser, split="train")
    views = range(len(trainset))
    if args.max_views:
        views = np.unique(
            np.linspace(0, len(trainset) - 1, args.max_views).round().astype(int)
        )
    V = len(views)
    l_max = calc_l_max(H=H, W=W)
    L = l_max + 1
    print(f"N={N} views={V} {W}x{H} L={L}")

    n_contrib = {t: torch.zeros(N, device=dev) for t in CONTRIB_THRS}
    per_view = {t: [] for t in CONTRIB_THRS}
    w_total = torch.zeros(N, device=dev)
    w_logsig = torch.zeros(N, device=dev)
    w_max = torch.zeros(N, device=dev)
    content = []
    for vi, i in enumerate(views):
        d = trainset[int(i)]
        c2w = d["camtoworld"].to(dev)
        K = d["K"].to(dev)
        h, w = d["image"].shape[:2]
        colors = torch.zeros(N, 3, device=dev, requires_grad=True)
        img, _, _ = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opac,
            colors=colors,
            viewmats=torch.linalg.inv(c2w)[None],
            Ks=K[None],
            width=w,
            height=h,
            sh_degree=None,
            near_plane=0.01,
            far_plane=1e10,
            packed=False,
            rasterize_mode="classic",
        )
        img.sum().backward()
        wv = colors.grad.sum(-1) / 3.0  # per-Gaussian blending weight, in px
        with torch.no_grad():
            for t in CONTRIB_THRS:
                m = wv > t
                n_contrib[t] += m.float()
                per_view[t].append(int(m.sum()))
            w2c = torch.linalg.inv(c2w)
            z = (means @ w2c[:3, :3].T + w2c[:3, 3])[:, 2].clamp_min(1e-3)
            sig_px = K[0, 0] * max_scale / z
            w_total += wv
            w_logsig += wv * torch.log2(sig_px.clamp_min(1e-6))
            w_max = torch.maximum(w_max, wv)
            gt = d["image"].to(dev).float() / 255.0
            lum = (gt @ torch.tensor([0.299, 0.587, 0.114], device=dev))[None, None]
            content.append(content_stats(lum, l_max))
        if vi % 20 == 0:
            print(f"view {vi}/{V}: contributing(>1px)={per_view[1.0][-1]}")

    # ---- 1. visibility / coverage -----------------------------------------------
    vis = {}
    for t in CONTRIB_THRS:
        f = n_contrib[t] / V
        vis[str(t)] = {
            "f_mean": f.mean().item(),
            "f_median": f.median().item(),
            "f_quantiles_10_50_90": torch.quantile(
                f[torch.randperm(N, device=dev)[:1_000_000]],
                torch.tensor([0.1, 0.5, 0.9], device=dev),
            ).tolist(),
            "frac_never": (n_contrib[t] == 0).float().mean().item(),
            "mean_per_view": float(np.mean(per_view[t])),
            "coverage_N_over_per_view": N / max(float(np.mean(per_view[t])), 1.0),
        }
    seen = w_total > 0
    octave = torch.full((N,), -1, dtype=torch.long, device=dev)
    octave[seen] = torch.floor(w_logsig[seen] / w_total[seen]).clamp(0, L - 1).long()
    count_per_octave = [int((octave == l).sum()) for l in range(L)]
    weight_per_octave = [float(w_total[octave == l].sum()) for l in range(L)]
    result["visibility"] = vis
    result["gaussians"] = {
        "N": N,
        "views": V,
        "pixels_per_view": W * H,
        "N_over_pixels": N / (W * H),
        "count_per_octave": count_per_octave,
        "weight_px_per_octave": weight_per_octave,
        "unseen": int((~seen).sum()),
        "max_weight_quantiles_10_50_90": torch.quantile(
            w_max[torch.randperm(N, device=dev)[:1_000_000]],
            torch.tensor([0.1, 0.5, 0.9], device=dev),
        ).tolist(),
    }

    # ---- 3. content per octave ----------------------------------------------------
    def mean_of(key):
        return np.mean([c[key] for c in content], axis=0).tolist()

    result["content"] = {
        "abs_thresholds": ABS_THRS,
        "sigma_noise": float(np.mean([c["sigma_noise"] for c in content])),
        "p": mean_of("p"),  # [L][len(ABS_THRS)]
        "p_noise3": mean_of("p_noise3"),
        "edge_frac": mean_of("edge_frac"),
        "energy": mean_of("energy"),
    }

    print("\nvisibility:", json.dumps(vis, indent=1))
    print(f"N={N}  N/pixels={N / (W * H):.2f}  unseen={result['gaussians']['unseen']}")
    print(
        "octave  count      weight(px)   p(>0.01)  p(>0.02)  p(>3sn)  edge_frac  energy"
    )
    c = result["content"]
    for l in range(L):
        print(
            f"{l:5d}  {count_per_octave[l]:9d}  {weight_per_octave[l]:12.3g}   "
            f"{c['p'][l][1]:.3f}     {c['p'][l][2]:.3f}     {c['p_noise3'][l]:.3f}    "
            f"{c['edge_frac'][l]:.3f}     {c['energy'][l]:.2e}"
        )
    (out / "spectral_stats.json").write_text(json.dumps(result, indent=1))
    print("wrote", out / "spectral_stats.json")


if __name__ == "__main__":
    main()
