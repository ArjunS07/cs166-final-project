"""Are Gaussians born "too early" wasted? (vanilla run, saved checkpoints only)

Hypothesis: a Gaussian born at octave l (by its screen size) before the next-coarser
octave l+1 has been fit is fixing error that is really coarse misplacement. Such
births should die (prune / split away) or drift more than births of the same octave
made after octave l+1 is fit.

Method:
  - Identify each Gaussian across checkpoints by (birth_step, birth_pos).
  - Its octave = floor(log2(screen sigma in px)) at the first checkpoint it appears in,
    screen sigma = fx * max_scale / median distance to the cameras.
  - fit_step[l] = first step where bands_train/ratio_ema_l < rho (from TensorBoard).
  - "early" = born before fit_step[l+1]. The coarsest octave is never early.
  - Fate: present in the final checkpoint (survived), present at 15k; for survivors the
    drift from birth position in px and final opacity.
Birth time and octave both affect survival on their own, so the comparison that
matters is early vs on-time births *in the same birth-step bin* (different octaves),
and *in the same octave* (different bins).

Caveat: Gaussians born and gone between two checkpoints (1k apart) are never seen;
cohorts.json's `born` count shows how many that is per bin.

Usage:
    python hierarchical_gs/birth_timing.py --run-dir <run> --data-dir <scene> --factor 4
Writes <run>/birth_timing/birth_timing.json.
"""

import argparse
import json
import math
import pathlib
import re

import numpy as np
import torch

from hierarchical_gs.datasets.colmap import Parser

BIN = 1000


def ckpt_step(p: pathlib.Path) -> int:
    return int(re.search(r"ckpt_(\d+)_rank", p.name).group(1)) + 1


def keys_of(tr: dict) -> torch.Tensor:
    """Int64 identity per Gaussian from birth step and birth position (wrapping hash)."""
    b = tr["birth_step"].long()
    p = tr["birth_pos"].float().contiguous().view(torch.int32).long()
    k = b
    for i in range(3):
        k = k * 1000003 + p[:, i]
    return k


def fit_steps_from_tb(tb_dir: pathlib.Path, L: int, rho: float) -> list:
    from tensorboard.backend.event_processing.event_accumulator import (
        EventAccumulator,
    )

    ea = EventAccumulator(str(tb_dir), size_guidance={"scalars": 0})
    ea.Reload()
    out = []
    for l in range(L):
        tag = f"bands_train/ratio_ema_{l}"
        steps = (
            [e.step for e in ea.Scalars(tag) if e.value < rho]
            if tag in ea.Tags()["scalars"]
            else []
        )
        out.append(min(steps) if steps else math.inf)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--factor", type=int, default=4)
    ap.add_argument("--rhos", default="0.5,0.3")
    ap.add_argument("--min-cell", type=int, default=2000)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = pathlib.Path(args.run_dir)
    out = pathlib.Path(args.out) if args.out else run / "birth_timing"
    out.mkdir(parents=True, exist_ok=True)
    ckpts = sorted((run / "ckpts").glob("ckpt_*_rank0.pt"), key=ckpt_step)
    assert ckpts, "no checkpoints"

    parser = Parser(
        data_dir=args.data_dir, factor=args.factor, normalize=True, test_every=8
    )
    fx = float(next(iter(parser.Ks_dict.values()))[0, 0])
    cams = torch.from_numpy(parser.camtoworlds[:, :3, 3]).float().to(dev)
    W, H = next(iter(parser.imsize_dict.values()))
    L = int(np.floor(np.log2(min(H, W) - 1)) - 2) + 1
    print(f"fx={fx:.1f} image {W}x{H} L={L} cameras={len(cams)}")

    def px_per_unit(means: torch.Tensor) -> torch.Tensor:
        d = []
        for chunk in means.split(1 << 18):
            d.append(torch.cdist(chunk, cams).median(dim=1).values)
        return fx / torch.cat(d)

    # Pass over checkpoints: first observation of every Gaussian
    seen = torch.empty(0, dtype=torch.long, device=dev)
    rec = {k: [] for k in ("key", "birth", "kind", "octave", "first_step")}
    keys15 = None
    for p in ckpts:
        ck = torch.load(p, map_location=dev, weights_only=False)
        sp, tr = ck["splats"], ck["tracking"]
        tr = {k: v.to(dev) for k, v in tr.items()}
        k = keys_of(tr)
        new = ~torch.isin(k, seen)
        means = sp["means"][new].float()
        sig_px = torch.exp(sp["scales"][new]).max(dim=-1).values * px_per_unit(means)
        octave = torch.floor(torch.log2(sig_px.clamp_min(1e-6))).clamp(0, L - 1).long()
        rec["key"].append(k[new])
        rec["birth"].append(tr["birth_step"][new].long())
        rec["kind"].append(tr["birth_kind"][new].long())
        rec["octave"].append(octave)
        rec["first_step"].append(torch.full_like(octave, ckpt_step(p)))
        seen = torch.cat([seen, k[new]])
        if ckpt_step(p) == 15000:
            keys15 = k
        print(f"{p.name}: n={len(k)} new={int(new.sum())}")
        last = (ck, k)
        del sp
    rec = {n: torch.cat(v) for n, v in rec.items()}

    ck, kf = last
    survived = torch.isin(rec["key"], kf)
    alive15 = torch.isin(rec["key"], keys15) if keys15 is not None else survived
    # Survivor details (drift in px from birth, final opacity), aligned to rec
    sp, tr = ck["splats"], {k: v.to(dev) for k, v in ck["tracking"].items()}
    ppu = px_per_unit(sp["means"].float())
    drift_px = (sp["means"].float() - tr["birth_pos"].float()).norm(dim=-1) * ppu
    opa = torch.sigmoid(sp["opacities"].float())
    order = torch.argsort(kf)
    pos = torch.searchsorted(kf[order], rec["key"]).clamp_max(len(kf) - 1)
    idx = order[pos]
    drift = torch.where(survived, drift_px[idx], torch.nan)
    fop = torch.where(survived, opa[idx], torch.nan)

    cohorts = {}
    cj = run / "stats" / "cohorts.json"
    if cj.exists():
        cohorts = json.loads(cj.read_text()).get("cohort", {})

    rhos = [float(r) for r in args.rhos.split(",")]
    fits = {r: fit_steps_from_tb(run / "tb", L, r) for r in rhos}
    for r, f in fits.items():
        print(f"fit steps (rho={r}):", f)

    bins = (rec["birth"] // BIN).long()
    grid = {}
    for b in sorted(bins.unique().tolist()):
        row = {"born_total": cohorts.get(str(b), {}).get("born")}
        for l in range(L):
            m = (bins == b) & (rec["octave"] == l)
            n = int(m.sum())
            if n == 0:
                continue
            row[l] = {
                "n": n,
                "survived": float(survived[m].float().mean()),
                "alive15k": float(alive15[m].float().mean()),
                "drift_px_median": float(np.nanmedian(drift[m].cpu().numpy()))
                if survived[m].any()
                else None,
                "opacity_median": float(np.nanmedian(fop[m].cpu().numpy()))
                if survived[m].any()
                else None,
                "frac_split_born": float((rec["kind"][m] == 2).float().mean()),
            }
        row["observed"] = int((bins == b).sum())
        grid[b] = row

    summary = {}
    for r, fit in fits.items():
        fit_t = torch.tensor(
            [f if math.isfinite(f) else 1e9 for f in fit] + [0.0], device=dev
        )
        early = rec["birth"].float() < fit_t[(rec["octave"] + 1).clamp_max(L)]
        early &= rec["octave"] < L - 1
        # Within each birth bin: early vs on-time survival (cells with enough Gaussians)
        diffs, ws = [], []
        per_bin = {}
        for b in grid:
            m = bins == b
            me, mo = m & early, m & ~early
            if me.sum() >= args.min_cell and mo.sum() >= args.min_cell:
                se, so = (
                    survived[me].float().mean().item(),
                    survived[mo].float().mean().item(),
                )
                de = np.nanmedian(drift[me].cpu().numpy())
                do = np.nanmedian(drift[mo].cpu().numpy())
                per_bin[b] = {
                    "early_n": int(me.sum()),
                    "ontime_n": int(mo.sum()),
                    "early_survived": se,
                    "ontime_survived": so,
                    "early_drift_px": float(de),
                    "ontime_drift_px": float(do),
                }
                w = min(int(me.sum()), int(mo.sum()))
                diffs.append(se - so)
                ws.append(w)
        summary[str(r)] = {
            "fit_steps": [f if math.isfinite(f) else None for f in fit],
            "n_early": int(early.sum()),
            "n_ontime": int((~early).sum()),
            "survived_early": float(survived[early].float().mean()),
            "survived_ontime": float(survived[~early].float().mean()),
            "within_bin_survival_diff": float(np.average(diffs, weights=ws))
            if ws
            else None,
            "per_bin": per_bin,
        }
        s = summary[str(r)]
        print(
            f"rho={r}: early n={s['n_early']} surv={s['survived_early']:.3f} | "
            f"on-time n={s['n_ontime']} surv={s['survived_ontime']:.3f} | "
            f"within-bin diff (early - on-time) = {s['within_bin_survival_diff']}"
        )
        for b, v in per_bin.items():
            print(
                f"  bin {b:2d}: early {v['early_n']:8d} surv {v['early_survived']:.3f} drift {v['early_drift_px']:.2f}px"
                f" | on-time {v['ontime_n']:8d} surv {v['ontime_survived']:.3f} drift {v['ontime_drift_px']:.2f}px"
            )

    print("\nsurvival grid (rows: birth bin k = steps [k, k+1)k; cols: octave)")
    print("bin   observed/born   " + " ".join(f"   o{l}   " for l in range(L)))
    for b, row in grid.items():
        cells = []
        for l in range(L):
            c = row.get(l)
            cells.append(
                f"{c['survived']:.2f}({c['n'] // 1000:4d}k)"
                if c and c["n"] >= 1000
                else "     -     "
            )
        print(f"{b:3d}  {row['observed']:8d}/{row['born_total']}  " + " ".join(cells))

    result = {
        "L": L,
        "fx": fx,
        "bin": BIN,
        "grid": {
            str(k): {str(kk): vv for kk, vv in v.items()} for k, v in grid.items()
        },
        "summary": summary,
    }
    (out / "birth_timing.json").write_text(json.dumps(result, indent=1))
    print("wrote", out / "birth_timing.json")


if __name__ == "__main__":
    main()
