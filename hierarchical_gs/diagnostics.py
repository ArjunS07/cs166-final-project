"""Diagnostics for the spectral-curriculum experiments (see docs/diagnostics_spec.md).

Contents:
  * natural band energy of the training images
  * per-band error helpers and a small EMA tracker
  * snapshot images: depth, normals-from-depth, per-band error maps
  * flicker metric along a smooth camera path
  * DensifyRecorder + InstrumentedDefaultStrategy: densification event stats and
    per-Gaussian birth tracking (birth step / band / kind / position)
"""

import json
import os
import subprocess
from collections import defaultdict
from dataclasses import dataclass, fields
from typing import Any, Dict, Iterable, List, Optional, Tuple

import imageio
import numpy as np
import torch
import torch.nn.functional as F
from gsplat.strategy import DefaultStrategy
from gsplat.strategy.ops import reset_opa

from hierarchical_gs.pyramid import build_pyramid_fullres

# --------------------------------------------------------------------------------------
# Run metadata
# --------------------------------------------------------------------------------------


def git_commit() -> str:
    """Commit hash of the code being run: git if available, else $GIT_COMMIT."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except Exception:
        pass
    return os.environ.get("GIT_COMMIT", "unknown")


# --------------------------------------------------------------------------------------
# Band statistics
# --------------------------------------------------------------------------------------


@torch.no_grad()
def compute_natural_energy(
    loader: Iterable[Dict[str, torch.Tensor]],
    l_max: int,
    device: torch.device,
    max_images: Optional[int] = None,
) -> Tuple[torch.Tensor, float]:
    """Mean |band| of the zero-mean training images, in [0, 1] pixel units.

    Returns (band_energy [L] on CPU, residual_energy). The per-channel mean is
    removed first because losses are applied to error images, which have no DC.
    """
    band_sums, res_sum, n = None, 0.0, 0
    for i, batch in enumerate(loader):
        if max_images is not None and i >= max_images:
            break
        img = batch["image"].to(device).float() / 255.0  # N, H, W, C
        img = img.permute(0, 3, 1, 2)
        img = img - img.mean(dim=(2, 3), keepdim=True)
        bands, residual = build_pyramid_fullres(img, l_max=l_max)
        b = bands.abs().mean(dim=(1, 2, 3, 4))
        band_sums = b if band_sums is None else band_sums + b
        res_sum += residual.abs().mean().item()
        n += 1
    assert n > 0, "no training images"
    return (band_sums / n).cpu(), res_sum / n


def band_errors(
    err_bands: torch.Tensor, err_residual: torch.Tensor
) -> Tuple[List[float], float]:
    """Mean |error| per band (one GPU sync) and for the residual."""
    vals = torch.cat(
        [
            err_bands.detach().abs().mean(dim=(1, 2, 3, 4)),
            err_residual.abs().mean()[None],
        ]
    ).tolist()
    return vals[:-1], vals[-1]


class EMA:
    """Per-element exponential moving average with a true half-life (in updates)."""

    def __init__(self, halflife: float):
        self.alpha = 1.0 - 0.5 ** (1.0 / halflife)
        self.value: Optional[np.ndarray] = None

    def update(self, x: Iterable[float]) -> np.ndarray:
        x = np.asarray(list(x), dtype=np.float64)
        if self.value is None:
            self.value = x.copy()
        else:
            self.value += self.alpha * (x - self.value)
        return self.value


# --------------------------------------------------------------------------------------
# Snapshot images
# --------------------------------------------------------------------------------------


def _colormap(x: np.ndarray, name: str) -> np.ndarray:
    """x in [0, 1] (H, W) -> uint8 RGB via a matplotlib colormap."""
    import matplotlib

    rgb = matplotlib.colormaps[name](np.clip(x, 0.0, 1.0))[..., :3]
    return (rgb * 255).astype(np.uint8)


@torch.no_grad()
def normals_from_depth(depth: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """Camera-space normals from a depth map by finite differences.

    depth: [H, W]; K: [3, 3]. Returns [H, W, 3] unit normals (zeros where invalid).
    """
    H, W = depth.shape
    v, u = torch.meshgrid(
        torch.arange(H, device=depth.device, dtype=depth.dtype),
        torch.arange(W, device=depth.device, dtype=depth.dtype),
        indexing="ij",
    )
    x = (u + 0.5 - K[0, 2]) / K[0, 0] * depth
    y = (v + 0.5 - K[1, 2]) / K[1, 1] * depth
    P = torch.stack([x, y, depth], dim=-1)  # H, W, 3
    dx = torch.zeros_like(P)
    dy = torch.zeros_like(P)
    dx[:, 1:-1] = (P[:, 2:] - P[:, :-2]) / 2
    dy[1:-1] = (P[2:] - P[:-2]) / 2
    n = torch.cross(dx, dy, dim=-1)
    n = F.normalize(n, dim=-1)
    # Face the camera (camera looks down +z)
    n = torch.where(n[..., 2:3] > 0, -n, n)
    valid = depth > 0
    return n * valid[..., None]


def _downscale(img: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1:
        return img
    H, W = img.shape[:2]
    H2, W2 = H // factor, W // factor
    img = img[: H2 * factor, : W2 * factor]
    shape = (H2, factor, W2, factor) + img.shape[2:]
    return img.reshape(shape).mean(axis=(1, 3)).astype(img.dtype)


def _label(img: np.ndarray, text: str) -> np.ndarray:
    try:
        from PIL import Image, ImageDraw

        im = Image.fromarray(img)
        draw = ImageDraw.Draw(im)
        draw.rectangle([0, 0, 8 * len(text) + 6, 14], fill=(0, 0, 0))
        draw.text((3, 1), text, fill=(255, 255, 255))
        return np.asarray(im)
    except Exception:
        return img


@torch.no_grad()
def save_snapshot(
    out_dir: str,
    step: int,
    gt: torch.Tensor,
    render: torch.Tensor,
    depth: torch.Tensor,
    K: torch.Tensor,
    err_bands: torch.Tensor,
    err_residual: torch.Tensor,
    band_energy: torch.Tensor,
    residual_energy: float,
    disp_range: Tuple[float, float],
    downscale: int = 2,
) -> None:
    """Write rgb / depth / normals / per-band error images for one view.

    gt, render: [H, W, 3] in [0, 1]; depth: [H, W]; K: [3, 3];
    err_bands: [L, 1, 3, H, W]; err_residual: [1, 3, H, W].
    disp_range: fixed (lo, hi) inverse-depth range for this view.
    """
    os.makedirs(out_dir, exist_ok=True)
    prefix = os.path.join(out_dir, f"step{step:05d}")

    rgb = torch.cat([gt, render], dim=1).clamp(0, 1).cpu().numpy()
    imageio.imwrite(
        f"{prefix}_rgb.png", _downscale((rgb * 255).astype(np.uint8), downscale)
    )

    d = depth.float()
    disp = torch.where(d > 0, 1.0 / d.clamp_min(1e-8), torch.zeros_like(d))
    lo, hi = disp_range
    disp_n = ((disp - lo) / max(hi - lo, 1e-8)).cpu().numpy()
    imageio.imwrite(
        f"{prefix}_depth.png", _downscale(_colormap(disp_n, "turbo"), downscale)
    )
    np.save(
        f"{prefix}_depth.npy", _downscale(d.cpu().numpy(), downscale).astype(np.float16)
    )

    n = normals_from_depth(d, K.float())
    n_img = ((n * 0.5 + 0.5) * (d > 0)[..., None]).cpu().numpy()
    imageio.imwrite(
        f"{prefix}_normals.png", _downscale((n_img * 255).astype(np.uint8), downscale)
    )

    # Per-band |error| / natural energy on a fixed [0, 2] scale; residual last.
    tiles = []
    L = err_bands.shape[0]
    for l in range(L):
        m = (err_bands[l, 0].abs().mean(dim=0) / band_energy[l]).cpu().numpy()
        tile = _downscale(_colormap(m / 2.0, "magma"), downscale)
        tiles.append(_label(tile, f"band {l}"))
    m = (err_residual[0].abs().mean(dim=0) / max(residual_energy, 1e-8)).cpu().numpy()
    tiles.append(_label(_downscale(_colormap(m / 2.0, "magma"), downscale), "residual"))
    cols = (len(tiles) + 1) // 2
    while len(tiles) < 2 * cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.concatenate(
        [np.concatenate(tiles[r * cols : (r + 1) * cols], axis=1) for r in range(2)],
        axis=0,
    )
    imageio.imwrite(f"{prefix}_banderr.png", grid)


def disparity_range(depth: torch.Tensor) -> Tuple[float, float]:
    """2nd-98th percentile of inverse depth over valid pixels (for a fixed colour scale)."""
    d = depth.float().flatten()
    d = d[d > 0]
    if d.numel() == 0:
        return (0.0, 1.0)
    disp = 1.0 / d
    if disp.numel() > 1_000_000:
        disp = disp[torch.randperm(disp.numel(), device=disp.device)[:1_000_000]]
    lo, hi = torch.quantile(
        disp, torch.tensor([0.02, 0.98], device=disp.device)
    ).tolist()
    return (lo, hi if hi > lo else lo + 1e-6)


# --------------------------------------------------------------------------------------
# Flicker
# --------------------------------------------------------------------------------------


class FlickerMeter:
    """Mean |f(t+1) - 2 f(t) + f(t-1)| over a smooth camera path, per band and for RGB.

    Smooth camera motion contributes little to the second temporal difference, while
    popping and shimmer show up strongly. Feed frames in path order with add().
    """

    def __init__(self, l_max: int):
        self.l_max = l_max
        self.prev: List[Tuple[torch.Tensor, torch.Tensor]] = []  # (rgb, bands+res)
        self.sums: Optional[torch.Tensor] = None  # [L + 2]: bands, residual, rgb
        self.n = 0

    @torch.no_grad()
    def add(self, frame: torch.Tensor) -> None:
        """frame: [H, W, 3] in [0, 1]."""
        x = frame.permute(2, 0, 1)[None].float()
        bands, res = build_pyramid_fullres(x, self.l_max)
        stack = torch.cat([bands, res[None]], dim=0)  # [L+1, 1, 3, H, W]
        self.prev.append((x, stack))
        if len(self.prev) > 3:
            self.prev.pop(0)
        if len(self.prev) == 3:
            (x0, s0), (x1, s1), (x2, s2) = self.prev
            band_d = (s2 - 2 * s1 + s0).abs().mean(dim=(1, 2, 3, 4))
            rgb_d = (x2 - 2 * x1 + x0).abs().mean()[None]
            v = torch.cat([band_d, rgb_d])
            self.sums = v if self.sums is None else self.sums + v
            self.n += 1

    def result(self) -> Dict[str, float]:
        if self.n == 0:
            return {}
        v = (self.sums / self.n).tolist()
        out = {f"flicker_band_{l}": v[l] for l in range(self.l_max + 1)}
        out["flicker_residual"] = v[self.l_max + 1]
        out["flicker_rgb"] = v[self.l_max + 2]
        return out


# --------------------------------------------------------------------------------------
# Densification instrumentation
# --------------------------------------------------------------------------------------

TRACK_KEYS = ("birth_step", "birth_band", "birth_kind", "birth_pos")
KIND_INIT, KIND_CLONE, KIND_SPLIT = 0, 1, 2


class DensifyRecorder:
    """Collects densification events and per-cohort / per-band accounting.

    Cohort = birth_step // cohort_size. Band = finest open band at birth (-1 for the
    initial point cloud and for runs without the band loss).
    """

    def __init__(self, cohort_size: int = 1000):
        self.cohort_size = cohort_size
        self.born = defaultdict(lambda: defaultdict(int))  # group -> key -> count
        self.pruned_opacity = defaultdict(lambda: defaultdict(int))
        self.pruned_big = defaultdict(lambda: defaultdict(int))
        self.split_away = defaultdict(
            lambda: defaultdict(int)
        )  # replaced by 2 children
        self._events: Dict[str, float] = {}

    # --- events for TensorBoard (popped by the trainer after each step) ---
    def add_event(self, key: str, value: float) -> None:
        self._events[key] = float(value)

    def pop_events(self) -> Dict[str, float]:
        ev, self._events = self._events, {}
        return ev

    # --- accounting ---
    def _count(self, table, birth_step: torch.Tensor, birth_band: torch.Tensor) -> None:
        if birth_step.numel() == 0:
            return
        cohorts = (birth_step.long() // self.cohort_size).cpu()
        for c, k in zip(*torch.unique(cohorts, return_counts=True)):
            table["cohort"][int(c)] += int(k)
        for b, k in zip(*torch.unique(birth_band.long().cpu(), return_counts=True)):
            table["band"][int(b)] += int(k)

    def record_born(self, birth_step, birth_band) -> None:
        self._count(self.born, birth_step, birth_band)

    def record_split(self, birth_step, birth_band) -> None:
        self._count(self.split_away, birth_step, birth_band)

    def record_pruned(self, birth_step, birth_band, too_big: bool) -> None:
        self._count(
            self.pruned_big if too_big else self.pruned_opacity, birth_step, birth_band
        )

    @torch.no_grad()
    def alive_table(
        self, state: Dict[str, Any], means: torch.Tensor, scene_scale: float
    ) -> Dict[str, Dict[int, Dict[str, float]]]:
        """Per cohort and per band: born, pruned, alive, alive fraction, median drift."""
        drift = (means.detach() - state["birth_pos"]).norm(dim=-1) / scene_scale
        groups = {
            "cohort": state["birth_step"].long() // self.cohort_size,
            "band": state["birth_band"].long(),
        }
        out: Dict[str, Dict[int, Dict[str, float]]] = {}
        for g, keys in groups.items():
            out[g] = {}
            all_keys = set(self.born[g].keys()) | set(torch.unique(keys).tolist())
            for k in sorted(all_keys):
                mask = keys == k
                alive = int(mask.sum().item())
                born = self.born[g].get(k, 0)
                split = self.split_away[g].get(k, 0)
                out[g][k] = {
                    "born": born,
                    "split_away": split,
                    "pruned_opacity": self.pruned_opacity[g].get(k, 0),
                    "pruned_big": self.pruned_big[g].get(k, 0),
                    "alive": alive,
                    "alive_frac": alive / born if born > 0 else float("nan"),
                    # fraction not pruned (split parents excluded: they live on as children)
                    "survival_frac": alive / (born - split)
                    if born - split > 0
                    else float("nan"),
                    "drift_median": drift[mask].median().item()
                    if alive > 0
                    else float("nan"),
                }
        return out

    def scalars(self, table) -> Dict[str, float]:
        s = {}
        for k, row in table["cohort"].items():
            s[f"cohort/alive_frac_{k}"] = row["alive_frac"]
            s[f"cohort/survival_frac_{k}"] = row["survival_frac"]
            s[f"cohort/drift_median_{k}"] = row["drift_median"]
        for k, row in table["band"].items():
            s[f"birth_band/alive_frac_{k}"] = row["alive_frac"]
            s[f"birth_band/survival_frac_{k}"] = row["survival_frac"]
            s[f"birth_band/drift_median_{k}"] = row["drift_median"]
            s[f"birth_band/alive_{k}"] = row["alive"]
        return s

    def to_json(self, table, path: str) -> None:
        with open(path, "w") as f:
            json.dump({"cohort_size": self.cohort_size, **table}, f, indent=2)


@dataclass
class InstrumentedDefaultStrategy(DefaultStrategy):
    """gsplat DefaultStrategy plus densification stats and per-Gaussian birth tracking.

    Densification behaviour is unchanged. Tracking tensors live in the strategy
    `state` dict, which gsplat's duplicate/split/remove ops carry along with the
    Gaussians. After a grow step with n_dupli clones and n_split splits, the last
    n_dupli + 2 * n_split rows are new: clones first, then split children.

    Runtime attributes (not dataclass fields): `recorder` and `current_band`, set by
    the trainer.
    """

    track: bool = True
    # gsplat 1.5.3 checks `step % self.reset_every == 0 & step > 0`, which is always
    # False (`&` binds tighter than the comparisons), so opacity is never reset.
    # With this flag, reset at every multiple of reset_every before refine_stop_iter,
    # as original 3DGS and newer gsplat do. reset_opa clamps opacity to a ceiling, so
    # running it twice (e.g. on a gsplat version without the bug) is harmless.
    fix_opacity_reset: bool = False

    @classmethod
    def from_strategy(
        cls, s: DefaultStrategy, cohort_size: int = 1000, **kwargs
    ) -> "InstrumentedDefaultStrategy":
        vals = {f.name: getattr(s, f.name) for f in fields(DefaultStrategy)}
        obj = cls(**vals, **kwargs)
        obj.recorder = DensifyRecorder(cohort_size)
        obj.current_band = -1
        obj._step = 0
        return obj

    # --- tracking ---
    @torch.no_grad()
    def initialize_tracking(self, state: Dict[str, Any], params) -> None:
        if not self.track:
            return
        means = params["means"]
        n, dev = len(means), means.device
        state["birth_step"] = torch.zeros(n, dtype=torch.int32, device=dev)
        state["birth_band"] = torch.full((n,), -1, dtype=torch.int8, device=dev)
        state["birth_kind"] = torch.full((n,), KIND_INIT, dtype=torch.int8, device=dev)
        state["birth_pos"] = means.detach().clone().float()
        self.recorder.record_born(state["birth_step"], state["birth_band"])

    @staticmethod
    def tracking_state(state: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        return {k: state[k].detach().cpu() for k in TRACK_KEYS if k in state}

    # --- overrides ---
    # Extra keyword arguments (e.g. `scene` in newer gsplat) are passed through, so
    # these overrides work with both the gsplat 1.5.3 release and the pinned commit.
    def step_post_backward(
        self, params, optimizers, state, step, info, packed=False, **kwargs
    ):
        self._step = step
        super().step_post_backward(
            params, optimizers, state, step, info, packed=packed, **kwargs
        )
        if (
            self.fix_opacity_reset
            and step > 0
            and step % self.reset_every == 0
            and step < self.refine_stop_iter
        ):
            reset_opa(
                params=params,
                optimizers=optimizers,
                state=state,
                value=self.prune_opa * 2.0,
            )
            self.recorder.add_event("densify/opacity_reset", 1)

    @torch.no_grad()
    def _grow_gs(self, params, optimizers, state, step, **kwargs) -> Tuple[int, int]:
        # Densification statistic vs. threshold, before growing.
        count = state["count"]
        seen = count > 0
        stat = (state["grad2d"][seen] / count[seen]) / self.grow_grad2d
        rec = self.recorder
        if stat.numel() > 0:
            sample = stat
            if sample.numel() > 1_000_000:
                idx = torch.randperm(sample.numel(), device=sample.device)[:1_000_000]
                sample = sample[idx]
            q = torch.quantile(
                sample.float(), torch.tensor([0.5, 0.9, 0.99], device=sample.device)
            ).tolist()
            rec.add_event("densify/frac_over_tau", (stat > 1.0).float().mean().item())
            rec.add_event("densify/stat_median", q[0])
            rec.add_event("densify/stat_p90", q[1])
            rec.add_event("densify/stat_p99", q[2])
        rec.add_event("densify/frac_seen", seen.float().mean().item())

        # Which Gaussians will be split (same rule as DefaultStrategy._grow_gs): they
        # are removed and replaced by two children, so account for them separately.
        if self.track:
            grads = state["grad2d"] / count.clamp_min(1)
            is_large = (
                torch.exp(params["scales"]).max(dim=-1).values
                > self.grow_scale3d * state["scene_scale"]
            )
            will_split = (grads > self.grow_grad2d) & is_large
            if step < self.refine_scale2d_stop_iter:
                will_split |= state["radii"] > self.grow_scale2d
            self.recorder.record_split(
                state["birth_step"][will_split], state["birth_band"][will_split]
            )

        n_before = len(params["means"])
        n_dupli, n_split = super()._grow_gs(params, optimizers, state, step, **kwargs)
        if self.track:
            assert n_split == int(will_split.sum().item()), "split mask mismatch"
        n_after = len(params["means"])
        assert n_after == n_before + n_dupli + n_split, "unexpected grow layout"
        rec.add_event("densify/n_clone", n_dupli)
        rec.add_event("densify/n_split", n_split)

        n_new = n_dupli + 2 * n_split
        if self.track and n_new > 0:
            new = slice(n_after - n_new, n_after)
            state["birth_step"][new] = step
            state["birth_band"][new] = int(self.current_band)
            state["birth_kind"][n_after - n_new : n_after - 2 * n_split] = KIND_CLONE
            state["birth_kind"][n_after - 2 * n_split : n_after] = KIND_SPLIT
            state["birth_pos"][new] = params["means"][new].detach().float()
            rec.record_born(state["birth_step"][new], state["birth_band"][new])
        return n_dupli, n_split

    @torch.no_grad()
    def _prune_gs(self, params, optimizers, state, step, **kwargs) -> int:
        # Same masks as DefaultStrategy._prune_gs, split by reason.
        is_low_opa = torch.sigmoid(params["opacities"].flatten()) < self.prune_opa
        is_too_big = torch.zeros_like(is_low_opa)
        if step > self.reset_every:
            is_too_big = (
                torch.exp(params["scales"]).max(dim=-1).values
                > self.prune_scale3d * state["scene_scale"]
            )
            if step < self.refine_scale2d_stop_iter:
                is_too_big |= state["radii"] > self.prune_scale2d
        big_only = is_too_big & ~is_low_opa
        if self.track:
            self.recorder.record_pruned(
                state["birth_step"][is_low_opa], state["birth_band"][is_low_opa], False
            )
            self.recorder.record_pruned(
                state["birth_step"][big_only], state["birth_band"][big_only], True
            )
        n_prune = super()._prune_gs(params, optimizers, state, step, **kwargs)
        expected = int((is_low_opa | is_too_big).sum().item())
        assert n_prune == expected, f"prune mask mismatch: {n_prune} vs {expected}"
        self.recorder.add_event("densify/n_prune_opacity", int(is_low_opa.sum().item()))
        self.recorder.add_event("densify/n_prune_big", int(big_only.sum().item()))
        self.recorder.add_event("densify/n_total", len(params["means"]))
        return n_prune
