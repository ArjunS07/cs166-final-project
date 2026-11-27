import math
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

# burt and adelso
kernel_dim = 5
h1d = torch.tensor([1, 4, 6, 4, 1]) / 16
assert len(h1d) == kernel_dim
h2d = torch.outer(h1d, h1d)  # 5 x 5


def calc_l_max(img=None, H=None, W=None):
    if img is not None:
        H, W = img.shape[-3:-1]
        print(f"{img.shape=} {H=} {W=}")
    else:
        assert H is not None and W is not None
    return int(np.floor(np.log2(min(H, W) - 1)) - 2)


def build_pyramid_fullres(
    img: torch.Tensor, l_max: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Full-res Laplacian pyramid through dilated Gaussian convolution (does not subsample)
    Inputs:
        img: (N, C, H, W)
    Outputs:
        bands: (L, N, C, H, W)
        residual: (N, C, H, W)
    where L = l_max + 1
    """
    N, C, H, W = img.shape
    kernel = h2d.to(dtype=img.dtype, device=img.device).expand(
        C, 1, kernel_dim, kernel_dim
    )
    G_pyramid = [img]
    x = img
    for level in range(l_max + 1):
        dilation = 2**level
        pad = 2 * dilation
        x = F.pad(x, (pad, pad, pad, pad), mode="reflect")  # previous level, not img
        x = F.conv2d(x, kernel, dilation=dilation, groups=C, padding=0)
        G_pyramid.append(x)

    bands = torch.stack(
        [G_pyramid[l] - G_pyramid[l + 1] for l in range(l_max + 1)], dim=0
    )
    residual = G_pyramid[-1]
    return bands, residual


def smoothstep(x):
    # https://en.wikipedia.org/wiki/Smoothstep
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    return 3 * (x * x) - 2 * (x * x * x)


def band_activity_coefficient(
    t, L, delta_t=100, k=None, start_activating=500, finish_activating=8_000
):
    def t_l_gp(
        L,
        start_activating=start_activating,
        finish_activating=finish_activating,
        r=1.25,
    ):
        weights = [r**i for i in range(L)]  # 0, 2, 4, ...
        s = sum(weights)
        strides = [
            finish_activating * w / s for w in weights
        ]  # divide interval into gp-spaced
        asc = [start_activating + sum(strides[:i]) for i in range(L)]
        return asc[::-1]  # reversed

    t_unlock = t_l_gp(L)
    beta_bands = torch.tensor(
        [smoothstep((t - t_unlock[l]) / delta_t) for l in range(L)],
        dtype=torch.float32,
    )
    beta_residual = 1
    return beta_bands, beta_residual


class AdaptiveBandScheduler:
    """Unlocks pyramid bands coarsest-to-finest based on per-band loss plateau detection.

    Band index convention matches build_pyramid_fullres: 0 = finest, L-1 = coarsest.
    Training starts with only bands[L-1] active and sequentially unlocks toward
    bands[0] as each frontier band's EMA loss plateaus (relative improvement < threshold).

    The residual is always active (coefficient = 1.0).
    """

    def __init__(
        self,
        L: int,
        ema_halflife: int = 200,
        plateau_threshold: float = 0.01,
        min_band_iters: int = 500,
        max_band_iters: int = 2000,
        final_deadline: int = 10_000,
        delta_t: int = 100,
    ):
        self.L = L
        self.alpha = 2.0 / (ema_halflife + 1)
        self.ema_halflife = ema_halflife
        self.plateau_threshold = plateau_threshold
        self.min_band_iters = min_band_iters
        self.max_band_iters = max_band_iters
        self.final_deadline = final_deadline
        self.delta_t = delta_t

        # Start with only the coarsest band (index L-1) active
        self.unlocked: list[bool] = [False] * L
        self.unlocked[L - 1] = True
        self.unlock_step: list[int | None] = [None] * L
        self.unlock_step[L - 1] = 0

        # Per-band EMA state (None until band is first observed)
        self.ema: list[float | None] = [None] * L
        self.ema_snapshot: list[float | None] = [None] * L
        self.snapshot_step: list[int] = [0] * L

    def _frontier(self) -> int | None:
        """Index of the finest (lowest-index) currently active band."""
        for l in range(self.L):
            if self.unlocked[l]:
                return l
        return None

    def _rho(self, l: int) -> float:
        """Relative change in EMA over the last snapshot window. NaN if not enough data."""
        if self.ema[l] is None or self.ema_snapshot[l] is None:
            return float("nan")
        return (self.ema[l] - self.ema_snapshot[l]) / (self.ema_snapshot[l] + 1e-8)

    def _should_unlock(self, l: int, t: int) -> bool:
        if not self.unlocked[l] or self.unlock_step[l] is None:
            return False
        steps_active = t - self.unlock_step[l]
        if steps_active < self.min_band_iters:
            return False
        if steps_active >= self.max_band_iters:
            return True  # hard timeout
        rho = self._rho(l)
        return (rho == rho) and abs(
            rho
        ) < self.plateau_threshold  # rho==rho is nan-safe

    def step(
        self, t: int, band_losses_raw: list[float]
    ) -> tuple[torch.Tensor, float, dict]:
        """Update EMA state, check plateau, and possibly unlock the next finer band.

        Args:
            t: current training step
            band_losses_raw: list of L floats — mean absolute error per band (unweighted)

        Returns:
            activity_coeffs: Tensor[L] in [0, 1] with smoothstep transition after unlock
            residual_coeff: float (always 1.0)
            diagnostics: dict of scalar floats keyed for TensorBoard logging
        """
        # Step 1: Update EMA for all currently unlocked bands
        for l in range(self.L):
            if not self.unlocked[l]:
                continue
            val = band_losses_raw[l]
            if self.ema[l] is None:
                # Initialize EMA and snapshot on first observation
                self.ema[l] = val
                self.ema_snapshot[l] = val
                self.snapshot_step[l] = t
            else:
                self.ema[l] = (1.0 - self.alpha) * self.ema[l] + self.alpha * val

        # Step 2: Check plateau and unlock (uses snapshot BEFORE it is updated below)
        if t >= self.final_deadline:
            for l in range(self.L):
                if not self.unlocked[l]:
                    self.unlocked[l] = True
                    self.unlock_step[l] = t
        else:
            frontier = self._frontier()
            if frontier is not None and frontier > 0:
                if self._should_unlock(frontier, t):
                    next_l = frontier - 1
                    self.unlocked[next_l] = True
                    self.unlock_step[next_l] = t

        # Step 3: Update snapshots after plateau check (ensures ρ reflects last W steps)
        for l in range(self.L):
            if (
                self.unlocked[l]
                and self.ema[l] is not None
                and t - self.snapshot_step[l] >= self.ema_halflife
            ):
                self.ema_snapshot[l] = self.ema[l]
                self.snapshot_step[l] = t

        # Compute activity coefficients with smoothstep transition after unlock
        activity_coeffs = []
        for l in range(self.L):
            if not self.unlocked[l] or self.unlock_step[l] is None:
                activity_coeffs.append(0.0)
            else:
                steps_since = t - self.unlock_step[l]
                activity_coeffs.append(smoothstep(steps_since / self.delta_t))

        # Build diagnostics dict
        diag: dict[str, float] = {}
        for l in range(self.L):
            diag[f"unlocked_{l}"] = float(self.unlocked[l])
            diag[f"ema_{l}"] = self.ema[l] if self.ema[l] is not None else float("nan")
            diag[f"rho_{l}"] = self._rho(l)
            diag[f"steps_active_{l}"] = float(
                (t - self.unlock_step[l])
                if self.unlocked[l] and self.unlock_step[l] is not None
                else 0
            )
        frontier = self._frontier()
        diag["frontier"] = (
            float(frontier) if frontier is not None else float(self.L - 1)
        )
        diag["num_unlocked"] = float(sum(self.unlocked))

        return torch.tensor(activity_coeffs, dtype=torch.float32), 1.0, diag


class GradientBandScheduler:
    """Unlocks pyramid bands coarsest-to-finest based on screen-space gradient plateau detection.

    Band index convention: 0 = finest, L-1 = coarsest.  Starts with only band L-1 active.
    The EMA and circular buffer are updated only at sample steps (every M training steps) and
    the window is expressed in sample steps, so the scheduler is insensitive to M as long as
    it divides the training loop uniformly.
    """

    def __init__(
        self,
        L: int,
        ema_window: int = 6,
        plateau_threshold: float = 0.02,
        min_band_iters: int = 500,
        max_band_iters: int = 2500,
        final_deadline: int = 10_000,
        delta_t: int = 100,
    ):
        self.L = L
        self.alpha = 2.0 / (ema_window + 1)
        self.ema_window = ema_window
        self.plateau_threshold = plateau_threshold
        self.min_band_iters = min_band_iters
        self.max_band_iters = max_band_iters
        self.final_deadline = final_deadline
        self.delta_t = delta_t

        self.unlocked: list[bool] = [False] * L
        self.unlocked[L - 1] = True
        self.unlock_step: list[int | None] = [None] * L
        self.unlock_step[L - 1] = 0

        # Per-band EMA and circular buffer (in sample steps, not training steps)
        self.ema: list[float | None] = [None] * L
        self.buffer: list[deque] = [deque(maxlen=ema_window + 1) for _ in range(L)]
        self._last_grad_sample: float = float("nan")

    def _frontier(self) -> int | None:
        """Finest (lowest-index) currently active band."""
        for l in range(self.L):
            if self.unlocked[l]:
                return l
        return None

    def _rho(self, l: int) -> float:
        """Relative change between oldest and newest buffer entry. NaN if not full yet."""
        buf = self.buffer[l]
        if len(buf) < self.ema_window + 1:
            return float("nan")
        return (buf[-1] - buf[0]) / (abs(buf[0]) + 1e-8)

    def _should_unlock(self, l: int, t: int) -> bool:
        if not self.unlocked[l] or self.unlock_step[l] is None:
            return False
        steps_active = t - self.unlock_step[l]
        if steps_active < self.min_band_iters:
            return False
        if steps_active >= self.max_band_iters:
            return True
        rho = self._rho(l)
        return (rho == rho) and abs(rho) < self.plateau_threshold  # nan-safe

    def step(
        self, t: int, grad_sample: float | None
    ) -> tuple[torch.Tensor, float, dict]:
        """Update EMA/buffer at sample steps, check plateau, possibly unlock next finer band.

        Args:
            t: current training step
            grad_sample: mean screen-space gradient norm for the frontier band, or None

        Returns:
            activity_coeffs: Tensor[L] in [0, 1]
            residual_coeff: float (always 1.0)
            diagnostics: dict
        """
        if grad_sample is not None:
            self._last_grad_sample = grad_sample
            frontier = self._frontier()
            if frontier is not None:
                l = frontier
                if self.ema[l] is None:
                    self.ema[l] = grad_sample
                else:
                    self.ema[l] = (1.0 - self.alpha) * self.ema[
                        l
                    ] + self.alpha * grad_sample
                self.buffer[l].append(self.ema[l])

        if t >= self.final_deadline:
            for l in range(self.L):
                if not self.unlocked[l]:
                    self.unlocked[l] = True
                    self.unlock_step[l] = t
        else:
            frontier = self._frontier()
            if frontier is not None and frontier > 0:
                if self._should_unlock(frontier, t):
                    next_l = frontier - 1
                    self.unlocked[next_l] = True
                    self.unlock_step[next_l] = t

        activity_coeffs = []
        for l in range(self.L):
            if not self.unlocked[l] or self.unlock_step[l] is None:
                activity_coeffs.append(0.0)
            else:
                steps_since = t - self.unlock_step[l]
                activity_coeffs.append(smoothstep(steps_since / self.delta_t))

        diag: dict[str, float] = {}
        for l in range(self.L):
            diag[f"unlocked_{l}"] = float(self.unlocked[l])
            diag[f"grad_ema_{l}"] = (
                self.ema[l] if self.ema[l] is not None else float("nan")
            )
            diag[f"grad_rho_{l}"] = self._rho(l)
            diag[f"steps_active_{l}"] = float(
                (t - self.unlock_step[l])
                if self.unlocked[l] and self.unlock_step[l] is not None
                else 0
            )
        frontier = self._frontier()
        diag["frontier"] = (
            float(frontier) if frontier is not None else float(self.L - 1)
        )
        diag["num_unlocked"] = float(sum(self.unlocked))
        diag["last_grad_sample"] = self._last_grad_sample

        return torch.tensor(activity_coeffs, dtype=torch.float32), 1.0, diag


class ResolvedBandScheduler:
    """Opens pyramid bands coarsest-to-finest once the current finest band is resolved.

    Band index convention matches build_pyramid_fullres: 0 = finest, L-1 = coarsest.
    Band L-1 (and the residual) are open from step 0. The frontier is the finest open
    band. The next finer band opens when, after at least `min_band_iters` steps on the
    frontier, either

      * resolved: EMA(error in frontier band) / natural_energy[frontier] < rho, where
        natural_energy is the mean |band| of the (zero-mean) training images, i.e. the
        model has captured most of the content that band carries; or
      * ceiling: the frontier has been open for `max_band_iters` steps (some bands,
        typically the finest, never resolve).

    With L bands, every band is open by step (L - 1) * max_band_iters at the latest.
    Errors and natural_energy must be in the same units (pixels in [0, 1]).
    """

    def __init__(
        self,
        natural_energy: torch.Tensor,
        rho: float = 0.5,
        min_band_iters: int = 500,
        max_band_iters: int = 2000,
        ema_halflife: int = 100,
        ramp: int = 100,
    ):
        self.energy = [float(e) for e in natural_energy]
        self.L = len(self.energy)
        assert all(e > 0 for e in self.energy), "natural band energy must be positive"
        assert 0 < min_band_iters <= max_band_iters
        self.rho = rho
        self.min_band_iters = min_band_iters
        self.max_band_iters = max_band_iters
        # True half-life: the weight of an observation halves every `ema_halflife` steps.
        self.alpha = 1.0 - 0.5 ** (1.0 / ema_halflife)
        self.ramp = ramp

        self.frontier = self.L - 1
        self.open_step: list[int | None] = [None] * self.L
        self.open_step[self.L - 1] = 0
        self.open_reason: list[str | None] = [None] * self.L
        self.open_reason[self.L - 1] = "start"
        self.ema: list[float | None] = [None] * self.L

    @property
    def all_open(self) -> bool:
        return self.frontier == 0

    def ratio(self, l: int) -> float:
        """EMA error / natural energy for band l (NaN until observed)."""
        if self.ema[l] is None:
            return float("nan")
        return self.ema[l] / self.energy[l]

    def step(self, t: int, band_errors: list[float]) -> tuple[torch.Tensor, dict]:
        """Update with this step's mean |error| per band; maybe open the next band.

        Args:
            t: current training step
            band_errors: L floats, mean absolute error per band (unweighted, [0, 1] units)

        Returns:
            activity: Tensor[L] in [0, 1], smoothstep ramp after each band opens
            diag: scalars for logging
        """
        assert len(band_errors) == self.L
        # Track every band (open or not) so the logs show the full error spectrum.
        for l, e in enumerate(band_errors):
            if self.ema[l] is None:
                self.ema[l] = e
            else:
                self.ema[l] += self.alpha * (e - self.ema[l])

        if self.frontier > 0:
            steps_on = t - self.open_step[self.frontier]
            reason = None
            if steps_on >= self.max_band_iters:
                reason = "ceiling"
            elif (
                steps_on >= self.min_band_iters and self.ratio(self.frontier) < self.rho
            ):
                reason = "resolved"
            if reason is not None:
                self.frontier -= 1
                self.open_step[self.frontier] = t
                self.open_reason[self.frontier] = reason

        # The starting band is fully on from step 0; later bands ramp in.
        activity = torch.tensor(
            [
                0.0
                if s is None
                else 1.0
                if l == self.L - 1
                else smoothstep((t - s) / self.ramp)
                for l, s in enumerate(self.open_step)
            ],
            dtype=torch.float32,
        )

        diag: dict[str, float] = {"frontier": float(self.frontier)}
        for l in range(self.L):
            diag[f"ratio_{l}"] = self.ratio(l)
            diag[f"ema_err_{l}"] = self.ema[l]
            diag[f"open_{l}"] = float(self.open_step[l] is not None)
            diag[f"opened_by_ceiling_{l}"] = float(self.open_reason[l] == "ceiling")
        return activity, diag


class DensificationCalibrator:
    """Keeps the band loss's densification gradients at the base loss's scale.

    Densification fires when a Gaussian's accumulated screen-space gradient exceeds
    a fixed threshold tau. That threshold was tuned for the base (L1 + SSIM) loss.
    While only some bands are active, the band loss produces gradients of a
    different size, so tau would silently mean something else. Every few steps the
    trainer measures the mean visible-Gaussian gradient norm under both losses on
    the same render; this class tracks their ratio with an EMA in log space and
    returns the factor to multiply the band loss by.

    Scaling the loss (rather than tau) is fine here: Adam's updates are nearly
    invariant to the loss scale, so the factor mostly affects densification, which
    is the point. It also keeps the band and base losses comparable during the blend.
    """

    def __init__(
        self,
        ema_halflife: int = 100,
        min_scale: float = 1e-2,
        max_scale: float = 1e2,
    ):
        # ema_halflife is in training steps; it is converted per update using the
        # number of steps since the previous measurement.
        self.ema_halflife = ema_halflife
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.log_scale: float | None = None
        self.last_step: int | None = None
        self.last_ratio = float("nan")

    @property
    def scale(self) -> float:
        if self.log_scale is None:
            return 1.0
        return math.exp(self.log_scale)

    def update(self, t: int, grad_base: float, grad_band: float) -> float:
        """Record one measurement (mean visible gradient norms); return the new scale."""
        if not (grad_base > 0 and grad_band > 0):
            return self.scale  # nothing visible / degenerate: keep the previous scale
        ratio = grad_base / grad_band
        self.last_ratio = ratio
        log_target = math.log(min(max(ratio, self.min_scale), self.max_scale))
        if self.log_scale is None:
            self.log_scale = log_target
        else:
            dt = max(t - self.last_step, 1)
            alpha = 1.0 - 0.5 ** (dt / self.ema_halflife)
            self.log_scale += alpha * (log_target - self.log_scale)
        self.last_step = t
        return self.scale
