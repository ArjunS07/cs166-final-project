from dataclasses import dataclass
from typing import Any, Dict, Union

import torch
from gsplat.strategy import DefaultStrategy
from gsplat.strategy.ops import duplicate, split


@dataclass
class FreqAwareStrategy(DefaultStrategy):
    """
    When track_band_0=True, Gaussians are split/cloned if either:
    1. Default 3DGS rule, the aggregate view-space gradient exceeds grow_grad2d
    OR
    2. The band-0-specific gradient exceeds grow_grad2d_band_0.
    where band-0 is the largest -frequency Laplacian band.
    """

    grow_grad2d_band_0: float = 5e-5
    track_band_0: bool = False

    def initialize_state(self, scene_scale: float = 1.0) -> Dict[str, Any]:
        state = super().initialize_state(scene_scale=scene_scale)
        state["grad2d_band_0"] = None  # lazily initialized as tensor on first use
        return state

    def _update_state(
        self,
        params: Union[Dict[str, torch.nn.Parameter], torch.nn.ParameterDict],
        state: Dict[str, Any],
        info: Dict[str, Any],
        packed: bool = False,
    ) -> None:
        super()._update_state(params, state, info, packed=packed)

        if not self.track_band_0 or "grad2d_band_0" not in info:
            return

        n_gaussian = len(list(params.values())[0])
        device = state["grad2d"].device
        if state["grad2d_band_0"] is None:
            state["grad2d_band_0"] = torch.zeros(n_gaussian, device=device)

        grads_b0 = info["grad2d_band_0"].clone()
        grads_b0[..., 0] *= info["width"] / 2.0 * info["n_cameras"]
        grads_b0[..., 1] *= info["height"] / 2.0 * info["n_cameras"]

        if packed:
            gs_ids = info["gaussian_ids"]
        else:
            sel = (info["radii"] > 0.0).all(dim=-1)
            gs_ids = torch.where(sel)[1]
            grads_b0 = grads_b0[sel]

        state["grad2d_band_0"].index_add_(0, gs_ids, grads_b0.norm(dim=-1))

    @torch.no_grad()
    def _grow_gs(
        self,
        params: Union[Dict[str, torch.nn.Parameter], torch.nn.ParameterDict],
        optimizers: Dict[str, torch.optim.Optimizer],
        state: Dict[str, Any],
        step: int,
    ):
        if not (self.track_band_0 and state.get("grad2d_band_0") is not None):
            return super()._grow_gs(params, optimizers, state, step)

        count = state["count"]
        grads_agg = state["grad2d"] / count.clamp_min(1)
        grads_b0 = state["grad2d_band_0"] / count.clamp_min(1)
        is_grad_high = (grads_agg > self.grow_grad2d) | (
            grads_b0 > self.grow_grad2d_band_0
        )

        device = grads_agg.device
        is_small = (
            torch.exp(params["scales"]).max(dim=-1).values
            <= self.grow_scale3d * state["scene_scale"]
        )
        is_dupli = is_grad_high & is_small
        n_dupli = is_dupli.sum().item()

        is_large = ~is_small
        is_split = is_grad_high & is_large
        if step < self.refine_scale2d_stop_iter:
            is_split |= state["radii"] > self.grow_scale2d
        n_split = is_split.sum().item()

        if n_dupli > 0:
            duplicate(params=params, optimizers=optimizers, state=state, mask=is_dupli)

        is_split = torch.cat(
            [is_split, torch.zeros(n_dupli, dtype=torch.bool, device=device)]
        )

        if n_split > 0:
            split(
                params=params,
                optimizers=optimizers,
                state=state,
                mask=is_split,
                revised_opacity=self.revised_opacity,
            )

        return n_dupli, n_split

    def step_post_backward(
        self,
        params: Union[Dict[str, torch.nn.Parameter], torch.nn.ParameterDict],
        optimizers: Dict[str, torch.optim.Optimizer],
        state: Dict[str, Any],
        step: int,
        info: Dict[str, Any],
        packed: bool = False,
    ) -> None:
        super().step_post_backward(params, optimizers, state, step, info, packed=packed)

        if not self.track_band_0:
            return

        # Free the accumulator once densification stops — no longer needed
        if step >= self.refine_stop_iter:
            if isinstance(state.get("grad2d_band_0"), torch.Tensor):
                state["grad2d_band_0"] = None
            return

        # Zero on the same cadence as parent zeros grad2d/count
        if (
            state.get("grad2d_band_0") is not None
            and step > self.refine_start_iter
            and step % self.refine_every == 0
            and step % self.reset_every >= self.pause_refine_after_reset
        ):
            state["grad2d_band_0"].zero_()
