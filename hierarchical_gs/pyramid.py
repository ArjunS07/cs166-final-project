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
    for level in range(l_max + 1):
        dilation = 2**level
        pad = 2 * dilation
        # (k-1)*d/2 = 4d/2 = 2d
        x = F.pad(G_pyramid[-1], (pad, pad, pad, pad), mode="reflect")
        x = F.conv2d(img, kernel, dilation=dilation, groups=C, padding=0)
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
