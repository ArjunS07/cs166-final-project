import torch
import torch.nn.functional as F

# burt and adelso
kernel_dim = 5
h1d = torch.tensor([1, 4, 6, 4, 1]) / 16
assert len(h1d) == kernel_dim
h2d = torch.outer(h1d, h1d)  # 5 x 5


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


K_HARDCODED_EXPERIMENT = [
    0,  # 0
    0,  # 1
    1,  # 2
    1,  # 3
    1,  # 4
    1,  # 5
    0,  # 6
    0,  # 7
    0,  # 8
]
K_HARDCODED_EXPERIMENT_RESIDUAL = 1


def beta(t, L, delta_t=100, k=None, dens_start=500, dens_end=14000):
    if k is None:
        k = 1.0

    def t_l_gp(L, dens_start=dens_start, total=12_000, r=1.25):
        weights = [r**i for i in range(L)]  # 0, 2, 4, ...
        s = sum(weights)
        strides = [total * w / s for w in weights]  # divide interval into gp-spaced
        asc = [dens_start + sum(strides[:i]) for i in range(L)]
        return asc[::-1]  # reversed

    # def t_l(level):
    # return dens_start + (L - 1 - level) * stride

    t_unlock = t_l_gp(L)
    print(f"{t_unlock=}")
    beta_bands = torch.tensor(
        [
            K_HARDCODED_EXPERIMENT[l] * smoothstep((t - t_unlock[l]) / delta_t)
            for l in range(L)
        ],
        dtype=torch.float32,
    )
    beta_residual = K_HARDCODED_EXPERIMENT_RESIDUAL
    return beta_bands, beta_residual
