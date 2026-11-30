"""2D Gaussian-splatting image representation (GaussianImage-style, pure PyTorch).

The image is a sum of N anisotropic 2D Gaussians, each with a position, two scales, a rotation and a (signed)
intensity:   I(p) = sum_i w_i * exp(-0.5 * (p - mu_i)^T Sigma_i^-1 (p - mu_i)).
There is no depth ordering or alpha blending (accumulated summation, as in GaussianImage, Zhang et al. ECCV 2024).

Same interface as the INRs in diffdeur_inr.py: forward(coords) -> (1, H*W, 1) in the pixel order of
get_coordinate_grid, so it can be passed to run_diffdeur unchanged (coords only fixes the image size).

Rendering is local: each Gaussian is evaluated only on a (2R+1)^2 pixel window around its centre, with
R = ceil(3 * sigma_max), and scattered into the image with index_add. The scales are bounded by sigma_max, so
the truncation at 3 sigma is exact to <1%. The cost is N * (2R+1)^2, which stays ~6M evaluations for any N
because sigma_max shrinks with the spacing of the Gaussians.

All parameters are rescaled internally so that ONE learning rate (run_diffdeur uses a single Adam lr) gives a
sensible step for every parameter type: with lr = 1e-2 the centres move ~pos_step_px pixels per step, the
intensities ~0.01, the log-scales and the angle ~0.01-0.05.
"""
import math
import torch
import torch.nn as nn


class GaussianImage(nn.Module):
    def __init__(self, H=256, W=256, num_gaussians=4096, isotropic=False, init="grid", init_image=None,
                 sigma_max_factor=1.5, sigma_min=0.3, pos_step_px=10.0, angle_scale=5.0, seed=0,
                 learn_positions=True):
        """num_gaussians: N (rounded to a square lattice for init='grid').
        init: 'grid' (regular lattice) or 'random' (uniform positions).
        init_image: optional (H, W) or (1, 1, H, W) tensor; the intensities start so that the rendering
            approximates it (otherwise they start at 0 and the image is learned from scratch).
        sigma_max_factor: largest scale, as a multiple of the mean spacing between Gaussians.
        pos_step_px: position change (pixels) per unit of the raw parameter, i.e. per lr=1 Adam step.
        learn_positions: False keeps the centres fixed (only scale, angle and intensity are learned), which makes
            the image closer to a linear function of the parameters, like the grid features of MultiResGrid."""
        super().__init__()
        self.H, self.W, self.isotropic = H, W, isotropic
        g = torch.Generator().manual_seed(seed)
        side = max(1, round(math.sqrt(num_gaussians)))
        n = side * side if init == "grid" else num_gaussians
        self.num_gaussians = n
        spacing = math.sqrt(H * W / n)  # mean distance between neighbouring Gaussians (pixels)
        self.sigma_min, self.sigma_max = sigma_min, max(sigma_max_factor * spacing, sigma_min + 0.5)
        self.R = math.ceil(3 * self.sigma_max)
        self.pos_step, self.angle_scale = pos_step_px, angle_scale

        if init == "grid":
            ys = (torch.arange(side) + 0.5) * H / side - 0.5
            xs = (torch.arange(side) + 0.5) * W / side - 0.5
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            mu = torch.stack([xx.flatten(), yy.flatten()], dim=-1)
        elif init == "random":
            mu = torch.rand(n, 2, generator=g) * torch.tensor([W - 1.0, H - 1.0])
        else:
            raise ValueError(f"Unknown init '{init}'")

        # Initial scale: 0.6 x spacing, so neighbouring Gaussians overlap and the sum is smooth
        s0 = min(0.6 * spacing, self.sigma_max * 0.9)
        raw_s0 = math.log((s0 - sigma_min) / (self.sigma_max - s0))  # inverse of the sigmoid mapping below
        self.mu_raw = nn.Parameter(mu / self.pos_step, requires_grad=learn_positions)
        self.scale_raw = nn.Parameter(torch.full((n, 1 if isotropic else 2), raw_s0))
        self.theta_raw = nn.Parameter(torch.zeros(n), requires_grad=not isotropic)
        w0 = torch.zeros(n)
        if init_image is not None:
            img = init_image.detach().float().reshape(H, W).cpu()
            iy = mu[:, 1].round().long().clamp(0, H - 1)
            ix = mu[:, 0].round().long().clamp(0, W - 1)
            # A lattice of Gaussians of std s0 and spacing d sums to ~2 pi s0^2 / d^2 per unit intensity
            w0 = img[iy, ix] * spacing ** 2 / (2 * math.pi * s0 ** 2)
        self.w = nn.Parameter(w0)

        r = torch.arange(-self.R, self.R + 1, dtype=torch.float32)
        oy, ox = torch.meshgrid(r, r, indexing="ij")
        self.register_buffer("offsets", torch.stack([ox.flatten(), oy.flatten()], dim=-1))  # (K^2, 2) as (x, y)

    def means(self):
        return self.mu_raw * self.pos_step

    def scales(self):
        s = self.sigma_min + (self.sigma_max - self.sigma_min) * torch.sigmoid(self.scale_raw)
        return s.expand(-1, 2) if self.isotropic else s

    def render(self):
        mu = self.means()  # (N, 2) pixels, (x, y)
        s = self.scales()  # (N, 2)
        theta = self.theta_raw * self.angle_scale
        centre = mu.detach().round()
        p = centre[:, None, :] + self.offsets[None]  # (N, K^2, 2) integer pixel positions
        d = p - mu[:, None, :]  # differentiable w.r.t. mu
        c, sn = torch.cos(theta)[:, None], torch.sin(theta)[:, None]
        u = c * d[..., 0] + sn * d[..., 1]  # rotate into the Gaussian's frame
        v = -sn * d[..., 0] + c * d[..., 1]
        q = (u / s[:, None, 0]) ** 2 + (v / s[:, None, 1]) ** 2
        px, py = p[..., 0].long(), p[..., 1].long()
        inside = (px >= 0) & (px < self.W) & (py >= 0) & (py < self.H)
        val = self.w[:, None] * torch.exp(-0.5 * q) * inside
        idx = (py.clamp(0, self.H - 1) * self.W + px.clamp(0, self.W - 1)).flatten()
        img = torch.zeros(self.H * self.W, device=val.device, dtype=val.dtype).index_add(0, idx, val.flatten())
        return img.view(1, 1, self.H, self.W)

    def forward(self, coords):
        if coords.shape[-2] != self.H * self.W:
            raise ValueError(f"GaussianImage renders {self.H}x{self.W} pixels, got {coords.shape[-2]} coords")
        return self.render().view(1, -1, 1)


class MultiScaleGaussianImage(nn.Module):
    """Sum of several GaussianImage levels with increasing numbers of Gaussians (coarse -> fine), like the
    resolution levels of MultiResGrid: the few large Gaussians carry the global structure, the many small ones
    the detail. Each level has its own spacing and scale bound."""

    def __init__(self, levels=(256, 1024, 4096, 16384), H=256, W=256, init_image=None, **kwargs):
        super().__init__()
        # Only the coarsest level starts from init_image, so the sum starts close to it
        self.levels = nn.ModuleList([
            GaussianImage(H, W, num_gaussians=n, init_image=init_image if i == 0 else None, **kwargs)
            for i, n in enumerate(levels)
        ])

    def forward(self, coords):
        return sum(level(coords) for level in self.levels)


class GridPlusGaussians(nn.Module):
    """MultiResGrid (structure) + a GaussianImage residual (fine detail). The Gaussian intensities start at 0, so
    the model starts exactly as the grid and the Gaussians only add what the grid misses."""

    def __init__(self, num_gaussians=8192, grid_max_res=128, H=256, W=256, **kwargs):
        super().__init__()
        from diffdeur_inr import MultiResGrid
        self.grid = MultiResGrid(max_res=grid_max_res)
        self.gaussians = GaussianImage(H, W, num_gaussians=num_gaussians, **kwargs)

    def forward(self, coords):
        return self.grid(coords) + self.gaussians(coords)
