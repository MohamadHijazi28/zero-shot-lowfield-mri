"""Baselines from the paper's Table 1, adapted to this setup."""
import torch
import numpy as np
from tqdm import tqdm


def run_bm3d(y_lf, noise_std=0.02):
    """'Bicubic + BM3D' baseline. Here the LF image is already on the HF grid (the forward model
    down- and up-samples), so the bicubic step is a no-op and this is BM3D denoising of the LF image.
    Requires: pip install bm3d"""
    from bm3d import bm3d
    y = y_lf.detach().cpu().squeeze().numpy().astype(np.float64)
    out = bm3d(y, sigma_psd=noise_std)
    return torch.from_numpy(np.clip(out, 0, 1)).float().view_as(y_lf).to(y_lf.device)


def run_dps(y_lf, score_model, forward_model, sigmas, zeta=1.0):
    """Diffusion Posterior Sampling (Chung et al. 2022) for the VE-SDE, with the same score model.

    Each reverse step: an ancestral VE step with the score, then a gradient step on
    ||y - A(x0|t)|| w.r.t. x_t (back-propagated through the score network)."""
    x = torch.randn_like(y_lf) * sigmas[-1]
    x0 = x

    for i in tqdm(reversed(range(len(sigmas))), total=len(sigmas), desc="DPS"):
        sigma = sigmas[i]
        sigma_next = sigmas[i - 1] if i > 0 else torch.zeros_like(sigma)

        x = x.detach().requires_grad_(True)
        x0 = score_model.denoise(x, sigma.reshape(1))
        residual = torch.linalg.norm(y_lf - forward_model(x0, add_noise=False))
        grad = torch.autograd.grad(residual, x)[0]

        with torch.no_grad():
            score = (x0 - x) / sigma ** 2
            d = sigma ** 2 - sigma_next ** 2
            x = x + d * score
            if i > 0:
                x = x + torch.sqrt(d) * torch.randn_like(x)
            x = x - zeta * grad

    return x0.detach().clamp(0, 1)
