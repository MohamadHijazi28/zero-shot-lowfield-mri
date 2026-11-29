"""Texture injection: restore the fine detail that DiffDeuR smooths away.

The spectral analysis (analyze_spectrum.py) shows that above ~0.2 cycles/pixel the LF image carries no information,
and that DiffDeuR keeps only 25-40% of the HF energy there. These functions add that missing detail back from the
diffusion prior, without touching the lower frequencies that DiffDeuR reconstructs faithfully:
  1. texture_sample: noise the reconstruction to a small sigma and run the stochastic reverse diffusion to 0
     (SDEdit), so the prior draws realistic fine texture on top of the reconstructed structure.
  2. frequency_blend: keep the reconstruction and add only the high-frequency part of (sample - reconstruction),
     scaled by alpha (0 = unchanged, 1 = the full sampled texture).
"""
import math
import torch


@torch.no_grad()
def texture_sample(x_hat, score_model, sigmas, sigma_tex):
    """Ancestral VE sampling (same step as run_dps) from x_hat + sigma_tex * noise down to sigma = 0."""
    s = sigmas[sigmas <= sigma_tex]
    x = x_hat + torch.randn_like(x_hat) * s[-1]
    for i in reversed(range(len(s))):
        sigma = s[i]
        x0 = score_model.denoise(x, sigma.reshape(1))
        if i == 0:
            return x0.clamp(0, 1)
        d = sigma ** 2 - s[i - 1] ** 2
        x = x + d * (x0 - x) / sigma ** 2 + torch.sqrt(d) * torch.randn_like(x)


def highpass_mask(H, W, f_c=0.2, width=0.05, device="cpu"):
    """Radial mask: 0 below f_c - width/2, 1 above f_c + width/2 (cycles/pixel), raised-cosine in between
    (a hard cut would ring)."""
    fy = torch.fft.fftfreq(H, device=device)[:, None]
    fx = torch.fft.fftfreq(W, device=device)[None, :]
    t = ((torch.sqrt(fx ** 2 + fy ** 2) - (f_c - width / 2)) / width).clamp(0, 1)
    return 0.5 - 0.5 * torch.cos(math.pi * t)


def frequency_blend(x_hat, sample, alpha, mask=None):
    """x_hat + alpha * (sample - x_hat), restricted to the frequencies in mask (None = all frequencies)."""
    diff = sample - x_hat
    if mask is not None:
        diff = torch.fft.ifft2(torch.fft.fft2(diff) * mask).real
    return (x_hat + alpha * diff).clamp(0, 1)
