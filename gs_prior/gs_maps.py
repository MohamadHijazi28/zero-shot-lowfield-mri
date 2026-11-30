"""Shared helpers for the GS-space prior (Way 1, steps 2-3): the encoded map dataset, per-channel normalisation,
left-right flips in map space, batched rendering, the EDM sampler and loading a trained prior.

Flip in map space: the lattice anchors are symmetric, so flipping a raw map left-right and negating the raw
offset_x and correlation channels renders exactly the flipped image (render(flip_maps(p)) == render(p).flip(-1)).
The prior is therefore trained with flips without storing flipped maps, and the normalisation of those two
channels uses mean 0 (their distribution under flips is symmetric).
"""
import os
import json
import numpy as np
import torch

from gs_prior.anchored_gs import AnchoredGS

FLIP_SIGN = (-1.0, 1.0, 1.0, 1.0, -1.0, 1.0)  # offset_x and correlation change sign under a left-right flip
SYMMETRIC_CHANNELS = (0, 4)


def flip_maps(p):
    """Left-right flip of raw (or normalised, the means of the flipped channels are 0) maps (B, 6, G, G)."""
    return p.flip(-1) * p.new_tensor(FLIP_SIGN).view(1, 6, 1, 1)


class MapNormalizer:
    """z = (raw - mean_c) / std_c per channel, so every channel of the prior's input has unit scale."""

    def __init__(self, mean, std):
        self.mean = torch.as_tensor(mean, dtype=torch.float32).view(1, -1, 1, 1)
        self.std = torch.as_tensor(std, dtype=torch.float32).view(1, -1, 1, 1)

    def normalize(self, p):
        return (p.float() - self.mean.to(p.device)) / self.std.to(p.device)

    def denormalize(self, z):
        return z * self.std.to(z.device) + self.mean.to(z.device)


def load_maps(maps_dir, split):
    """Returns (raw maps as a float16 tensor (N, 6, G, G), stats dict, file names)."""
    maps = torch.from_numpy(np.load(os.path.join(maps_dir, f"maps_{split}.npy")))
    with open(os.path.join(maps_dir, "stats.json")) as f:
        stats = json.load(f)
    with open(os.path.join(maps_dir, f"maps_{split}_files.txt")) as f:
        files = f.read().split("\n")
    return maps, stats, files


@torch.no_grad()
def render_batched(renderer, p, chunk=16):
    """Renders many raw maps in chunks (the windowed renderer needs ~100 MB per image)."""
    return torch.cat([renderer.render(p[i:i + chunk].float()) for i in range(0, p.shape[0], chunk)])


def karras_sigmas(sigma_max, sigma_min=0.002, steps=40, rho=7.0, device="cpu"):
    """EDM time steps (Karras et al. 2022, Eq. 5), decreasing, with a final 0."""
    i = torch.arange(steps, device=device, dtype=torch.float64)
    s = (sigma_max ** (1 / rho) + i / (steps - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    return torch.cat([s, s.new_zeros(1)]).float()


@torch.no_grad()
def edm_sample(model, shape, sigma_max, steps=40, device="cpu", generator=None):
    """Unconditional samples with EDM's deterministic Heun sampler (2nd order), in normalised map space."""
    sigmas = karras_sigmas(sigma_max, steps=steps, device=device)
    x = torch.randn(shape, device=device, generator=generator) * sigmas[0]
    for i in range(steps):
        s, s_next = sigmas[i], sigmas[i + 1]
        d = (x - model.denoise(x, s.expand(shape[0]))) / s
        x_next = x + (s_next - s) * d
        if s_next > 0:  # Heun correction
            d2 = (x_next - model.denoise(x_next, s_next.expand(shape[0]))) / s_next
            x_next = x + (s_next - s) * 0.5 * (d + d2)
        x = x_next
    return x


def load_gs_prior(path, device, use_ema=True):
    """Loads a checkpoint written by train_gs_prior.py. Returns (score model, normalizer, renderer, config)."""
    from diffdeur_score_model import ScoreUNet
    ckpt = torch.load(path, map_location=device)
    config = ckpt["config"]
    model = ScoreUNet(**config["model"]).to(device)
    model.load_state_dict(ckpt["ema_state_dict" if use_ema else "model_state_dict"])
    model.eval()
    norm = MapNormalizer(config["stats"]["mean"], config["stats"]["std"])
    return model, norm, AnchoredGS(config["stats"]["G"], device=device), config


def max_pairwise_distance(z, num=512):
    """Largest L2 distance between (a subset of) normalised training maps: sigma_max of the VE-SDE
    (Song et al.: sigma_max ~ the largest distance, so pure noise at sigma_max covers the whole data set)."""
    idx = torch.linspace(0, z.shape[0] - 1, min(num, z.shape[0])).long()
    x = z[idx].flatten(1).float()
    x = torch.cat([x, flip_maps(z[idx].float()).flatten(1)])  # the prior also sees the flipped maps
    return torch.cdist(x, x).max().item()
