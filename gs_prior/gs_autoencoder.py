"""GS autoencoder: a U-Net encoder maps an image to an anchored Gaussian map (B, 6, G, G); the decoder is the
fixed, parameter-free renderer (anchored_gs.AnchoredGS). Trained on HF images only (no LF, no pairs).

Why an encoder instead of fitting every image separately: per-image fits are non-identifiable (many Gaussian
arrangements render the same image), so neighbouring Gaussians get unrelated shapes and the maps look like
noise (gs_anchored: smoothness 0.9-1.07). An encoder is a smooth function of the image, so similar image content
gets similar parameters, and the maps become coherent enough for a diffusion prior. It is also ~1000x faster.

The encoder predicts a residual on top of the canonical start (AnchoredGS.init_params): the last layer starts at
zero, so training starts from the canonical map.
"""
import os
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from gs_prior.anchored_gs import AnchoredGS


class ResBlock(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.block = nn.Sequential(nn.GroupNorm(math.gcd(8, c_in), c_in), nn.SiLU(), nn.Conv2d(c_in, c_out, 3, padding=1),
                                   nn.GroupNorm(8, c_out), nn.SiLU(), nn.Conv2d(c_out, c_out, 3, padding=1))
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        return self.block(x) + self.skip(x)


class GSEncoder(nn.Module):
    """U-Net 256 -> 32 -> 128, then features resampled to G x G and a 1x1 head to the 6 raw channels."""

    def __init__(self, G=96, base=32, H=256):
        super().__init__()
        self.G = G
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 8
        self.inc = nn.Sequential(nn.Conv2d(1, c1, 3, padding=1), ResBlock(c1, c1))  # 256
        self.d1 = nn.Sequential(nn.Conv2d(c1, c2, 3, stride=2, padding=1), ResBlock(c2, c2))  # 128
        self.d2 = nn.Sequential(nn.Conv2d(c2, c3, 3, stride=2, padding=1), ResBlock(c3, c3))  # 64
        self.d3 = nn.Sequential(nn.Conv2d(c3, c4, 3, stride=2, padding=1), ResBlock(c4, c4), ResBlock(c4, c4))  # 32
        self.u2 = ResBlock(c4 + c3, c3)  # 64
        self.u1 = ResBlock(c3 + c2, c2)  # 128
        self.head = nn.Sequential(ResBlock(c2 + 1, c2), nn.GroupNorm(8, c2), nn.SiLU(), nn.Conv2d(c2, 6, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.d1(x1)
        x3 = self.d2(x2)
        x4 = self.d3(x3)
        y = self.u2(torch.cat([F.interpolate(x4, scale_factor=2, mode="nearest"), x3], 1))
        y = self.u1(torch.cat([F.interpolate(y, scale_factor=2, mode="nearest"), x2], 1))  # 128 x 128
        # Resample to the lattice; the image (area-averaged to G) is given to the head as well
        y = F.interpolate(y, size=(self.G, self.G), mode="bilinear", align_corners=False, antialias=True)
        img_g = F.adaptive_avg_pool2d(x, self.G)
        return self.head(torch.cat([y, img_g], 1))


class GSAutoencoder(nn.Module):
    def __init__(self, G=96, base=32, device="cpu"):
        super().__init__()
        self.G = G
        self.encoder = GSEncoder(G, base)
        self.renderer = AnchoredGS(G, device=device)

    def encode(self, x):
        return self.renderer.init_params(x) + self.encoder(x)

    def forward(self, x):
        p = self.encode(x)
        return self.renderer.render(p), p


class HFSlices(Dataset):
    """HF slices only (the training patients of the diffusion prior), resized to 256 like LocalZeroShotDataset."""

    def __init__(self, data_dir, files, flip=False):
        self.data_dir, self.files, self.flip = data_dir, files, flip

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        x = torch.from_numpy(np.load(os.path.join(self.data_dir, self.files[idx]))).float()[None, None]
        x = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)[0]
        if self.flip and torch.rand(()) < 0.5:
            x = x.flip(-1)  # left-right flip: the pelvis is roughly symmetric
        return x
