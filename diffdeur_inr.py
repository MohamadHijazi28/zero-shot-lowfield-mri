import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class INR_MLP(nn.Module):
    def __init__(self, in_features=2, hidden_features=256, hidden_layers=4, out_features=1, num_freqs=6):
        super().__init__()
        self.num_freqs = num_freqs
        # כל קואורדינטה (x,y) מתרחבת באמצעות סינוס וקוסינוס
        encoded_features = in_features + (in_features * 2 * num_freqs)

        layers = [nn.Linear(encoded_features, hidden_features), nn.ReLU(inplace=True)]
        for _ in range(hidden_layers):
            layers.append(nn.Linear(hidden_features, hidden_features))
            layers.append(nn.ReLU(inplace=True))

        layers.append(nn.Linear(hidden_features, out_features))
        layers.append(nn.Sigmoid())

        self.network = nn.Sequential(*layers)

    def forward(self, coords):
        # יצירת הקידוד המרחבי לתדרים גבוהים
        encoded = [coords]
        for i in range(self.num_freqs):
            freq = (2 ** i) * math.pi
            encoded.append(torch.sin(coords * freq))
            encoded.append(torch.cos(coords * freq))

        encoded_coords = torch.cat(encoded, dim=-1)
        return self.network(encoded_coords)

class PixelGrid(nn.Module):
    """Diagnostic baseline: optimizes the pixels directly instead of an MLP (same interface as INR_MLP)."""

    def __init__(self, init_image):
        super().__init__()
        self.image = nn.Parameter(init_image.detach().clone().reshape(1, -1, 1))

    def forward(self, coords):
        return self.image


def _mlp(in_features, hidden_features, hidden_layers, out_features=1):
    layers = [nn.Linear(in_features, hidden_features), nn.ReLU(inplace=True)]
    for _ in range(hidden_layers):
        layers += [nn.Linear(hidden_features, hidden_features), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers, nn.Linear(hidden_features, out_features), nn.Sigmoid())


class GaussianFourierINR(nn.Module):
    """ReLU MLP on random Fourier features (Tancik et al. 2020). `scale` (std of the frequencies) sets the
    spectral bias continuously: low = smooth output, high = fine detail (and noise)."""

    def __init__(self, scale=6.0, num_features=256, hidden_features=256, hidden_layers=4, seed=0):
        super().__init__()
        # Fixed generator: the same frequencies for every slice and run
        B = torch.randn(2, num_features, generator=torch.Generator().manual_seed(seed)) * scale
        self.register_buffer("B", B)
        self.network = _mlp(2 * num_features, hidden_features, hidden_layers)

    def forward(self, coords):
        proj = 2 * math.pi * coords @ self.B
        return self.network(torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1))


class SineLayer(nn.Module):
    def __init__(self, in_features, out_features, omega_0, is_first):
        super().__init__()
        self.omega_0 = omega_0
        self.linear = nn.Linear(in_features, out_features)
        bound = 1 / in_features if is_first else math.sqrt(6 / in_features) / omega_0
        nn.init.uniform_(self.linear.weight, -bound, bound)

    def forward(self, x):
        return torch.sin(self.omega_0 * self.linear(x))


class SIREN(nn.Module):
    """Sinusoidal-activation MLP (Sitzmann et al. 2020) with the paper's initialisation.
    Linear output (not clamped), as in the paper; omega_0 sets the frequency content."""

    def __init__(self, hidden_features=256, hidden_layers=3, omega_0=30.0):
        super().__init__()
        layers = [SineLayer(2, hidden_features, omega_0, is_first=True)]
        layers += [SineLayer(hidden_features, hidden_features, omega_0, is_first=False) for _ in range(hidden_layers)]
        last = nn.Linear(hidden_features, 1)
        bound = math.sqrt(6 / hidden_features) / omega_0
        nn.init.uniform_(last.weight, -bound, bound)
        self.network = nn.Sequential(*layers, last)

    def forward(self, coords):
        return self.network(coords)


class MultiResGrid(nn.Module):
    """Dense multi-resolution feature grids + small MLP (Instant-NGP style, without hashing; pure PyTorch).
    The grids hold local detail, so this has much less spectral bias than an MLP: max_res bounds the finest
    detail it can represent (256 = pixel level on a 256x256 image)."""

    def __init__(self, num_levels=6, min_res=16, max_res=128, features=2, hidden_features=64, hidden_layers=1):
        super().__init__()
        growth = (max_res / min_res) ** (1 / max(1, num_levels - 1))
        self.grids = nn.ParameterList([
            nn.Parameter(torch.empty(1, features, r, r).uniform_(-1e-4, 1e-4))
            for r in (round(min_res * growth ** i) for i in range(num_levels))
        ])
        self.network = _mlp(num_levels * features, hidden_features, hidden_layers)

    def forward(self, coords):
        g = coords.view(1, -1, 1, 2)  # coords are (x, y) in [-1, 1], as grid_sample expects
        feats = [F.grid_sample(grid, g, mode="bilinear", align_corners=True) for grid in self.grids]
        feats = torch.cat(feats, dim=1).squeeze(-1).transpose(1, 2)  # (1, N, num_levels * features)
        return self.network(feats)


INR_KINDS = ("pe", "gaussff", "siren", "grid", "gs")
INR_DEFAULT_LR = {"pe": 1e-3, "gaussff": 1e-3, "siren": 1e-4, "grid": 1e-2, "gs": 1e-2}  # from compare_inr.py


def build_inr(kind="pe", num_freqs=7, ff_scale=2.0, grid_max_res=128, gs_num=4096, gs_isotropic=False,
              init_image=None):
    """INR by name: 'pe' (INR_MLP, the original), 'gaussff', 'siren', 'grid' or 'gs' (2D Gaussian splatting,
    gaussian/gaussian_image.py; init_image optionally starts its intensities from the LF image)."""
    if kind == "pe":
        return INR_MLP(num_freqs=num_freqs)
    if kind == "gaussff":
        return GaussianFourierINR(scale=ff_scale)
    if kind == "siren":
        return SIREN()
    if kind == "grid":
        return MultiResGrid(max_res=grid_max_res)
    if kind == "gs":
        from gaussian.gaussian_image import GaussianImage
        return GaussianImage(num_gaussians=gs_num, isotropic=gs_isotropic, init_image=init_image)
    raise ValueError(f"Unknown INR '{kind}'. Choose from {INR_KINDS}")


def get_coordinate_grid(H, W, device="cpu"):
    y = torch.linspace(-1, 1, H)
    x = torch.linspace(-1, 1, W)
    grid_y, grid_x = torch.meshgrid(y, x, indexing='ij')
    coords = torch.stack([grid_x, grid_y], dim=-1).view(-1, 2)
    return coords.unsqueeze(0).to(device)