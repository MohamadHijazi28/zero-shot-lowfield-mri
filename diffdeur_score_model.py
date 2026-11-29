import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# Measured on ready_data at 256x256 (intensities in [0, 1])
DATA_MEAN = 0.25
SIGMA_DATA = 0.2
# VE-SDE noise range. sigma_max ~ max pairwise distance between training images (~86), as in Song et al. [25]
SIGMA_MIN = 0.002
SIGMA_MAX = 80.0


class GaussianFourierProjection(nn.Module):
    """Random Fourier features of the noise level (NCSN++ style)."""

    def __init__(self, dim, scale=16.0):
        super().__init__()
        self.register_buffer("W", torch.randn(dim // 2) * scale)

    def forward(self, x):
        x_proj = x[:, None] * self.W[None, :] * 2 * math.pi
        return torch.cat([x_proj.sin(), x_proj.cos()], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, emb_dim, dropout=0.1, use_attn=False):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.emb = nn.Linear(emb_dim, out_ch)
        self.norm2 = nn.GroupNorm(32, out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.attn = AttnBlock(out_ch) if use_attn else None

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb(F.silu(emb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        h = (h + self.skip(x)) / math.sqrt(2)
        if self.attn is not None:
            h = self.attn(h)
        return h


class AttnBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.norm = nn.GroupNorm(32, ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(B, 3, C, H * W).transpose(-1, -2).unbind(1)
        h = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None])[:, 0]
        h = h.transpose(-1, -2).reshape(B, C, H, W)
        return (x + self.proj(h)) / math.sqrt(2)


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x, emb):
        return self.conv(x)


class Upsample(nn.Module):
    """Nearest-neighbour upsampling + conv (ConvTranspose2d tends to produce checkerboard artifacts)."""

    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x, emb):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class ScoreUNet(nn.Module):
    """Noise-conditioned U-Net for VE-SDE score estimation.

    Uses EDM preconditioning (Karras et al. 2022): the network F predicts a scaled clean image, and
        D(x, sigma) = mean + c_skip * (x - mean) + c_out * F(c_in * (x - mean), log(sigma) / 4)
    is the denoiser (= Tweedie estimate x0|t). forward() returns the score (D - x) / sigma^2, so
    x + sigma^2 * score == D, exactly Eq. 5 of the paper.
    """

    def __init__(self, in_channels=1, out_channels=1, base_ch=64, ch_mults=(1, 2, 2, 4), num_res_blocks=2,
                 attn_resolutions=(32,), img_size=256, dropout=0.1, data_mean=DATA_MEAN, sigma_data=SIGMA_DATA):
        super().__init__()
        self.data_mean = data_mean
        self.sigma_data = sigma_data
        emb_dim = base_ch * 4

        self.embed = nn.Sequential(
            GaussianFourierProjection(base_ch),
            nn.Linear(base_ch, emb_dim), nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        self.stem = nn.Conv2d(in_channels, base_ch, 3, padding=1)

        # Encoder
        self.down = nn.ModuleList()
        skip_chs = [base_ch]
        ch, res = base_ch, img_size
        for level, mult in enumerate(ch_mults):
            out_ch = base_ch * mult
            for _ in range(num_res_blocks):
                self.down.append(ResBlock(ch, out_ch, emb_dim, dropout, use_attn=res in attn_resolutions))
                ch = out_ch
                skip_chs.append(ch)
            if level != len(ch_mults) - 1:
                self.down.append(Downsample(ch))
                skip_chs.append(ch)
                res //= 2

        # Bottleneck
        self.mid = nn.ModuleList([
            ResBlock(ch, ch, emb_dim, dropout, use_attn=True),
            ResBlock(ch, ch, emb_dim, dropout),
        ])

        # Decoder
        self.up = nn.ModuleList()
        for level, mult in reversed(list(enumerate(ch_mults))):
            out_ch = base_ch * mult
            for _ in range(num_res_blocks + 1):
                self.up.append(ResBlock(ch + skip_chs.pop(), out_ch, emb_dim, dropout,
                                        use_attn=res in attn_resolutions))
                ch = out_ch
            if level != 0:
                self.up.append(Upsample(ch))
                res *= 2

        self.out = nn.Sequential(nn.GroupNorm(32, ch), nn.SiLU(), nn.Conv2d(ch, out_channels, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def _network(self, x, c_noise):
        emb = self.embed(c_noise)
        h = self.stem(x)
        hs = [h]
        for m in self.down:
            h = m(h, emb)
            hs.append(h)
        for m in self.mid:
            h = m(h, emb)
        for m in self.up:
            if isinstance(m, Upsample):
                h = m(h, emb)
            else:
                h = m(torch.cat([h, hs.pop()], dim=1), emb)
        return self.out(h)

    def denoise(self, x, sigma):
        """D(x, sigma): estimate of the clean image (Tweedie's x0|t)."""
        sigma = sigma.reshape(-1).to(x.dtype)
        if sigma.numel() == 1:
            sigma = sigma.expand(x.shape[0])
        s = sigma.view(-1, 1, 1, 1)
        sd2 = self.sigma_data ** 2
        c_skip = sd2 / (s ** 2 + sd2)
        c_out = s * self.sigma_data / torch.sqrt(s ** 2 + sd2)
        c_in = 1.0 / torch.sqrt(s ** 2 + sd2)
        c_noise = torch.log(sigma) / 4

        x_c = x - self.data_mean
        F_x = self._network(c_in * x_c, c_noise)
        return self.data_mean + c_skip * x_c + c_out * F_x.to(x.dtype)

    def forward(self, x, sigma):
        """Score s(x, sigma) = (D(x, sigma) - x) / sigma^2."""
        s = sigma.reshape(-1).to(x.dtype).view(-1, 1, 1, 1)
        return (self.denoise(x, sigma) - x) / s ** 2


def load_score_model(path, device, use_ema=True):
    """Loads a checkpoint written by train_diffusion_prostate.py. Returns (model, config)."""
    checkpoint = torch.load(path, map_location=device)
    config = checkpoint["config"]
    model = ScoreUNet(**config["model"]).to(device)
    model.load_state_dict(checkpoint["ema_state_dict" if use_ema else "model_state_dict"])
    model.eval()
    return model, config
