"""Anchored 2D Gaussian splatting: an image as a G x G map of Gaussian parameters.

Every Gaussian belongs to one cell of a fixed G x G lattice and can move at most one cell away from its anchor.
The representation is therefore an ordered tensor, params of shape (B, C=6, G, G), that a U-Net / diffusion
model can process like an image (unlike a free set of Gaussians, which has no order). The channels are raw,
unconstrained values, so any real tensor is a valid image:
    0, 1  offset x, y          -> offset = tanh(raw) * cell
    2, 3  scale x, y           -> sigma = sigma_min + (sigma_max - sigma_min) * sigmoid(raw)   (pixels)
    4     correlation          -> rho = 0.95 * tanh(raw)
    5     intensity            -> w = raw
The covariance is parameterised as (sigma_x, sigma_y, rho) rather than (scales, angle), which is unique and
continuous (an angle has the pi-periodicity and the swap ambiguity of the two scales), so neighbouring
Gaussians with similar shapes get similar values, which keeps the maps smooth and learnable.

Rendering: I(p) = sum_i w_i exp(-0.5 d^T Sigma_i^-1 d), evaluated on a (2R+1)^2 window around each Gaussian
(sigma is bounded, so the window truncation is at >= 3 standard deviations), batched with index_add.
"""
import math
import torch
import torch.nn.functional as F

CHANNELS = ("offset_x", "offset_y", "scale_x", "scale_y", "correlation", "intensity")
SIGMA_MIN = 0.3
SIGMA_MAX_CELLS = 1.2  # largest scale in cells
SIGMA_INIT_CELLS = 0.6  # initial scale in cells: neighbours overlap, the sum is smooth
RHO_MAX = 0.95


class AnchoredGS:
    """Renderer for a fixed image size and lattice size; holds no learnable state."""

    def __init__(self, G=64, H=256, W=256, device="cpu", R=None):
        """R: half-width of the rendering window in pixels. Default: 3 x the largest possible standard deviation
        (exact for every valid map). A smaller R is much faster and is exact up to the truncated tails of the
        (rare) large Gaussians: the window has (2R + 1)^2 pixels per Gaussian."""
        self.G, self.H, self.W = G, H, W
        self.cell = H / G
        self.sigma_max = SIGMA_MAX_CELLS * self.cell
        # Largest standard deviation along any direction: sigma_max * sqrt(1 + rho_max)
        self.R = R if R is not None else math.ceil(3 * self.sigma_max * math.sqrt(1 + RHO_MAX))
        ys = (torch.arange(G) + 0.5) * H / G - 0.5
        xs = (torch.arange(G) + 0.5) * W / G - 0.5
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        self.anchors = torch.stack([xx, yy]).to(device)  # (2, G, G) pixel centres, (x, y)
        r = torch.arange(-self.R, self.R + 1, dtype=torch.float32, device=device)
        oy, ox = torch.meshgrid(r, r, indexing="ij")
        self.offsets = torch.stack([ox.flatten(), oy.flatten()], dim=-1)  # (K^2, 2)
        s0 = SIGMA_INIT_CELLS * self.cell
        self.raw_sigma_init = math.log((s0 - SIGMA_MIN) / (self.sigma_max - s0))
        self.sigma_init = s0

    # ---- parameter maps
    def init_params(self, image):
        """Canonical start for (B, 1, H, W) images: Gaussians at their anchors, round, of the initial scale, with
        intensities from the image at the anchors (normalised so the lattice sum approximates the image).
        The same start for every image keeps the fitted maps comparable across images."""
        B = image.shape[0]
        p = torch.zeros(B, 6, self.G, self.G, device=image.device)
        p[:, 2:4] = self.raw_sigma_init
        area = self.cell ** 2 / (2 * math.pi * self.sigma_init ** 2)
        p[:, 5] = F.adaptive_avg_pool2d(image, self.G)[:, 0] * area
        return p

    def decode(self, p):
        """Raw map (B, 6, G, G) -> per-Gaussian centre (B, N, 2), sigma (B, N, 2), rho (B, N), w (B, N)."""
        B = p.shape[0]
        flat = lambda t: t.reshape(B, -1)
        centre = self.anchors[None] + torch.tanh(p[:, 0:2]) * self.cell  # (B, 2, G, G)
        sigma = SIGMA_MIN + (self.sigma_max - SIGMA_MIN) * torch.sigmoid(p[:, 2:4])
        rho = RHO_MAX * torch.tanh(p[:, 4])
        return (centre.reshape(B, 2, -1).transpose(1, 2), sigma.reshape(B, 2, -1).transpose(1, 2),
                flat(rho), flat(p[:, 5]))

    def render(self, p):
        """(B, 6, G, G) raw maps -> (B, 1, H, W) images (differentiable w.r.t. p)."""
        B = p.shape[0]
        mu, sigma, rho, w = self.decode(p)
        base = mu.detach().round()  # (B, N, 2)
        pix = base[:, :, None, :] + self.offsets[None, None]  # (B, N, K^2, 2)
        d = pix - mu[:, :, None, :]
        dx, dy = d[..., 0] / sigma[..., 0:1], d[..., 1] / sigma[..., 1:2]
        r = rho[..., None]
        q = (dx ** 2 - 2 * r * dx * dy + dy ** 2) / (1 - r ** 2)
        px, py = pix[..., 0].long(), pix[..., 1].long()
        inside = (px >= 0) & (px < self.W) & (py >= 0) & (py < self.H)
        val = w[..., None] * torch.exp(-0.5 * q) * inside
        idx = py.clamp(0, self.H - 1) * self.W + px.clamp(0, self.W - 1)
        idx = idx + torch.arange(B, device=p.device).view(B, 1, 1) * (self.H * self.W)
        img = torch.zeros(B * self.H * self.W, device=p.device, dtype=val.dtype)
        img = img.index_add(0, idx.flatten(), val.flatten())
        return img.view(B, 1, self.H, self.W)

    # ---- fitting
    def fit(self, images, iters=1000, lr=3e-2, reg=0.0, checkpoints=(), hf=None, p_init=None, tv=0.0):
        """Fits maps to (B, 1, H, W) images with Adam on MSE (+ reg * mean squared deviation of the raw shape
        channels from the start, + tv * shape_tv). p_init: start (e.g. an encoder's output) instead of the
        canonical start. Returns (params, trace) with trace = [(iter, psnr per image (B,), psnr to hf or None)]."""
        p = (self.init_params(images) if p_init is None else p_init.detach().clone()).requires_grad_(True)
        p0 = p.detach().clone()
        opt = torch.optim.Adam([p], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=lr * 0.1)
        trace = []
        for it in range(1, iters + 1):
            opt.zero_grad()
            out = self.render(p)
            loss = F.mse_loss(out, images)
            if reg > 0:
                loss = loss + reg * ((p[:, :5] - p0[:, :5]) ** 2).mean()
            if tv > 0:
                loss = loss + tv * shape_tv(p)
            loss.backward()
            opt.step()
            sched.step()
            if it in checkpoints:
                with torch.no_grad():
                    out = self.render(p)
                    trace.append((it, batch_psnr(out, images), batch_psnr(out, hf) if hf is not None else None))
        return p.detach(), trace


def shape_tv(p):
    """Mean |difference between neighbouring Gaussians| over the shape channels (offset, scale, correlation):
    pulls each Gaussian towards its neighbours, so the maps become spatially coherent."""
    s = p[:, :5]
    return (s[..., 1:] - s[..., :-1]).abs().mean() + (s[..., 1:, :] - s[..., :-1, :]).abs().mean()


def smoothness(p):
    """Per channel: mean |neighbour difference| / std of the channel (~1.13 = spatially uncorrelated noise)."""
    out = []
    for c in range(p.shape[1]):
        x = p[:, c]
        diff = torch.cat([(x[:, :, 1:] - x[:, :, :-1]).abs().flatten(), (x[:, 1:] - x[:, :-1]).abs().flatten()])
        out.append((diff.mean() / (x.std() + 1e-8)).item())
    return out


def batch_psnr(a, b):
    mse = ((a - b) ** 2).flatten(1).mean(1)
    return 10 * torch.log10(1.0 / mse)
