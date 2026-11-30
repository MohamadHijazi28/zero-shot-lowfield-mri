"""Way 1, step 2b: train a diffusion prior on anchored Gaussian maps of HF slices (HF only, no LF, no pairs).

Same score network and EDM training as the image prior (diffdeur_score_model.ScoreUNet,
train_diffusion_prostate.py), on (6, G, G) maps instead of (1, 256, 256) images:
  - input: raw maps normalised per channel (stats.json from encode_gs_dataset.py), so data_mean 0, sigma_data 1,
  - augmentation: left-right flips done in map space (gs_maps.flip_maps),
  - noise levels: sigma ~ LogNormal(p_mean, p_std), clamped to [0.002, sigma_max], with sigma_max = the largest
    distance between training maps (Song et al.), measured on the data,
  - U-Net 96 -> 48 -> 24 -> 12, attention at 24 and in the bottleneck.

Monitoring on HF val maps (unseen patients), every --val_every epochs:
  - Tweedie denoising at several sigmas, measured as the PSNR of the rendered denoised map to the render of the
    clean map (image space, what matters for reconstruction),
  - unconditional samples (EDM Heun sampler, 40 steps) rendered to images: do they look like prostate MRI?

    python gs_prior/train_gs_prior.py --tag g96                     # train
    python gs_prior/train_gs_prior.py --tag g96 --sample_only       # samples from a trained prior

Checkpoints: weights_gs/prior_<tag>/score_latest.pth (+ snapshots) | results: local_results/gs_prior_<tag>/
"""
import os
import sys
import copy
import json
import time
import argparse

import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
from diffdeur_score_model import ScoreUNet  # noqa: E402
from gs_prior.anchored_gs import AnchoredGS, CHANNELS, batch_psnr, smoothness  # noqa: E402
from gs_prior.gs_maps import (MapNormalizer, load_maps, flip_maps, render_batched, edm_sample,  # noqa: E402
                              load_gs_prior, max_pairwise_distance)

SIGMA_MIN = 0.002
VAL_SIGMAS = (0.05, 0.2, 0.5, 1.0, 5.0)


def edm_loss(model, z, sigma_max, p_mean, p_std):
    """EDM denoising score matching (Karras et al. 2022), as in train_diffusion_prostate.py."""
    sigmas = torch.exp(torch.randn(z.shape[0], device=z.device) * p_std + p_mean).clamp(SIGMA_MIN, sigma_max)
    s = sigmas.view(-1, 1, 1, 1)
    denoised = model.denoise(z + s * torch.randn_like(z), sigmas)
    weight = (s ** 2 + model.sigma_data ** 2) / (s * model.sigma_data) ** 2
    return (weight * (denoised - z) ** 2).mean()


@torch.no_grad()
def validate(model, z_val, norm, renderer, ref_img):
    """PSNR of render(denoised map) to render(clean map), per sigma (fixed noise, comparable across epochs)."""
    model.eval()
    gen = torch.Generator(device=z_val.device).manual_seed(0)
    out = {}
    for sigma in VAL_SIGMAS:
        noise = torch.randn(z_val.shape, generator=gen, device=z_val.device)
        sig = torch.full((z_val.shape[0],), sigma, device=z_val.device)
        z0 = torch.cat([model.denoise(z_val[i:i + 16] + sigma * noise[i:i + 16], sig[i:i + 16])
                        for i in range(0, z_val.shape[0], 16)])
        out[sigma] = batch_psnr(render_batched(renderer, norm.denormalize(z0)).clamp(0, 1), ref_img).mean().item()
    return out


@torch.no_grad()
def save_samples(model, norm, renderer, sigma_max, real_img, path, num=8, steps=40, seed=0):
    """Renders `num` unconditional samples next to `num` real val renders; returns the samples (raw maps)."""
    model.eval()
    dev = real_img.device
    gen = torch.Generator(device=dev).manual_seed(seed)
    z = edm_sample(model, (num, 6, renderer.G, renderer.G), sigma_max, steps=steps, device=dev, generator=gen)
    p = norm.denormalize(z)
    img = render_batched(renderer, p)
    fig, axes = plt.subplots(2, num, figsize=(2.4 * num, 5))
    for i in range(num):
        axes[0, i].imshow(img[i, 0].clamp(0, 1).cpu().numpy(), cmap="gray", vmin=0, vmax=1)
        axes[1, i].imshow(real_img[i % real_img.shape[0], 0].cpu().numpy(), cmap="gray", vmin=0, vmax=1)
    axes[0, 0].set_title("samples from the GS prior (rendered)", fontsize=9, loc="left")
    axes[1, 0].set_title("real HF val slices (rendered maps)", fontsize=9, loc="left")
    for ax in axes.flat:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=80, bbox_inches="tight")
    plt.close(fig)
    return p, img  # img not clamped


def sample_report(model, norm, renderer, config, p_val, real_img, out_dir, num):
    """Samples vs real maps: per-channel mean / std and smoothness, image intensity statistics."""
    p, img = save_samples(model, norm, renderer, config["sigma_max"], real_img, f"{out_dir}/samples.png", num=num)
    sm_s, sm_r = smoothness(p), smoothness(p_val)
    lines = [f"{num} unconditional samples (EDM Heun, 40 steps) vs {p_val.shape[0]} real HF val maps",
             f"{'channel':<12} {'mean s/r':>16} {'std s/r':>16} {'smooth s/r':>14}"]
    for c in range(6):
        lines.append(f"{CHANNELS[c]:<12} {p[:, c].mean():7.3f}/{p_val[:, c].mean():7.3f}  "
                     f"{p[:, c].std():7.3f}/{p_val[:, c].std():7.3f}  {sm_s[c]:6.2f}/{sm_r[c]:6.2f}")
    lines.append(f"rendered image (samples/real): mean {img.clamp(0, 1).mean():.3f}/{real_img.mean():.3f} | std "
                 f"{img.clamp(0, 1).std():.3f}/{real_img.std():.3f} | pixels outside [0, 1] before clamping "
                 f"{((img < -0.02) | (img > 1.02)).float().mean():.2%}")
    report = "\n".join(lines)
    print(report)
    with open(f"{out_dir}/samples.txt", "w") as f:
        f.write(report + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="g96")
    parser.add_argument("--maps_dir", default="weights_gs/maps")
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--ema_decay", type=float, default=0.999)
    parser.add_argument("--warmup_steps", type=int, default=1000)
    parser.add_argument("--base_ch", type=int, default=64)
    parser.add_argument("--p_mean", type=float, default=-0.5,
                        help="log-sigma mean; EDM's -1.2 is for sigma_data 0.5, the normalised maps have 1")
    parser.add_argument("--p_std", type=float, default=1.4)
    parser.add_argument("--val_every", type=int, default=10)
    parser.add_argument("--save_every", type=int, default=50)
    parser.add_argument("--num_samples", type=int, default=8)
    parser.add_argument("--sample_only", action="store_true")
    parser.add_argument("--max_train", type=int, default=0, help="debug: limit the number of training maps")
    args = parser.parse_args()

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_dir, out_dir = f"weights_gs/prior_{args.tag}", f"local_results/gs_prior_{args.tag}"
    latest = f"{ckpt_dir}/score_latest.pth"
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    p_val, stats, _ = load_maps(args.maps_dir, "val")
    norm = MapNormalizer(stats["mean"], stats["std"])
    renderer = AnchoredGS(stats["G"], device=DEVICE)
    p_val = p_val.float().to(DEVICE)
    z_val = norm.normalize(p_val)
    ref_img = render_batched(renderer, p_val).clamp(0, 1)  # what a perfect denoiser would render

    if args.sample_only:
        model, norm, renderer, config = load_gs_prior(latest, DEVICE)
        print(f"Loaded {latest} (epoch {torch.load(latest, map_location='cpu')['epoch']})")
        sample_report(model, norm, renderer, config, p_val, ref_img, out_dir, args.num_samples)
        sys.exit()

    p_train, _, _ = load_maps(args.maps_dir, "train")
    if args.max_train:
        p_train = p_train[:args.max_train]
    z_train = norm.normalize(p_train.to(DEVICE)).half()  # whole training set on the GPU (~0.7 GB)
    sigma_max = max_pairwise_distance(z_train)
    print(f"Running on {DEVICE} | {z_train.shape[0]} training maps {tuple(z_train.shape[1:])} | "
          f"{z_val.shape[0]} val maps | sigma_max {sigma_max:.1f} (largest distance between training maps)")

    model_config = dict(in_channels=6, out_channels=6, base_ch=args.base_ch, ch_mults=(1, 2, 2, 4),
                        num_res_blocks=2, attn_resolutions=(stats["G"] // 4,), img_size=stats["G"], dropout=0.1,
                        data_mean=0.0, sigma_data=1.0)
    config = {"model": model_config, "sigma_min": SIGMA_MIN, "sigma_max": sigma_max, "stats": stats,
              "sigma_sampling": {"p_mean": args.p_mean, "p_std": args.p_std}, "maps_dir": args.maps_dir}
    model = ScoreUNet(**model_config).to(DEVICE)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    steps_per_epoch = z_train.shape[0] // args.batch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup_steps))
    print(f"Score model {sum(q.numel() for q in model.parameters()) / 1e6:.1f}M parameters | "
          f"{steps_per_epoch} steps per epoch | sigma ~ LogNormal({args.p_mean}, {args.p_std})")

    use_bf16 = DEVICE == "cuda" and torch.cuda.is_bf16_supported()
    if DEVICE == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    start_epoch, step, log = 1, 0, []
    if os.path.exists(latest):
        ck = torch.load(latest, map_location=DEVICE)
        model.load_state_dict(ck["model_state_dict"])
        ema.load_state_dict(ck["ema_state_dict"])
        opt.load_state_dict(ck["optimizer_state_dict"])
        sched.load_state_dict(ck["scheduler_state_dict"])
        start_epoch, step, log = ck["epoch"] + 1, ck["step"], ck.get("log", [])
        config["sigma_max"] = sigma_max = ck["config"]["sigma_max"]
        print(f"Resumed from {latest} at epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        perm = torch.randperm(z_train.shape[0], device=DEVICE)
        for b in range(steps_per_epoch):
            z = z_train[perm[b * args.batch:(b + 1) * args.batch]].float()
            flip = torch.rand(z.shape[0], device=DEVICE) < 0.5
            z = torch.where(flip.view(-1, 1, 1, 1), flip_maps(z), z)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss = edm_loss(model, z, sigma_max, args.p_mean, args.p_std)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            with torch.no_grad():
                for q_ema, q in zip(ema.parameters(), model.parameters()):
                    q_ema.lerp_(q, 1 - args.ema_decay)
            total += loss.item()
        line = f"epoch {epoch:4d} | loss {total / steps_per_epoch:.4f} | {time.time() - t0:.0f}s"

        if epoch % args.val_every == 0 or epoch == args.epochs:
            psnrs = validate(ema, z_val, norm, renderer, ref_img)
            line += " | val Tweedie PSNR (rendered) " + " ".join(f"s{s}:{v:.2f}" for s, v in psnrs.items())
            log.append({"epoch": epoch, "loss": total / steps_per_epoch, **{f"psnr_s{s}": v for s, v in psnrs.items()}})
            save_samples(ema, norm, renderer, sigma_max, ref_img, f"{out_dir}/samples_epoch{epoch:04d}.png",
                         num=args.num_samples)
            with open(f"{out_dir}/log.json", "w") as f:
                json.dump(log, f, indent=1)
        print(line, flush=True)

        ck = {"epoch": epoch, "step": step, "config": config, "log": log, "model_state_dict": model.state_dict(),
              "ema_state_dict": ema.state_dict(), "optimizer_state_dict": opt.state_dict(),
              "scheduler_state_dict": sched.state_dict()}
        torch.save(ck, latest + ".tmp")
        os.replace(latest + ".tmp", latest)
        if epoch % args.save_every == 0 or epoch == args.epochs:
            torch.save(ck, f"{ckpt_dir}/score_epoch_{epoch}.pth")

    model, norm, renderer, config = load_gs_prior(latest, DEVICE)
    sample_report(model, norm, renderer, config, p_val, ref_img, out_dir, args.num_samples)
