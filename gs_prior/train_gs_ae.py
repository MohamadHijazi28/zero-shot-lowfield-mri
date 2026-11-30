"""Way 1, step 1b: train the GS autoencoder on HF training slices only, and evaluate it on HF val slices.

Loss: MSE(render(encode(x)), x) + tv * shape_tv(encode(x)). The TV term pulls neighbouring Gaussians' shapes
together, so the maps are coherent (learnable by a diffusion prior); tv=0 shows what the encoder alone gives.

    python gs_prior/train_gs_ae.py --tag tv1e-4                     # train (~30-40 min on one GPU)
    python gs_prior/train_gs_ae.py --tag tv0 --tv 0
    python gs_prior/train_gs_ae.py --tag tv1e-4 --eval_only          # evaluate a trained checkpoint

Evaluation (30 val slices, never seen in training): PSNR of render(encode(HF)) to HF, the same after N steps of
per-image refinement from the encoder output, map smoothness per channel (compare with the direct per-image
fits in local_results/gs_anchored: G96 40.9 dB, smoothness 0.90-1.05), and encoding time.
Checkpoint: weights_gs/ae_<tag>.pth | results: local_results/gs_ae_<tag>/
"""
import os
import sys
import time
import math
import argparse
import statistics

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
from gs_prior.gs_autoencoder import GSAutoencoder, HFSlices  # noqa: E402
from gs_prior.anchored_gs import CHANNELS, shape_tv, smoothness, batch_psnr  # noqa: E402
from diffdeur_physics import split_by_patient, split_val_test  # noqa: E402
from main_diffdeur import DATA_DIR  # noqa: E402

CROP = (slice(96, 192), slice(80, 176))


def val_slices(num):
    """Evenly spaced HF val slices (same selection rule as main_diffdeur.test_slice_indices)."""
    _, heldout = split_by_patient(DATA_DIR)
    val_files, _ = split_val_test(heldout)
    step = max(1, len(val_files) // num)
    files = val_files[::step][:num]
    ds = HFSlices(DATA_DIR, files)
    return files, torch.stack([ds[i] for i in range(len(files))])


@torch.no_grad()
def quick_val(model, x_val, device):
    model.eval()
    out, p = model(x_val.to(device))
    model.train()
    return batch_psnr(out, x_val.to(device)).mean().item(), smoothness(p)


def evaluate(model, args, device, out_dir):
    files, x = val_slices(args.eval_slices)
    x = x.to(device)
    model.eval()
    with torch.no_grad():
        model(x[:2])  # warm-up
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        p = model.encode(x)
        if device == "cuda":
            torch.cuda.synchronize()
        enc_sec = (time.time() - t0) / len(files)
        out = model.renderer.render(p)
    psnr_enc = batch_psnr(out, x)
    sm_enc = smoothness(p)
    p_ref, trace = model.renderer.fit(x, iters=args.refine, lr=3e-2, tv=args.tv, p_init=p,
                                      checkpoints=(args.refine,)) if args.refine > 0 else (p, [])
    psnr_ref = trace[-1][1] if trace else psnr_enc
    sm_ref = smoothness(p_ref)

    lines = [f"GS autoencoder '{args.tag}' | G={args.G} | tv={args.tv} | {len(files)} HF val slices (unseen)",
             "Reference (per-image fits from the canonical start, gs_anchored, 8 slices, 1000 iters): "
             "G96 40.9 dB, shape smoothness 0.90-1.05 (1.13 = noise)", "",
             f"{'':<28} {'PSNR to HF':>11}   " + " ".join(f"{c[:11]:>11}" for c in CHANNELS),
             f"{'encoder (1 forward pass)':<28} {psnr_enc.mean():7.2f} dB   " + " ".join(f"{s:11.2f}" for s in sm_enc),
             f"{f'+ {args.refine} refinement steps':<28} {psnr_ref.mean():7.2f} dB   "
             + " ".join(f"{s:11.2f}" for s in sm_ref),
             "", f"Encoding time: {enc_sec * 1000:.1f} ms per slice (vs ~8 s per slice for a 1000-step fit)",
             f"PSNR per slice (encoder): min {psnr_enc.min():.2f} | median {psnr_enc.median():.2f} | "
             f"max {psnr_enc.max():.2f}"]
    summary = "\n".join(lines)
    print("\n" + summary)
    os.makedirs(out_dir, exist_ok=True)
    with open(f"{out_dir}/summary.txt", "w") as f:
        f.write(summary + "\n")

    # Figure: HF / encoder render / refined render (+ crops), and the 6 maps of slice 0
    panels = [("High-Field", x[:1]), (f"encoder {psnr_enc[0]:.2f} dB", out[:1]),
              (f"+{args.refine} refine {psnr_ref[0]:.2f} dB", model.renderer.render(p_ref[:1]))]
    fig, axes = plt.subplots(2, 3 + 6, figsize=(30, 7))
    for col, (name, img) in enumerate(panels):
        im = img.detach().clamp(0, 1).cpu().squeeze().numpy()
        axes[0, col].imshow(im, cmap="gray", vmin=0, vmax=1)
        axes[0, col].set_title(name, fontsize=9)
        axes[1, col].imshow(im[CROP], cmap="gray", vmin=0, vmax=1)
    for c in range(6):
        axes[0, 3 + c].imshow(p[0, c].cpu().numpy(), cmap="gray")
        axes[0, 3 + c].set_title(f"encoder: {CHANNELS[c]}", fontsize=9)
        axes[1, 3 + c].imshow(p_ref[0, c].cpu().numpy(), cmap="gray")
        axes[1, 3 + c].set_title(f"refined: {CHANNELS[c]}", fontsize=9)
    for ax in axes.flat:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/encoder_slice0.png", dpi=80, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_dir}/summary.txt and encoder_slice0.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="tv1e-4")
    parser.add_argument("--G", type=int, default=96)
    parser.add_argument("--tv", type=float, default=1e-4, help="weight of the shape TV term")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--base", type=int, default=32, help="encoder width")
    parser.add_argument("--eval_slices", type=int, default=30)
    parser.add_argument("--refine", type=int, default=200, help="per-image refinement steps in the evaluation")
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument("--max_train", type=int, default=0, help="debug: limit the number of training slices")
    args = parser.parse_args()

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = f"weights_gs/ae_{args.tag}.pth"
    out_dir = f"local_results/gs_ae_{args.tag}"
    os.makedirs("weights_gs", exist_ok=True)
    model = GSAutoencoder(args.G, args.base, device=DEVICE).to(DEVICE)
    print(f"Running on {DEVICE} | G={args.G} | tv={args.tv} | encoder params "
          f"{sum(q.numel() for q in model.parameters()) / 1e6:.2f}M")

    if not args.eval_only:
        train_files, _ = split_by_patient(DATA_DIR)  # HF slices of the prior's training patients only
        if args.max_train:
            train_files = train_files[:args.max_train]
        loader = DataLoader(HFSlices(DATA_DIR, train_files, flip=True), batch_size=args.batch, shuffle=True,
                            num_workers=4 if DEVICE == "cuda" else 0, drop_last=True)
        _, x_val = val_slices(8)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * len(loader), eta_min=args.lr * 0.05)
        print(f"{len(train_files)} HF training slices, {len(loader)} steps per epoch")
        best = -math.inf
        for epoch in range(1, args.epochs + 1):
            t0, losses = time.time(), []
            for x in loader:
                x = x.to(DEVICE)
                out, p = model(x)
                mse = F.mse_loss(out, x)
                loss = mse + args.tv * shape_tv(p)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                losses.append(mse.item())
            val_psnr, sm = quick_val(model, x_val, DEVICE)
            print(f"epoch {epoch:3d} | train PSNR {10 * math.log10(1 / statistics.mean(losses)):.2f} | "
                  f"val PSNR {val_psnr:.2f} | shape smoothness {statistics.mean(sm[:5]):.2f} | "
                  f"{time.time() - t0:.0f}s", flush=True)
            torch.save({"model": model.state_dict(), "G": args.G, "base": args.base, "tv": args.tv,
                        "epoch": epoch}, ckpt.replace(".pth", "_latest.pth"))
            if val_psnr > best:
                best = val_psnr
                torch.save({"model": model.state_dict(), "G": args.G, "base": args.base, "tv": args.tv,
                            "epoch": epoch}, ckpt)

    state = torch.load(ckpt, map_location=DEVICE)
    model.load_state_dict(state["model"])
    print(f"Loaded {ckpt} (epoch {state['epoch']})")
    evaluate(model, args, DEVICE, out_dir)
