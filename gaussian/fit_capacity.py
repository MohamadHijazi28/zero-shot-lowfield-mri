"""Step 1: how well does a 2D Gaussian-splatting representation fit prostate slices, compared to the INRs?

No diffusion here: every representation is fitted with plain MSE (Adam, full batch) to
  - the HF slice   -> capacity: how much fine detail can it represent, and how fast?
  - the LF slice   -> regularisation: fitting the noisy LF, how close does it get to HF (PSNR to HF), and when
                      does it start reproducing the noise (PSNR to LF above ~34 dB = the noise level 0.02)?
Same 8 val slices and LF noise as compare_inr.py / evaluate.py.

    python gaussian/fit_capacity.py                     # all variants, 8 val slices, 2000 iterations
    python gaussian/fit_capacity.py --only gs --iters 1000
    python gaussian/fit_capacity.py --list

Writes local_results/gs_capacity/{per_fit.csv, summary.txt, curves.png, fits_hf.png}.
"""
import os
import sys
import csv
import time
import math
import argparse
import statistics

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
from gaussian_image import GaussianImage  # noqa: E402  (same folder)
from diffdeur_inr import INR_MLP, MultiResGrid, get_coordinate_grid  # noqa: E402
from diffdeur_physics import ForwardDegradation, LocalZeroShotDataset, split_by_patient, split_val_test  # noqa: E402
from main_diffdeur import DATA_DIR, INR_NUM_FREQS, test_slice_indices  # noqa: E402

OUT_DIR = "local_results/gs_capacity"
NOISE_PSNR = -10 * math.log10(0.02 ** 2)  # 33.98 dB: PSNR of the LF noise itself
CROP = (slice(96, 192), slice(80, 176))  # 96x96 crop (prostate / rectum) for the figure

# (name, factory, lr). GS lr: one lr for all parameters (rescaled internally, see gaussian_image.py)
VARIANTS = [
    ("PE f7", lambda: INR_MLP(num_freqs=INR_NUM_FREQS), 1e-3),
    ("Grid128", lambda: MultiResGrid(max_res=128), 1e-2),
    ("GS 1k", lambda: GaussianImage(num_gaussians=1024), 1e-2),
    ("GS 4k", lambda: GaussianImage(num_gaussians=4096), 1e-2),
    ("GS 16k", lambda: GaussianImage(num_gaussians=16384), 1e-2),
    ("GS 4k iso", lambda: GaussianImage(num_gaussians=4096, isotropic=True), 1e-2),
    ("GS 4k lr3e-3", lambda: GaussianImage(num_gaussians=4096), 3e-3),
    ("GS 4k lr3e-2", lambda: GaussianImage(num_gaussians=4096), 3e-2),
]


def psnr(a, b):
    return 10 * math.log10(1.0 / F.mse_loss(a, b).item())


def fit(model, target, hf, coords, lr, iters, checkpoints):
    """Adam on MSE(model, target). Returns [(iter, psnr_to_target, psnr_to_hf, seconds)] and the final image."""
    H, W = target.shape[-2:]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    trace, t0 = [], time.time()
    for it in range(1, iters + 1):
        opt.zero_grad()
        out = model(coords).view(1, 1, H, W)
        F.mse_loss(out, target).backward()
        opt.step()
        if it in checkpoints:
            with torch.no_grad():
                out = model(coords).view(1, 1, H, W)
            if out.is_cuda:
                torch.cuda.synchronize()
            trace.append((it, psnr(out, target), psnr(out, hf), time.time() - t0))
    return trace, out.detach()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_slices", type=int, default=8)
    parser.add_argument("--iters", type=int, default=2000)
    parser.add_argument("--only", default="", help="comma-separated substrings of variant names")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    variants = VARIANTS
    if args.only:
        keys = [k.strip().lower() for k in args.only.split(",")]
        variants = [v for v in VARIANTS if any(k in v[0].lower() for k in keys)]
    if args.list or not variants:
        print("\n".join(v[0] for v in VARIANTS))
        raise SystemExit

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(OUT_DIR, exist_ok=True)
    forward_op = ForwardDegradation(downsample_factor=2).to(DEVICE)
    _, heldout = split_by_patient(DATA_DIR)
    val_files, _ = split_val_test(heldout)
    dataset = LocalZeroShotDataset(DATA_DIR, forward_op, files=val_files)
    slices = []
    for n, idx in enumerate(test_slice_indices(dataset, args.num_slices)):
        torch.manual_seed(n)  # same LF noise as evaluate.py / compare_inr.py
        lf, hf = dataset[idx]
        slices.append((dataset.files[idx], lf.unsqueeze(0).to(DEVICE), hf.unsqueeze(0).to(DEVICE)))
    coords = get_coordinate_grid(256, 256, DEVICE)
    checkpoints = sorted({c for c in (25, 50, 100, 200, 500, 1000, 2000, 5000) if c <= args.iters} | {args.iters})
    print(f"Running on {DEVICE} | {len(slices)} val slices | {args.iters} iters | {[v[0] for v in variants]}")

    rows, n_params, fits_hf = [], {}, {}
    for name, make, lr in variants:
        for n, (fname, lf, hf) in enumerate(slices):
            for target_name, target in (("HF", hf), ("LF", lf)):
                torch.manual_seed(n)
                model = make().to(DEVICE)
                n_params[name] = sum(p.numel() for p in model.parameters() if p.requires_grad)
                trace, out = fit(model, target, hf, coords, lr, args.iters, checkpoints)
                for it, p_t, p_hf, sec in trace:
                    rows.append({"variant": name, "target": target_name, "slice": fname, "iter": it,
                                 "psnr_target": p_t, "psnr_hf": p_hf, "seconds": sec})
                if n == 0 and target_name == "HF":
                    fits_hf[name] = out
                it, p_t, p_hf, sec = trace[-1]
                print(f"  {name:<13} {target_name} [{n + 1}/{len(slices)}] PSNR to {target_name} {p_t:6.2f} | "
                      f"to HF {p_hf:6.2f} | {sec:5.1f}s")
        with open(f"{OUT_DIR}/per_fit.csv", "w", newline="") as f:  # after every variant
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    # ---- Summary
    def mean(variant, target, key, it):
        return statistics.mean(r[key] for r in rows if r["variant"] == variant and r["target"] == target
                               and r["iter"] == it)

    lf_vs_hf = statistics.mean(psnr(lf, hf) for _, lf, hf in slices)
    last = checkpoints[-1]
    lines = [f"{len(slices)} val slices | {args.iters} Adam iterations, MSE | device {DEVICE}",
             f"LF input vs HF: {lf_vs_hf:.2f} dB | PSNR of the LF noise itself: {NOISE_PSNR:.2f} dB", "",
             "Fit to HF (capacity): PSNR to HF at each iteration, and time to the last one",
             f"{'Variant':<14} {'params':>8} " + "".join(f"{c:>8}" for c in checkpoints) + f"{'sec':>8}"]
    for name, _, _ in variants:
        lines.append(f"{name:<14} {n_params[name]:>8} " + "".join(f"{mean(name, 'HF', 'psnr_target', c):8.2f}"
                                                            for c in checkpoints)
                     + f"{mean(name, 'HF', 'seconds', last):8.1f}")
    lines += ["", "Fit to LF (regularisation): PSNR to HF at each iteration (higher = closer to HF; the peak is the",
              f"best early-stopped denoising) and PSNR to LF at the end (> {NOISE_PSNR:.1f} dB = reproducing the noise)",
              f"{'Variant':<14} " + "".join(f"{c:>8}" for c in checkpoints) + f"{'best':>8} {'to LF':>7}"]
    for name, _, _ in variants:
        curve = [mean(name, "LF", "psnr_hf", c) for c in checkpoints]
        lines.append(f"{name:<14} " + "".join(f"{v:8.2f}" for v in curve) + f"{max(curve):8.2f} "
                     f"{mean(name, 'LF', 'psnr_target', last):7.2f}")
    summary = "\n".join(lines)
    print("\n" + summary)
    with open(f"{OUT_DIR}/summary.txt", "w") as f:
        f.write(summary + "\n")

    # ---- Figures
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for name, _, _ in variants:
        axes[0].plot(checkpoints, [mean(name, "HF", "psnr_target", c) for c in checkpoints], "o-", label=name)
        axes[1].plot(checkpoints, [mean(name, "LF", "psnr_hf", c) for c in checkpoints], "o-", label=name)
        axes[2].plot(checkpoints, [mean(name, "LF", "psnr_target", c) for c in checkpoints], "o-", label=name)
    axes[0].set_title("Fit to HF: PSNR to HF (capacity)")
    axes[1].set_title("Fit to LF: PSNR to HF (higher = denoises / closer to HF)")
    axes[1].axhline(lf_vs_hf, color="k", ls="--", lw=1, label="LF input")
    axes[2].set_title("Fit to LF: PSNR to LF (above the line = fitting the noise)")
    axes[2].axhline(NOISE_PSNR, color="r", ls="--", lw=1, label="noise level 0.02")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("Adam iterations")
        ax.set_ylabel("PSNR (dB)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/curves.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    _, lf0, hf0 = slices[0]
    panels = list(fits_hf.items()) + [("High-Field", hf0)]
    fig, axes = plt.subplots(2, len(panels), figsize=(3.4 * len(panels), 7))
    for col, (name, img) in enumerate(panels):
        im = img.clamp(0, 1).cpu().squeeze().numpy()
        axes[0, col].imshow(im, cmap="gray", vmin=0, vmax=1)
        axes[0, col].set_title(name if name == "High-Field" else f"{name}\n{psnr(img, hf0):.2f} dB", fontsize=9)
        axes[1, col].imshow(im[CROP], cmap="gray", vmin=0, vmax=1)
        for ax in axes[:, col]:
            ax.axis("off")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fits_hf.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {OUT_DIR}/summary.txt, per_fit.csv, curves.png, fits_hf.png")
