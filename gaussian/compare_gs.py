"""Step 2 (screening): 2D Gaussian splatting as the data-fidelity representation inside DiffDeuR.

Everything except the representation and its lr is DIFFDEUR_SETTINGS with the cosine INR lr schedule, K=1, and
the reference is the current best representation (Grid128, lr 1e-2). All variants see the same LF images and
seeds as evaluate.py (slice n: LF noise seed n, sampling seed 1000 + n), so differences come from the
representation alone. Run the best variant afterwards with evaluate.py on 30 val slices (see the summary).

    python gaussian/compare_gs.py                      # all variants, 8 val slices
    python gaussian/compare_gs.py --only "16k,grid"    # variants whose name contains one of these
    python gaussian/compare_gs.py --list
    python gaussian/compare_gs.py --round 2            # round 2: fixed positions, multi-scale, Grid + GS

Writes local_results/compare_gs[_r2]/{per_slice.csv, summary.txt, slice_00.png}.
"""
import os
import sys
import csv
import time
import argparse
import statistics

import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import main_diffdeur as m  # noqa: E402
from diffdeur_inr import MultiResGrid  # noqa: E402
from gaussian.gaussian_image import GaussianImage, MultiScaleGaussianImage, GridPlusGaussians  # noqa: E402
from evaluate import load_lpips  # noqa: E402

OUT_DIR = "local_results/compare_gs"
CROP = (slice(96, 192), slice(80, 176))  # 96x96 crop (prostate / rectum)

# (name, factory(lf) -> model, lr). All GS variants are anisotropic (isotropic lost 4 dB in step 1).
VARIANTS = [
    ("Grid128 (current)", lambda lf: MultiResGrid(max_res=128), 1e-2),
    ("GS 4k lr3e-2", lambda lf: GaussianImage(num_gaussians=4096), 3e-2),
    ("GS 8k lr1e-2", lambda lf: GaussianImage(num_gaussians=8192), 1e-2),
    ("GS 8k lr3e-2", lambda lf: GaussianImage(num_gaussians=8192), 3e-2),
    ("GS 16k lr1e-2", lambda lf: GaussianImage(num_gaussians=16384), 1e-2),
    ("GS 16k lr3e-3", lambda lf: GaussianImage(num_gaussians=16384), 3e-3),
    ("GS 8k lr1e-2 initLF", lambda lf: GaussianImage(num_gaussians=8192, init_image=lf), 1e-2),
]
# Round 2: in round 1 every GS variant lost to the grid on 8/8 slices (-0.47 to -0.74 dB). These target the
# suspected causes: the non-linear dependence on the positions (fixed positions), no coarse-to-fine structure
# (multi-scale levels), or let the grid carry the structure and the Gaussians only the residual detail.
VARIANTS_R2 = [
    ("Grid128 (current)", lambda lf: MultiResGrid(max_res=128), 1e-2),
    ("GS 8k fixed-pos", lambda lf: GaussianImage(num_gaussians=8192, learn_positions=False), 1e-2),
    ("GS multiscale", lambda lf: MultiScaleGaussianImage((256, 1024, 4096, 16384)), 1e-2),
    ("GS multiscale fixed-pos", lambda lf: MultiScaleGaussianImage((256, 1024, 4096, 16384),
                                                                   learn_positions=False), 1e-2),
    ("Grid + GS 8k", lambda lf: GridPlusGaussians(num_gaussians=8192), 1e-2),
]
ROUNDS = {1: VARIANTS, 2: VARIANTS_R2}
SETTINGS = dict(m.DIFFDEUR_SETTINGS, inr_lr_schedule="cosine")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_slices", type=int, default=8)
    parser.add_argument("--only", default="", help="comma-separated substrings of variant names (case-insensitive)")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--round", type=int, default=1, choices=sorted(ROUNDS))
    args = parser.parse_args()

    VARIANTS = ROUNDS[args.round]
    OUT_DIR = OUT_DIR if args.round == 1 else f"{OUT_DIR}_r{args.round}"
    variants = VARIANTS
    if args.only:
        keys = [k.strip().lower() for k in args.only.split(",")]
        variants = [v for v in VARIANTS if any(k in v[0].lower() for k in keys)]
    if args.list or not variants:
        print("\n".join(v[0] for v in VARIANTS))
        raise SystemExit

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(OUT_DIR, exist_ok=True)
    forward_op, score_net, dataset, sigmas = m.load_experiment(DEVICE, split="val")
    lpips_fn = load_lpips(DEVICE)

    slices = []
    for n, idx in enumerate(m.test_slice_indices(dataset, args.num_slices)):
        torch.manual_seed(n)  # same LF noise as evaluate.py
        lf, hf = dataset[idx]
        slices.append((dataset.files[idx], lf.unsqueeze(0).to(DEVICE), hf.unsqueeze(0).to(DEVICE)))
    print(f"Running on {DEVICE} | {len(slices)} val slices | K=1, cosine lr | variants: {[v[0] for v in variants]}")

    rows, first_outputs = [], {}
    for name, make_model, lr in variants:
        for n, (fname, lf, hf) in enumerate(slices):
            torch.manual_seed(1000 + n)  # same sampling seed as evaluate.py (sample k=0)
            t0 = time.time()
            out = m.run_diffdeur(lf, score_net, make_model(lf).to(DEVICE), forward_op, sigmas, DEVICE,
                                 **dict(SETTINGS, lr=lr)).clamp(0, 1)
            row = {"variant": name, "slice": fname, "psnr": m.psnr(out, hf), "ssim": m.ssim(out, hf),
                   "lpips": lpips_fn(out, hf) if lpips_fn else float("nan"), "seconds": time.time() - t0}
            rows.append(row)
            print(f"  {name:<20} [{n + 1}/{len(slices)}] PSNR {row['psnr']:.2f} | SSIM {row['ssim']:.4f} | "
                  f"LPIPS {row['lpips']:.4f} | {row['seconds']:.0f}s")
            if n == 0:
                first_outputs[name] = out
        with open(f"{OUT_DIR}/per_slice.csv", "w", newline="") as f:  # after every variant
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    # Summary: mean over slices, and the paired difference to the reference (first variant run)
    ref = variants[0][0]
    ref_rows = {r["slice"]: r for r in rows if r["variant"] == ref}
    lines = [f"{len(slices)} val slices | K=1 | settings (lr per variant): {SETTINGS}",
             f"Paired difference and wins are against '{ref}' on the same slices and seeds",
             f"{'Variant':<22} {'PSNR':>7} {'SSIM':>7} {'LPIPS':>7} {'s/slice':>8} | {'dPSNR':>6} {'wins':>5} "
             f"{'dLPIPS':>7}"]
    for name, _, _ in variants:
        r = [x for x in rows if x["variant"] == name]
        mean = {k: statistics.mean(x[k] for x in r) for k in ("psnr", "ssim", "lpips", "seconds")}
        d_psnr = [x["psnr"] - ref_rows[x["slice"]]["psnr"] for x in r]
        d_lpips = [x["lpips"] - ref_rows[x["slice"]]["lpips"] for x in r]
        lines.append(f"{name:<22} {mean['psnr']:7.3f} {mean['ssim']:7.4f} {mean['lpips']:7.4f} "
                     f"{mean['seconds']:8.1f} | {statistics.mean(d_psnr):+6.3f} "
                     f"{sum(d > 0 for d in d_psnr):>2}/{len(d_psnr):<2} {statistics.mean(d_lpips):+7.4f}")
    best = max(variants[1:] or variants, key=lambda v: statistics.mean(x["psnr"] for x in rows if x["variant"] == v[0]))
    lines += ["", f"Confirm the best GS variant ('{best[0]}') on 30 val slices, against eval_val_k1_cosine "
              "(Grid, K=1, cosine: 28.91 dB / 0.814 / LPIPS 0.167):",
              "  python evaluate.py --methods lf,diffdeur --split val --num_slices 30 --inr gs --gs_num <N> "
              "--lr <lr> --inr_lr_schedule cosine --texture 0.05:1,0.1:1 --tag val_gs"]
    summary = "\n".join(lines)
    print("\n" + summary)
    with open(f"{OUT_DIR}/summary.txt", "w") as f:
        f.write(summary + "\n")

    # Figure for the first slice: full image (top) and crop (bottom)
    _, lf0, hf0 = slices[0]
    panels = [("Low-Field", lf0)] + list(first_outputs.items()) + [("High-Field", hf0)]
    fig, axes = plt.subplots(2, len(panels), figsize=(3.4 * len(panels), 7))
    for col, (name, img) in enumerate(panels):
        im = img.detach().cpu().squeeze().numpy()
        title = name if name == "High-Field" else f"{name}\n{m.psnr(img, hf0):.2f} dB"
        axes[0, col].imshow(im, cmap="gray", vmin=0, vmax=1)
        axes[0, col].set_title(title, fontsize=9)
        axes[1, col].imshow(im[CROP], cmap="gray", vmin=0, vmax=1)
        for ax in axes[:, col]:
            ax.axis("off")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/slice_00.png", bbox_inches="tight", dpi=110)
    plt.close(fig)
    print(f"\nSaved {OUT_DIR}/summary.txt, per_slice.csv and slice_00.png")
