"""Compare INR representations inside the same DiffDeuR loop, on val slices.

Everything except the representation (and its lr) is the current DIFFDEUR_SETTINGS, and all variants see the
same LF images and seeds, so differences come from the representation alone.

    python compare_inr.py                          # all variants, 8 val slices
    python compare_inr.py --only siren,grid        # variants whose name contains one of these
    python compare_inr.py --list                   # print variant names and exit
"""
import os
import csv
import time
import argparse
import statistics
import torch
import matplotlib.pyplot as plt

import main_diffdeur as m
from diffdeur_inr import INR_MLP, GaussianFourierINR, SIREN, MultiResGrid
from evaluate import load_lpips

# (name, model factory, lr)
VARIANTS = [
    ("PE f7 (current)", lambda: INR_MLP(num_freqs=m.INR_NUM_FREQS), 1e-3),
    ("GaussFF s=2", lambda: GaussianFourierINR(scale=2.0), 1e-3),
    ("GaussFF s=4", lambda: GaussianFourierINR(scale=4.0), 1e-3),
    ("GaussFF s=8", lambda: GaussianFourierINR(scale=8.0), 1e-3),
    ("SIREN lr1e-4", lambda: SIREN(), 1e-4),
    ("SIREN lr3e-4", lambda: SIREN(), 3e-4),
    # Grid256 (pixel-level) is left out: like the pixel grid in diagnose_inr.py it would fit the noise
    ("Grid64 lr1e-2", lambda: MultiResGrid(max_res=64), 1e-2),
    ("Grid128 lr1e-3", lambda: MultiResGrid(max_res=128), 1e-3),
    ("Grid128 lr1e-2", lambda: MultiResGrid(max_res=128), 1e-2),
]
OUT_DIR = "local_results/compare_inr"
CROP = (slice(80, 176), slice(80, 176))  # 96x96 centre crop (prostate) to inspect texture

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_slices", type=int, default=8)
    parser.add_argument("--only", default="", help="comma-separated substrings of variant names (case-insensitive)")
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
    forward_op, score_net, dataset, sigmas = m.load_experiment(DEVICE, split="val")
    lpips_fn = load_lpips(DEVICE)

    indices = m.test_slice_indices(dataset, args.num_slices)
    slices = []
    for n, idx in enumerate(indices):
        torch.manual_seed(n)  # fixed LF noise, same as evaluate.py / tune.py
        lf, hf = dataset[idx]
        slices.append((dataset.files[idx], lf.unsqueeze(0).to(DEVICE), hf.unsqueeze(0).to(DEVICE)))
    print(f"Running on {DEVICE} | {len(slices)} val slices | variants: {[v[0] for v in variants]}")

    rows, first_outputs = [], {}
    for name, make_model, lr in variants:
        settings = dict(m.DIFFDEUR_SETTINGS, lr=lr)
        for n, (fname, lf, hf) in enumerate(slices):
            torch.manual_seed(1000 + n)
            t0 = time.time()
            out = m.run_diffdeur(lf, score_net, make_model().to(DEVICE), forward_op, sigmas, DEVICE, **settings)
            out = out.clamp(0, 1)  # SIREN has a linear output
            row = {"variant": name, "slice": fname, "psnr": m.psnr(out, hf), "ssim": m.ssim(out, hf),
                   "lpips": lpips_fn(out, hf) if lpips_fn else float("nan"), "seconds": time.time() - t0}
            rows.append(row)
            print(f"  {name:<16} [{n + 1}/{len(slices)}] PSNR {row['psnr']:.2f} | SSIM {row['ssim']:.4f} | "
                  f"LPIPS {row['lpips']:.4f} | {row['seconds']:.0f}s")
            if n == 0:
                first_outputs[name] = out
        with open(f"{OUT_DIR}/per_slice.csv", "w", newline="") as f:  # after every variant
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    # Summary, best PSNR first
    lines = [f"{len(slices)} val slices | settings (lr per variant): {m.DIFFDEUR_SETTINGS}",
             f"{'Variant':<18} {'PSNR':>16} {'SSIM':>18} {'LPIPS':>18} {'s/slice':>8}"]
    stats = []
    for name, _, _ in variants:
        r = [x for x in rows if x["variant"] == name]
        stats.append((name, *(statistics.mean(x[k] for x in r) for k in ("psnr", "ssim", "lpips", "seconds")),
                      statistics.stdev(x["psnr"] for x in r) if len(r) > 1 else 0.0))
    for name, p, s, l, sec, p_std in sorted(stats, key=lambda x: -x[1]):
        lines.append(f"{name:<18} {p:7.3f} +- {p_std:5.3f} {s:18.4f} {l:18.4f} {sec:8.1f}")
    summary = "\n".join(lines)
    print("\n" + summary)
    with open(f"{OUT_DIR}/summary.txt", "w") as f:
        f.write(summary + "\n")

    # Figure for the first slice: full image (top) and centre crop (bottom)
    _, lf0, hf0 = slices[0]
    panels = [("Low-Field", lf0)] + list(first_outputs.items()) + [("High-Field", hf0)]
    fig, axes = plt.subplots(2, len(panels), figsize=(3.6 * len(panels), 7.6))
    for col, (name, img) in enumerate(panels):
        im = img.detach().cpu().squeeze().numpy()
        title = name if name == "High-Field" else f"{name}\n{m.psnr(img, hf0):.2f} dB"
        axes[0, col].imshow(im, cmap="gray", vmin=0, vmax=1)
        axes[0, col].set_title(title, fontsize=9)
        axes[1, col].imshow(im[CROP], cmap="gray", vmin=0, vmax=1)
        for ax in axes[:, col]:
            ax.axis("off")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/slice_00.png", bbox_inches="tight", dpi=120)
    plt.close(fig)
    print(f"\nSaved {OUT_DIR}/summary.txt, per_slice.csv and slice_00.png")
