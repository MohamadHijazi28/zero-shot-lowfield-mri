"""Way 1, step 1: is an anchored (G x G) Gaussian map a good enough representation of HF slices to train a
prior on it?

For several lattice sizes G (and the shape regulariser), fits anchored GS maps to HF val slices, batched, and
reports
  - fidelity: PSNR of the rendered map to HF at each iteration (the prior can never be better than this),
  - cost: seconds per slice in a batch (step 2 fits all ~6400 training slices),
  - map statistics: mean / std of every channel and its spatial smoothness (mean |difference| between
    neighbouring Gaussians, relative to the channel's std). Smooth, well-scaled maps are what a diffusion model
    learns easily; noisy maps (each Gaussian doing something unrelated to its neighbours) are not.
Also fits the noisy LF slices for one setting (PSNR to HF), the "GS of LF" that could initialise reconstruction.

    python gs_prior/fit_anchored.py                    # default sweep, 8 val slices
    python gs_prior/fit_anchored.py --grids 64 --regs 0,1e-3 --iters 500

Writes local_results/gs_anchored/{summary.txt, per_slice.csv, renders.png, maps_G<g>.png}.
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
from gs_prior.anchored_gs import AnchoredGS, CHANNELS, batch_psnr  # noqa: E402
from diffdeur_physics import ForwardDegradation, LocalZeroShotDataset, split_by_patient, split_val_test  # noqa: E402
from main_diffdeur import DATA_DIR, test_slice_indices  # noqa: E402

OUT_DIR = "local_results/gs_anchored"
CROP = (slice(96, 192), slice(80, 176))


def smoothness(p):
    """Per channel: mean |difference between horizontal and vertical neighbours| / std of the channel."""
    out = []
    for c in range(p.shape[1]):
        x = p[:, c]
        diff = torch.cat([(x[:, :, 1:] - x[:, :, :-1]).abs().flatten(), (x[:, 1:] - x[:, :-1]).abs().flatten()])
        out.append((diff.mean() / (x.std() + 1e-8)).item())
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_slices", type=int, default=8)
    parser.add_argument("--grids", default="32,48,64,96,128", help="lattice sizes G (G x G Gaussians)")
    parser.add_argument("--regs", default="0,1e-3", help="shape regulariser weights (each run at every G)")
    parser.add_argument("--iters", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=3e-2)
    parser.add_argument("--lf_grid", type=int, default=64, help="G for the extra fit to the noisy LF slices")
    args = parser.parse_args()

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(OUT_DIR, exist_ok=True)
    forward_op = ForwardDegradation(downsample_factor=2).to(DEVICE)
    _, heldout = split_by_patient(DATA_DIR)
    val_files, _ = split_val_test(heldout)
    dataset = LocalZeroShotDataset(DATA_DIR, forward_op, files=val_files)
    lfs, hfs, names = [], [], []
    for n, idx in enumerate(test_slice_indices(dataset, args.num_slices)):
        torch.manual_seed(n)  # same LF noise as evaluate.py
        lf, hf = dataset[idx]
        lfs.append(lf)
        hfs.append(hf)
        names.append(dataset.files[idx])
    lf, hf = torch.stack(lfs).to(DEVICE), torch.stack(hfs).to(DEVICE)
    checkpoints = sorted({c for c in (50, 100, 200, 500, 1000, 2000, 5000) if c <= args.iters} | {args.iters})
    grids = [int(g) for g in args.grids.split(",")]
    regs = [float(r) for r in args.regs.split(",")]
    print(f"Running on {DEVICE} | {len(names)} val slices (one batch) | G={grids} | reg={regs} | {args.iters} iters")

    runs = [(G, reg, "HF") for G in grids for reg in regs] + [(args.lf_grid, regs[0], "LF")]
    rows, results = [], {}
    for G, reg, target_name in runs:
        gs = AnchoredGS(G, device=DEVICE)
        target = hf if target_name == "HF" else lf
        t0 = time.time()
        p, trace = gs.fit(target, iters=args.iters, lr=args.lr, reg=reg, checkpoints=checkpoints, hf=hf)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        sec = (time.time() - t0) / len(names)
        key = f"G{G} reg{reg:g} {target_name}"
        results[key] = (G, reg, target_name, p, trace, sec)
        for it, ps, ps_hf in trace:
            for i, fname in enumerate(names):
                rows.append({"run": key, "G": G, "reg": reg, "target": target_name, "slice": fname, "iter": it,
                             "psnr_target": ps[i].item(), "psnr_hf": ps_hf[i].item()})
        print(f"  {key:<20} PSNR to {target_name} {trace[-1][1].mean():.2f} | to HF {trace[-1][2].mean():.2f} | "
              f"{sec:.2f} s/slice in the batch")
    with open(f"{OUT_DIR}/per_slice.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # ---- Summary
    lines = [f"{len(names)} val slices | {args.iters} Adam iterations (lr {args.lr}, cosine to 0.1x) | {DEVICE}",
             f"Map size = G x G x 6 values (the image has 65536 pixels)", "",
             "Fidelity: mean PSNR of the rendered map to HF at each iteration; time per slice (batched)",
             f"{'Run':<20} {'values':>7} " + "".join(f"{c:>7}" for c in checkpoints) + f" {'s/slice':>8}"]
    for key, (G, reg, tgt, p, trace, sec) in results.items():
        lines.append(f"{key:<20} {G * G * 6:>7} " + "".join(f"{t[2].mean():7.2f}" for t in trace) + f" {sec:8.2f}")
    lines += ["", "Map statistics (HF fits): mean / std of each raw channel, and smoothness = mean |neighbour "
                  "difference| / std (lower = smoother map; ~1.1 would be spatially uncorrelated noise)",
              f"{'Run':<20} " + "".join(f"{c:>22}" for c in CHANNELS)]
    for key, (G, reg, tgt, p, trace, sec) in results.items():
        if tgt != "HF":
            continue
        sm = smoothness(p)
        lines.append(f"{key:<20} " + "".join(f"{p[:, c].mean():6.2f}/{p[:, c].std():5.2f} sm {sm[c]:4.2f}"
                                             for c in range(6)))
    summary = "\n".join(lines)
    print("\n" + summary)
    with open(f"{OUT_DIR}/summary.txt", "w") as f:
        f.write(summary + "\n")

    # ---- Figures: renders of slice 0 (full + crop), and the parameter maps of slice 0 for every HF run
    hf_runs = [(k, v) for k, v in results.items() if v[2] == "HF"]
    panels = [(k, AnchoredGS(v[0], device=DEVICE).render(v[3][:1])) for k, v in hf_runs] + [("High-Field", hf[:1])]
    fig, axes = plt.subplots(2, len(panels), figsize=(3.2 * len(panels), 6.6))
    for col, (name, img) in enumerate(panels):
        im = img.detach().clamp(0, 1).cpu().squeeze().numpy()
        title = name if name == "High-Field" else f"{name}\n{batch_psnr(img, hf[:1]).item():.2f} dB"
        axes[0, col].imshow(im, cmap="gray", vmin=0, vmax=1)
        axes[0, col].set_title(title, fontsize=8)
        axes[1, col].imshow(im[CROP], cmap="gray", vmin=0, vmax=1)
        for ax in axes[:, col]:
            ax.axis("off")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/renders.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    for key, (G, reg, tgt, p, trace, sec) in hf_runs:
        fig, axes = plt.subplots(1, 6, figsize=(20, 3.6))
        for c, ax in enumerate(axes):
            ax.imshow(p[0, c].cpu().numpy(), cmap="gray")
            ax.set_title(CHANNELS[c], fontsize=9)
            ax.axis("off")
        fig.suptitle(f"{key}: raw parameter maps of slice 0", fontsize=10)
        plt.tight_layout()
        plt.savefig(f"{OUT_DIR}/maps_{key.replace(' ', '_')}.png", dpi=90, bbox_inches="tight")
        plt.close(fig)
    print(f"\nSaved {OUT_DIR}/summary.txt, per_slice.csv, renders.png and maps_*.png")
