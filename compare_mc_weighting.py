"""Compare the paper's MC weighting (Eq. 8) with DiffPIR's weighting, for the pixel grid and the INR.

paper:   MC weight = lambda * sigma_T^2 / sigma_t^2      -> grows to the end of sampling
diffpir: MC weight = sigma_t^2 / (lambda * sigma_n^2)    -> shrinks to the end of sampling
If the texture is the measurement noise being amplified by deconvolution, diffpir should remove it.
"""
import os
import math
import time
import torch
import matplotlib.pyplot as plt

import main_diffdeur as m
from diffdeur_inr import INR_MLP, PixelGrid

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_STEPS = 1000
SIGMA_START = 0.1
SLICE_IDX = 0

if __name__ == "__main__":
    print(f"Running on: {DEVICE}")
    os.makedirs("local_results", exist_ok=True)
    torch.manual_seed(0)

    forward_op, score_net, dataset, sigmas = m.load_experiment(DEVICE, num_steps=NUM_STEPS, split="val")
    lf_tensor, hf_tensor = dataset[SLICE_IDX]
    lf, hf = lf_tensor.unsqueeze(0).to(DEVICE), hf_tensor.unsqueeze(0).to(DEVICE)
    print(f"Slice: {dataset.files[SLICE_IDX]} | LF PSNR {m.psnr(lf, hf):.2f} dB")


    # (name, model factory, lr, mc_weighting, lambda_base)
    variants = [
        ("pixel paper l=0.1", lambda: PixelGrid(lf), 1e-2, "paper", 0.1),
        ("pixel diffpir l=1", lambda: PixelGrid(lf), 1e-2, "diffpir", 1.0),
        ("pixel diffpir l=4", lambda: PixelGrid(lf), 1e-2, "diffpir", 4.0),
        ("pixel diffpir l=16", lambda: PixelGrid(lf), 1e-2, "diffpir", 16.0),
        ("INR f4 paper l=0.1", lambda: INR_MLP(num_freqs=4), 1e-3, "paper", 0.1),
        ("INR f6 diffpir l=1", lambda: INR_MLP(num_freqs=6), 1e-3, "diffpir", 1.0),
        ("INR f6 diffpir l=4", lambda: INR_MLP(num_freqs=6), 1e-3, "diffpir", 4.0),
        ("INR f4 diffpir l=4", lambda: INR_MLP(num_freqs=4), 1e-3, "diffpir", 4.0),
    ]

    results = {"Low-Field": lf}
    for name, make_model, lr, weighting, lam in variants:
        torch.manual_seed(0)
        t0 = time.time()
        out = m.run_diffdeur(lf, score_net, make_model().to(DEVICE), forward_op, sigmas, DEVICE,
                             inr_inner_iters=10, sigma_start=SIGMA_START, lr=lr,
                             mc_weighting=weighting, lambda_base=lam)
        results[name] = out
        print(f"{name}: PSNR {m.psnr(out, hf):.2f} dB ({time.time() - t0:.0f}s)")
    results["High-Field"] = hf

    cols = 5
    rows = math.ceil(len(results) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5.3 * rows))
    axes = axes.flatten()
    for ax in axes:
        ax.axis("off")
    for ax, (name, img) in zip(axes, results.items()):
        ax.imshow(img.detach().cpu().squeeze().numpy(), cmap='gray', vmin=0, vmax=1)
        ax.set_title(f"{name}\n{m.psnr(img, hf):.2f} dB")
    plt.tight_layout()
    plt.savefig("local_results/compare_mc_weighting.png", bbox_inches='tight')
    plt.close(fig)
    print("Saved local_results/compare_mc_weighting.png")
