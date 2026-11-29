"""Find where the texture artifact comes from: the INR itself, or the DiffDeuR loop.

Test 1: fit the INR directly to the HF image. If it can't reproduce HF cleanly, the INR is the limit.
Test 2: run DiffDeuR (sigma_start=0.1) with the INR replaced by a plain pixel grid, and with INR variants.
         If the pixel grid is clean and beats the LF PSNR, the INR causes the artifact.
"""
import os
import math
import time
import torch
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt

import main_diffdeur as m
from diffdeur_inr import INR_MLP, PixelGrid, get_coordinate_grid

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
    H, W = hf.shape[-2:]
    print(f"Slice: {dataset.files[SLICE_IDX]} | LF PSNR {m.psnr(lf, hf):.2f} dB")

    results = {"Low-Field": lf}

    # Test 1: INR capacity
    coords = get_coordinate_grid(H, W, DEVICE)
    for nf in [6, 4]:
        torch.manual_seed(0)
        inr = INR_MLP(num_freqs=nf).to(DEVICE)
        opt = optim.Adam(inr.parameters(), lr=1e-3)
        for _ in range(3000):
            opt.zero_grad()
            F.mse_loss(inr(coords).view(1, 1, H, W), hf).backward()
            opt.step()
        with torch.no_grad():
            out = inr(coords).view(1, 1, H, W)
        results[f"INR f{nf} fit to HF"] = out
        print(f"[Test 1] INR num_freqs={nf} fit directly to HF: PSNR {m.psnr(out, hf):.2f} dB")

    # Test 2: DiffDeuR loop with different data-fidelity representations
    variants = [
        ("pixel grid", lambda: PixelGrid(lf), 1e-2),
        ("INR f6", lambda: INR_MLP(num_freqs=6), 1e-3),
        ("INR f6 lr1e-4", lambda: INR_MLP(num_freqs=6), 1e-4),
        ("INR f4", lambda: INR_MLP(num_freqs=4), 1e-3),
    ]
    for name, make_model, lr in variants:
        torch.manual_seed(0)
        t0 = time.time()
        out = m.run_diffdeur(lf, score_net, make_model().to(DEVICE), forward_op, sigmas, DEVICE,
                             inr_inner_iters=10, sigma_start=SIGMA_START, lr=lr)
        results[f"DiffDeuR {name}"] = out
        print(f"[Test 2] DiffDeuR [{name}] sigma_start={SIGMA_START}: PSNR {m.psnr(out, hf):.2f} dB "
              f"({time.time() - t0:.0f}s)")

    results["High-Field"] = hf
    fig, axes = plt.subplots(1, len(results), figsize=(4.5 * len(results), 5))
    for ax, (name, img) in zip(axes, results.items()):
        ax.imshow(img.detach().cpu().squeeze().numpy(), cmap='gray', vmin=0, vmax=1)
        ax.set_title(f"{name}\n{m.psnr(img, hf):.2f} dB")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("local_results/diagnose_inr.png", bbox_inches='tight')
    plt.close(fig)
    print("Saved local_results/diagnose_inr.png")
