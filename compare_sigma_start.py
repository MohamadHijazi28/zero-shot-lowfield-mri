"""Compare DiffDeuR runs that start sampling at different sigmas on one slice."""
import os
import math
import time
import torch
import matplotlib.pyplot as plt

import main_diffdeur as m
from diffdeur_inr import INR_MLP

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_STEPS = 1000
SLICE_IDX = 0
# (name, sigma_start, mc_weighting, lambda_base). sigma_start=None = paper's Algorithm 1 (pure noise at sigma_max)
CONFIGS = [
    ("start sigma=1.0", 1.0, "diffpir", 4.0),
    ("start sigma=0.3", 0.3, "diffpir", 4.0),
    ("start sigma=0.1", 0.1, "diffpir", 4.0),
    ("full schedule", None, "diffpir", 4.0),
    ("full schedule, paper weighting", None, "paper", 0.1),
]

if __name__ == "__main__":
    print(f"Running on: {DEVICE}")
    torch.manual_seed(0)
    os.makedirs("local_results", exist_ok=True)

    forward_op, score_net, dataset, sigmas = m.load_experiment(DEVICE, num_steps=NUM_STEPS, split="val")
    print(f"Slice: {dataset.files[SLICE_IDX]}")
    lf_tensor, hf_tensor = dataset[SLICE_IDX]
    lf_batch, hf_batch = lf_tensor.unsqueeze(0).to(DEVICE), hf_tensor.unsqueeze(0).to(DEVICE)


    results = [("Low-Field", lf_batch)]
    for name, s0, weighting, lam in CONFIGS:
        torch.manual_seed(0)
        t0 = time.time()
        out = m.run_diffdeur(lf_batch, score_net, INR_MLP().to(DEVICE), forward_op, sigmas, DEVICE,
                             inr_inner_iters=10, sigma_start=s0, mc_weighting=weighting, lambda_base=lam)
        results.append((name, out))
        print(f"{name}: PSNR {m.psnr(out, hf_batch):.2f} dB ({time.time() - t0:.0f}s)")
    results.append(("High-Field", hf_batch))

    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 5))
    for ax, (name, img) in zip(axes, results):
        ax.imshow(img.detach().cpu().squeeze().numpy(), cmap='gray', vmin=0, vmax=1)
        ax.set_title(f"{name}\n{m.psnr(img, hf_batch):.2f} dB")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("local_results/compare_sigma_start.png", bbox_inches='tight')
    plt.close(fig)
    print("Saved local_results/compare_sigma_start.png")
