"""Quality of the diffusion prior per checkpoint: Tweedie denoising PSNR (EMA weights) on the val patients.

DiffDeuR (sigma_start=0.1) only uses the score model for sigma <= ~0.1, so those columns matter most.
If the PSNR is still rising between the last snapshots, training longer should improve DiffDeuR directly.

    python check_prior.py                      # all checkpoints in weights_v2/
    python check_prior.py --dir weights_v2 --num_slices 64
"""
import os
import argparse
import torch

import main_diffdeur as m
from diffdeur_physics import split_by_patient, split_val_test
from diffdeur_score_model import load_score_model
from train_diffusion_prostate import HFProstateDataset, validate

SIGMAS = (0.01, 0.02, 0.05, 0.1, 0.5)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="weights_v2")
    parser.add_argument("--num_slices", type=int, default=64)
    args = parser.parse_args()
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    _, heldout = split_by_patient(m.DATA_DIR)
    val_files, _ = split_val_test(heldout)
    val_files = val_files[::max(1, len(val_files) // args.num_slices)][:args.num_slices]
    dataset = HFProstateDataset(m.DATA_DIR, val_files)
    val_batch = torch.stack([dataset[i] for i in range(len(dataset))]).to(DEVICE)

    paths = [os.path.join(args.dir, f) for f in os.listdir(args.dir) if f.endswith(".pth")]
    rows = []
    for path in paths:
        epoch = torch.load(path, map_location="cpu", weights_only=False)["epoch"]
        model, _ = load_score_model(path, DEVICE)
        psnrs = []
        for i in range(0, len(val_batch), 16):  # chunks of 16 to bound GPU memory
            psnrs.append(validate(model, val_batch[i:i + 16], sigmas=SIGMAS))
        mean = {s: sum(p[s] for p in psnrs) / len(psnrs) for s in SIGMAS}
        rows.append((epoch, os.path.basename(path), mean))
        del model
        torch.cuda.empty_cache()

    print(f"Tweedie PSNR (dB), EMA weights, {len(val_batch)} val slices")
    print(f"{'epoch':>5}  {'file':<22}" + "".join(f"  s={s:<5}" for s in SIGMAS))
    for epoch, name, mean in sorted(rows):
        print(f"{epoch:>5}  {name:<22}" + "".join(f"  {mean[s]:7.2f}" for s in SIGMAS))
