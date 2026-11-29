import os
import torch
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
from tqdm import tqdm
import math

from diffdeur_physics import ForwardDegradation, LocalZeroShotDataset, split_by_patient, split_val_test
from diffdeur_inr import INR_MLP, get_coordinate_grid
from diffdeur_loss import diffdeur_total_loss, compute_ssim_loss
from diffdeur_score_model import load_score_model


def save_visuals(lf, pred, hf, path, titles=("Low-Field Input", "DiffDeuR Reconstruction", "High-Field Target")):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, img, title in zip(axes, (lf, pred, hf), titles):
        # fixed range so the panels are comparable (imshow otherwise auto-stretches contrast)
        ax.imshow(img.detach().cpu().squeeze().numpy(), cmap='gray', vmin=0, vmax=1)
        ax.set_title(title)
    for ax in axes: ax.axis("off")
    plt.tight_layout(pad=2.0)
    plt.savefig(path, bbox_inches='tight')
    plt.close(fig)


def psnr(a, b):
    return (10 * torch.log10(1.0 / F.mse_loss(a, b))).item()


def run_diffdeur(y_lf, score_model, inr_model, forward_model, sigmas, device, inr_inner_iters=5, lambda_base=0.1,
                 lambda_max=50.0, warmup_iters=300, debug_steps=(), hf_ref=None, sigma_start=None, lr=1e-3,
                 mc_weighting="paper", noise_std=0.02, xi=0.5, mu=0.05, inr_lr_schedule="constant",
                 inr_lr_min=0.1):
    """inr_lr_schedule: how the INR learning rate changes over the reverse steps (warm-up always uses lr).
       'constant' = lr throughout (original); 'sigma' = lr * sigma_t / sigma_T, floored at inr_lr_min * lr;
       'cosine' = cosine decay from lr to inr_lr_min * lr over the steps."""
    H, W = y_lf.shape[-2:]
    coords = get_coordinate_grid(H, W, device)

    if sigma_start is None:
        # Algorithm 1: start from pure noise x_T ~ N(0, sigma_T^2 I)
        x_t = (torch.randn_like(y_lf) * sigmas[-1]).to(device)
    else:
        # Start from the LF image noised to sigma_start (SDEdit/CCDF-style): skips the high-sigma
        # steps where the score model's Tweedie estimate is still mostly noise
        sigmas = sigmas[sigmas <= sigma_start]
        x_t = y_lf + torch.randn_like(y_lf) * sigmas[-1]
    sigma_T_sq = sigmas[-1] ** 2
    optimizer = optim.Adam(inr_model.parameters(), lr=lr)

    # Warm start: fit the INR to the LF image so sampling doesn't start from a random INR
    inr_model.train()
    for _ in range(warmup_iters):
        optimizer.zero_grad()
        F.mse_loss(inr_model(coords).view(1, 1, H, W), y_lf).backward()
        optimizer.step()

    progress_bar = tqdm(reversed(range(len(sigmas))), total=len(sigmas))

    for t in progress_bar:
        sigma_t = sigmas[t].unsqueeze(0)
        sigma_t_prev = sigmas[t - 1] if t > 0 else torch.tensor(0.0).to(device)

        # 1. Data-prior sub-problem (Diffusion Tweedie Formula)
        score_model.eval()
        with torch.no_grad():
            score = score_model(x_t, sigma_t)
            x_0_t = x_t + (sigma_t ** 2) * score

        # 2. Data-fidelity sub-problem (INR Optimization)
        # Capped: uncapped it reaches 1000 at sigma_min, and PC is the only term constraining
        # the null space of A (e.g. checkerboard patterns erased by the 2x downsampling)
        if mc_weighting == "paper":
            # Eq. 8: MC weight grows as sigma_t shrinks
            lambda_t = torch.clamp(lambda_base * (sigma_T_sq / (sigma_t ** 2 + 1e-8)), max=lambda_max)
        else:
            # DiffPIR [30]: prior weight rho_t = lambda * sigma_n^2 / sigma_t^2, i.e. MC weight 1 / rho_t
            # shrinks as sigma_t shrinks, so late steps trust the (accurate) Tweedie prior instead of
            # deconvolving the measurement noise
            lambda_t = torch.clamp(sigma_t ** 2 / (lambda_base * noise_std ** 2), max=lambda_max)
        inr_model.train()

        # INR learning-rate schedule over the reverse process (large early, small for the late fine-detail steps)
        if inr_lr_schedule == "sigma":
            lr_t = lr * max(inr_lr_min, (sigma_t / sigmas[-1]).item())
        elif inr_lr_schedule == "cosine":
            progress = (len(sigmas) - 1 - t) / max(1, len(sigmas) - 1)  # 0 at the first step, 1 at the last
            lr_t = lr * (inr_lr_min + (1 - inr_lr_min) * 0.5 * (1 + math.cos(math.pi * progress)))
        else:
            lr_t = lr
        for group in optimizer.param_groups:
            group["lr"] = lr_t

        for _ in range(inr_inner_iters):
            optimizer.zero_grad()
            inr_pred = inr_model(coords).view(1, 1, H, W)
            loss = diffdeur_total_loss(inr_pred, x_0_t, y_lf, forward_model, lambda_t, mu=mu)
            loss.backward()
            optimizer.step()

        inr_model.eval()
        with torch.no_grad():
            x_0_t_hat = inr_model(coords).view(1, 1, H, W)

        if t in debug_steps:
            save_visuals(x_0_t, x_0_t_hat, hf_ref if hf_ref is not None else y_lf,
                         f"local_results/debug_t{t:04d}.png",
                         titles=(f"Diffusion prior x0|t (t={t})", "INR output", "High-Field Target"))
            if hf_ref is not None:
                tqdm.write(f"t={t} sigma={sigma_t.item():.3f} | PSNR prior {psnr(x_0_t.clamp(0, 1), hf_ref):.2f} "
                           f"| PSNR INR {psnr(x_0_t_hat, hf_ref):.2f}")

        # 3. Add noise for next reverse step
        if t > 0:
            noise = torch.randn_like(x_0_t_hat)
            x_t = x_0_t_hat + sigma_t_prev * (
                        math.sqrt(xi) * noise + math.sqrt(1 - xi) * ((x_t - x_0_t_hat) / (sigma_t + 1e-8)))

        progress_bar.set_postfix({"INR_Loss": f"{loss.item():.4f}"})

    return x_0_t_hat


CHECKPOINT = "weights_v2/score_latest.pth"
DATA_DIR = "ready_data"
NUM_STEPS = 1000
SAMPLING_SIGMA_MIN = 0.01


def load_experiment(device, checkpoint=CHECKPOINT, num_steps=NUM_STEPS, split="test"):
    """Shared setup: forward model, EMA score model, held-out dataset and the sigma schedule.

    split: 'val' (10 held-out patients, for tuning), 'test' (the other 25, evaluate once at the end)
    or 'all_heldout' (all 35, as used for the results before the val/test split)."""
    forward_op = ForwardDegradation(downsample_factor=2).to(device)
    score_net, config = load_score_model(checkpoint, device)
    _, heldout_files = split_by_patient(DATA_DIR)  # patients never seen by the diffusion model
    val_files, test_files = split_val_test(heldout_files)
    files = {"val": val_files, "test": test_files, "all_heldout": heldout_files}[split]
    dataset = LocalZeroShotDataset(DATA_DIR, forward_op, files=files)
    sigmas = torch.exp(torch.linspace(math.log(SAMPLING_SIGMA_MIN), math.log(config["sigma_max"]),
                                      num_steps)).to(device)
    return forward_op, score_net, dataset, sigmas


# Tuned DiffDeuR settings, shared by main_diffdeur.py and evaluate.py.
# Deviations from the paper, chosen by compare_sigma_start.py / compare_mc_weighting.py:
# - DiffPIR's MC weighting: the paper's growing MC weight amplifies the measurement noise
#   (21.7 dB vs 28.8 dB with the full schedule, epoch-75 score model)
# - start from the noised LF image at sigma=0.1 (29.4 dB). sigma_start=None runs the paper's
#   full schedule from pure noise and also works (28.8 dB), just slightly lower.
INR_NUM_FREQS = 7  # f7 + lambda 8 vs f6 + lambda 4 (eval_f7_lam8 vs eval_quick): better SSIM on 5/5 slices
DIFFDEUR_SETTINGS = dict(
    inr_inner_iters=10,  # not specified in the paper; tuned
    sigma_start=0.1,
    mc_weighting="diffpir",
    lambda_base=5.0,
    lambda_max=50.0,
    lr=1e-3,
    warmup_iters=300,
    xi=0.5,  # Eq. 6: fraction of fresh noise when re-noising x0|t
    mu=0.05,  # Eq. 9: SSIM weight in the MC term
    inr_lr_schedule="constant",  # INR lr over the reverse steps: constant / sigma / cosine
    inr_lr_min=0.1,  # final lr as a fraction of lr (sigma / cosine schedules)
)


def test_slice_indices(dataset, num_slices):
    """Evenly spaced slices over the held-out set (spread across all test patients)."""
    step = max(1, len(dataset) // num_slices)
    return list(range(0, len(dataset), step))[:num_slices]


def ssim(a, b):
    return 1.0 - compute_ssim_loss(a, b).item()


if __name__ == "__main__":
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running Full DiffDeuR on: {DEVICE}")
    os.makedirs("local_results", exist_ok=True)
    torch.manual_seed(0)

    forward_op, score_net, dataset, sigmas = load_experiment(DEVICE, split="val")

    # Evaluate on several held-out slices (one slice is too noisy a measure)
    NUM_TEST_SLICES = 5
    test_indices = test_slice_indices(dataset, NUM_TEST_SLICES)
    lf_scores, out_scores = [], []

    for n, idx in enumerate(test_indices):
        lf_tensor, hf_tensor = dataset[idx]
        lf_batch = lf_tensor.unsqueeze(0).to(DEVICE)
        hf_batch = hf_tensor.unsqueeze(0).to(DEVICE)
        print(f"\n[{n + 1}/{len(test_indices)}] {dataset.files[idx]}")

        final_reconstruction = run_diffdeur(
            y_lf=lf_batch,
            score_model=score_net,
            inr_model=INR_MLP(num_freqs=INR_NUM_FREQS).to(DEVICE),
            forward_model=forward_op,
            sigmas=sigmas,
            device=DEVICE,
            debug_steps=(200, 100, 0) if n == 0 else (),
            hf_ref=hf_batch,
            **DIFFDEUR_SETTINGS,
        )

        lf_scores.append((psnr(lf_batch, hf_batch), ssim(lf_batch, hf_batch)))
        out_scores.append((psnr(final_reconstruction, hf_batch), ssim(final_reconstruction, hf_batch)))
        print(f"LF input: {lf_scores[-1][0]:.2f} dB / SSIM {lf_scores[-1][1]:.4f} | "
              f"DiffDeuR: {out_scores[-1][0]:.2f} dB / SSIM {out_scores[-1][1]:.4f}")
        save_visuals(lf_batch, final_reconstruction, hf_batch, f"local_results/diffdeur_output11_{n}.png")

    mean = lambda xs, k: sum(x[k] for x in xs) / len(xs)
    print(f"\nMean over {len(test_indices)} held-out slices | "
          f"LF input: {mean(lf_scores, 0):.2f} dB / SSIM {mean(lf_scores, 1):.4f} | "
          f"DiffDeuR: {mean(out_scores, 0):.2f} dB / SSIM {mean(out_scores, 1):.4f}")
    print("Execution complete. Check 'local_results/diffdeur_output_*.png'")
    print("For a full evaluation with baselines and mean +- std, run evaluate.py")
