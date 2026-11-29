import os
import copy
import math
import time
import argparse
import torch
import numpy as np
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from diffdeur_physics import split_by_patient, split_val_test
from diffdeur_score_model import ScoreUNet, SIGMA_MIN, SIGMA_MAX, SIGMA_DATA, DATA_MEAN


# ==========================================
# 1. Dataset for High-Field Images Only
# ==========================================
class HFProstateDataset(Dataset):
    """Loads only the high-quality 3T Prostate MRI images for diffusion training."""

    def __init__(self, data_dir, files, augment=False):
        self.data_dir = data_dir
        self.files = files
        self.augment = augment

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        hf_array = np.load(os.path.join(self.data_dir, self.files[idx]))
        hf_tensor = torch.from_numpy(hf_array).float().unsqueeze(0)  # [1, H, W]
        # Resize to standard 256x256
        hf_tensor = F.interpolate(hf_tensor.unsqueeze(0), size=(256, 256), mode='bilinear',
                                  align_corners=False).squeeze(0)
        if self.augment and torch.rand(1).item() < 0.5:
            hf_tensor = torch.flip(hf_tensor, dims=[-1])  # left-right flip (pelvis is ~symmetric)
        return hf_tensor


# ==========================================
# 2. Denoising Score Matching Loss (EDM)
# ==========================================
EDM_P_MEAN, EDM_P_STD = -1.2, 1.2  # EDM default: median sigma 0.30, only ~18% of samples at sigma <= 0.1


def denoising_score_matching_loss(model, x_clean, p_mean=EDM_P_MEAN, p_std=EDM_P_STD, mix_frac=0.0):
    """
    Denoising score matching with EDM noise sampling and weighting (Karras et al. 2022).
    sigma ~ LogNormal(p_mean, p_std) covers ~0.01 - 3 most of the time, with tails up to sigma_max.
    Equivalent to || sigma * score + z ||^2 with a per-sigma weight that balances all noise levels.

    mix_frac: fraction of the batch drawn from the default EDM distribution instead of (p_mean, p_std), so a
    fine-tune that focuses on a narrow sigma range does not forget the others.
    """
    n = x_clean.shape[0]
    use_default = torch.rand(n, device=x_clean.device) < mix_frac
    mean = torch.where(use_default, torch.full((n,), EDM_P_MEAN, device=x_clean.device),
                       torch.full((n,), p_mean, device=x_clean.device))
    std = torch.where(use_default, torch.full((n,), EDM_P_STD, device=x_clean.device),
                      torch.full((n,), p_std, device=x_clean.device))
    sigmas = torch.exp(torch.randn(n, device=x_clean.device) * std + mean)
    sigmas = sigmas.clamp(SIGMA_MIN, SIGMA_MAX)
    s = sigmas.view(-1, 1, 1, 1)
    x_noisy = x_clean + s * torch.randn_like(x_clean)

    denoised = model.denoise(x_noisy, sigmas)
    weight = (s ** 2 + model.sigma_data ** 2) / (s * model.sigma_data) ** 2
    return (weight * (denoised - x_clean) ** 2).mean()


# ==========================================
# 3. Validation: Tweedie denoising PSNR on held-out patients
# ==========================================
@torch.no_grad()
def validate(model, val_batch, sigmas=(0.02, 0.1, 0.5, 2.0, 10.0)):
    model.eval()
    gen = torch.Generator(device=val_batch.device).manual_seed(0)  # same noise every time -> comparable
    out = {}
    for sigma in sigmas:
        noise = torch.randn(val_batch.shape, generator=gen, device=val_batch.device)
        x0 = model.denoise(val_batch + sigma * noise, torch.full((val_batch.shape[0],), sigma, device=val_batch.device))
        mse = F.mse_loss(x0.clamp(0, 1), val_batch, reduction='none').mean(dim=(1, 2, 3))
        out[sigma] = (10 * torch.log10(1.0 / mse)).mean().item()
    return out


# ==========================================
# 4. Main Training Loop
# ==========================================
def train_diffusion(data_dir, out_dir="weights_v2", epochs=300, batch_size=16, lr=2e-4, ema_decay=0.999,
                    warmup_steps=1000, num_workers=8, device="cuda", resume=True, save_every=25, val_every=5,
                    p_mean=EDM_P_MEAN, p_std=EDM_P_STD, mix_frac=0.0, init_from=None, lr_schedule="constant",
                    val_sigmas=(0.02, 0.1, 0.5, 2.0, 10.0)):
    print(f"Initializing Prostate Diffusion Training on {device}...")
    os.makedirs(out_dir, exist_ok=True)

    # Hold out test patients: they are only used for DiffDeuR evaluation, never for training.
    # Monitoring uses the validation patients only, so choosing a checkpoint never looks at the test patients.
    train_files, heldout_files = split_by_patient(data_dir)
    val_files, test_files = split_val_test(heldout_files)
    print(f"Train slices: {len(train_files)} | Held-out slices: {len(heldout_files)} (val {len(val_files)})")
    with open(os.path.join(out_dir, "test_files.txt"), "w") as f:
        f.write("\n".join(heldout_files))

    dataset = HFProstateDataset(data_dir, train_files, augment=True)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                            pin_memory=True, drop_last=True, persistent_workers=num_workers > 0)
    val_dataset = HFProstateDataset(data_dir, val_files[::max(1, len(val_files) // 64)])
    val_batch = torch.stack([val_dataset[i] for i in range(len(val_dataset))]).to(device)

    model_config = dict(base_ch=64, ch_mults=(1, 2, 2, 4), num_res_blocks=2, attn_resolutions=(32,),
                        img_size=256, dropout=0.1, data_mean=DATA_MEAN, sigma_data=SIGMA_DATA)
    init = None
    if init_from:
        init = torch.load(init_from, map_location=device)
        model_config = init["config"]["model"]  # the fine-tuned model must have the same architecture
    config = {"model": model_config, "sigma_min": SIGMA_MIN, "sigma_max": SIGMA_MAX,
              "sigma_sampling": {"p_mean": p_mean, "p_std": p_std, "mix_frac": mix_frac},
              "init_from": init_from}

    model = ScoreUNet(**model_config).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    total_steps = epochs * len(dataloader)

    def lr_lambda(step):
        warm = min(1.0, (step + 1) / warmup_steps)
        if lr_schedule == "cosine":  # decays to 0 at the last step
            return warm * 0.5 * (1 + math.cos(math.pi * min(step, total_steps) / total_steps))
        return warm

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    print(f"sigma ~ LogNormal({p_mean}, {p_std}), {mix_frac:.0%} from the default EDM distribution | "
          f"lr {lr} ({lr_schedule}) | EMA {ema_decay}")

    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    start_epoch, step = 1, 0
    latest_path = os.path.join(out_dir, "score_latest.pth")

    # ==========================================
    # Resume from the latest checkpoint
    # ==========================================
    if resume and os.path.exists(latest_path):
        print(f"Loading checkpoint '{latest_path}'...")
        checkpoint = torch.load(latest_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        ema.load_state_dict(checkpoint['ema_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch, step = checkpoint['epoch'] + 1, checkpoint['step']
        print(f"Successfully resumed. Starting from epoch {start_epoch}")
    elif init is not None:
        # Fine-tune: start from the weights (raw and EMA) of another run, with a fresh optimizer and schedule
        model.load_state_dict(init['model_state_dict'])
        ema.load_state_dict(init['ema_state_dict'])
        print(f"Initialised from '{init_from}' (epoch {init['epoch']}); optimizer and lr schedule start fresh")
        del init

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        epoch_loss, t0 = 0.0, time.time()

        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}/{epochs}")
        for x_clean in progress_bar:
            x_clean = x_clean.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss = denoising_score_matching_loss(model, x_clean, p_mean, p_std, mix_frac)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            step += 1

            # EMA of the weights: much smoother samples than the raw weights
            with torch.no_grad():
                for p_ema, p in zip(ema.parameters(), model.parameters()):
                    p_ema.lerp_(p, 1 - ema_decay)

            epoch_loss += loss.item()
            progress_bar.set_postfix({"Loss": f"{loss.item():.4f}"})

        print(f"Epoch {epoch} | Average Loss: {epoch_loss / len(dataloader):.4f} | {time.time() - t0:.0f}s")

        if epoch % val_every == 0 or epoch == epochs:
            psnrs = validate(ema, val_batch, val_sigmas)
            print("  Val Tweedie PSNR (EMA, val patients): " +
                  " | ".join(f"sigma={s}: {p:.2f}dB" for s, p in psnrs.items()))

        # ==========================================
        # Save full checkpoint (latest every epoch, plus snapshots)
        # ==========================================
        checkpoint = {
            'epoch': epoch,
            'step': step,
            'config': config,
            'model_state_dict': model.state_dict(),
            'ema_state_dict': ema.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
        }
        torch.save(checkpoint, latest_path + ".tmp")
        os.replace(latest_path + ".tmp", latest_path)
        if epoch % save_every == 0 or epoch == epochs:
            snapshot = os.path.join(out_dir, f"score_epoch_{epoch}.pth")
            torch.save(checkpoint, snapshot)
            print(f"Full checkpoint saved: {snapshot}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="ready_data")
    parser.add_argument("--out_dir", default="weights_v2")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--num_workers", type=int, default=8)
    # Fine-tuning (defaults reproduce the original training)
    parser.add_argument("--init_from", default=None,
                        help="start from this checkpoint's weights with a fresh optimizer (fine-tune)")
    parser.add_argument("--p_mean", type=float, default=EDM_P_MEAN, help="log-sigma mean of the noise sampling")
    parser.add_argument("--p_std", type=float, default=EDM_P_STD, help="log-sigma std of the noise sampling")
    parser.add_argument("--mix_frac", type=float, default=0.0,
                        help="fraction of samples drawn from the default EDM distribution instead")
    parser.add_argument("--lr_schedule", default="constant", choices=["constant", "cosine"])
    parser.add_argument("--ema_decay", type=float, default=0.999)
    parser.add_argument("--warmup_steps", type=int, default=1000)
    parser.add_argument("--save_every", type=int, default=25)
    parser.add_argument("--val_every", type=int, default=5)
    parser.add_argument("--val_sigmas", default="0.02,0.1,0.5,2.0,10.0")
    args = parser.parse_args()

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    train_diffusion(args.data_dir, out_dir=args.out_dir, epochs=args.epochs, batch_size=args.batch_size,
                    lr=args.lr, num_workers=args.num_workers, device=DEVICE, ema_decay=args.ema_decay,
                    warmup_steps=args.warmup_steps, save_every=args.save_every, val_every=args.val_every,
                    p_mean=args.p_mean, p_std=args.p_std, mix_frac=args.mix_frac, init_from=args.init_from,
                    lr_schedule=args.lr_schedule, val_sigmas=[float(s) for s in args.val_sigmas.split(",")])
