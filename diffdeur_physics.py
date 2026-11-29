import os
import random
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset


class ForwardDegradation(nn.Module):
    """
    Physical degradation model simulating Low-Field MRI.
    Includes Downsampling (L_k), Gaussian Blur (PSF), and Additive Noise (n).
    """

    def __init__(self, downsample_factor=2, kernel_size=5, blur_sigma=1.0, noise_std=0.02):
        super().__init__()
        self.k = downsample_factor
        self.kernel_size = kernel_size
        self.blur_sigma = [blur_sigma, blur_sigma]
        self.noise_std = noise_std

    def forward(self, x_hf, add_noise=True):
        # L_k: Linear Downsampling
        x_down = F.interpolate(x_hf, scale_factor=1.0 / self.k, mode='bilinear', align_corners=False)
        x_up = F.interpolate(x_down, size=x_hf.shape[-2:], mode='bilinear', align_corners=False)

        # PSF: Gaussian Blurring
        x_blurred = TF.gaussian_blur(x_up, kernel_size=self.kernel_size, sigma=self.blur_sigma)

        # A(x) = PSF(L_k(x)) is deterministic; noise n is only used to simulate the LF data (Eq. 2)
        if not add_noise:
            return x_blurred

        # Additive Gaussian Noise
        noise = torch.randn_like(x_blurred) * self.noise_std
        x_lf = x_blurred + noise

        return torch.clamp(x_lf, 0.0, 1.0)


def split_by_patient(data_dir, test_fraction=0.1, seed=0):
    """Deterministic train/test split by patient ID (e.g. 'ProstateX-0032'), so no test patient's
    slices are seen by the diffusion model during training. Returns (train_files, test_files)."""
    files = sorted(f for f in os.listdir(data_dir) if f.endswith('.npy'))
    patients = sorted({f.split('_')[0] for f in files})
    random.Random(seed).shuffle(patients)
    test_patients = set(patients[:max(1, round(len(patients) * test_fraction))])
    train_files = [f for f in files if f.split('_')[0] not in test_patients]
    test_files = [f for f in files if f.split('_')[0] in test_patients]
    return train_files, test_files


# Held-out patients already used to tune DiffDeuR before the val/test split (eval_quick, eval_f7*, eval_lam8,
# eval_paper_schedule and the diagnose/compare scripts). They go to validation so the test set stays untouched.
TUNED_PATIENTS = ("ProstateX-0001", "ProstateX-0065", "ProstateX-0151", "ProstateX-0184", "ProstateX-0195",
                  "ProstateX-0263")


def split_val_test(test_files, num_val_patients=10, seed=1, force_val=TUNED_PATIENTS):
    """Splits the held-out patients (never seen by the diffusion model) into a validation set for
    hyperparameter tuning and a final test set that is only evaluated once. Returns (val_files, test_files).
    The train split above is left unchanged, so the trained score model stays valid."""
    patients = sorted({f.split('_')[0] for f in test_files})
    forced = [p for p in patients if p in force_val]
    rest = [p for p in patients if p not in force_val]
    random.Random(seed).shuffle(rest)
    val_patients = set(forced + rest[:max(0, num_val_patients - len(forced))])
    val = [f for f in test_files if f.split('_')[0] in val_patients]
    test = [f for f in test_files if f.split('_')[0] not in val_patients]
    return val, test


class LocalZeroShotDataset(Dataset):
    """Loads local .npy high-field files and degrades them for Zero-Shot testing."""

    def __init__(self, data_dir, degradation_model, files=None):
        self.data_dir = data_dir
        self.files = files if files is not None else sorted(f for f in os.listdir(data_dir) if f.endswith('.npy'))
        self.degradation_model = degradation_model

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        hf_array = np.load(os.path.join(self.data_dir, self.files[idx]))
        hf_tensor = torch.from_numpy(hf_array).unsqueeze(0)
        hf_tensor = F.interpolate(hf_tensor.unsqueeze(0), size=(256, 256), mode='bilinear',
                                  align_corners=False).squeeze(0)

        lf_tensor = self.degradation_model(hf_tensor.unsqueeze(0)).squeeze(0)
        return lf_tensor, hf_tensor