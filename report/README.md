# Report materials - DiffDeuR on simulated low-field prostate MRI

All numbers are from simulated low-field data. The ProstateX T2 slices are degraded with the same operator that the reconstruction uses: 2x bilinear down/up-sampling, a Gaussian PSF (sigma 1), and additive noise (sigma 0.02).
The same operator in simulation and reconstruction is an "inverse crime", so results on real low-field scans may differ.

## Files

| File | Content | Data |
|---|---|---|
| `results_test.md` / `.csv` | Final table (mean ± std) + patient-level paired tests | Test: 100 slices, 25 patients, run once |
| `metrics_boxplot_test.png` | PSNR / SSIM / LPIPS per slice, all methods | Test |
| `tradeoff_test.png` | PSNR vs LPIPS: our three operating points form a front that dominates DPS and the original DiffDeuR | Test |
| `steps_validation.png` | What each change did, relative to the original DiffDeuR | Validation: 30 slices, 10 patients |
| `spectrum_analysis_val.png` / `.txt` | Where the error is, by spatial frequency | Validation: 8 slices |
| `texture_sweep_val.png` | Texture-injection sweep (sigma, alpha, high-pass vs full) | Validation: 8 slices |
| `qualitative_*.png` | Full slices + 96x96 zooms of the most detailed region | See the file name (val or test) |

Code: `make_report.py` (tables and charts) and `report_figures.py` (qualitative figures). Experiments: `evaluate.py`, `tune.py`, `compare_inr.py`, `check_prior.py`, `analyze_spectrum.py`, `texture_injection.py`.

## Protocol

- **Splits by patient.**
  - Diffusion prior: 311 training patients.
  - Validation: 10 held-out patients. All tuning was done here, including the 6 patients used in earlier exploration.
  - Test: 25 held-out patients, evaluated once at the end.
- **Same inputs for every method.** All methods see the same LF noise realisation and seeds, so comparisons are paired.

## What was tried (validation, relative to the original DiffDeuR: 28.50 dB / SSIM 0.808 / LPIPS 0.184)

| Step | Result | Kept? |
|---|---|---|
| Hyperparameter search (Optuna, 42 trials, 10 parameters) | Best +0.23 dB (8 slices), mostly from 2x more compute; LPIPS slightly worse | No - saturated |
| Posterior mean of 4 samples | +0.36 dB, but LPIPS worse (0.184 -> 0.220); helps DPS far more (+1.4 dB) | Only with the grid INR |
| Longer training of the diffusion prior | Tweedie PSNR at sigma <= 0.1 changes by <= 0.04 dB from epoch 50 to 80: already converged | No |
| INR representations (Fourier features, SIREN, multi-resolution grid) | Fourier s=2: +0.31 dB; grid: +0.17 dB, LPIPS -0.02, 2.7x faster | Grid |
| Grid INR + average of 3 samples (**Ours: fidelity**) | +0.53 dB, SSIM +0.010, LPIPS -0.009, same compute as the original | Yes |
| Spectral analysis | 57% of the error is above ~0.21 cyc/px, where the LF image carries no information. There DiffDeuR keeps only 25-40% of the HF energy, and its amplitude is already MSE-optimal for its coherence. | Explains the plateau |
| Texture injection above 0.2 cyc/px (**Ours: balanced / perceptual**) | LPIPS 0.184 -> 0.103 / 0.096; beats DPS on PSNR, SSIM and LPIPS at sigma 0.1 | Yes |

## Main findings

1. **Why tuning plateaued.** The original DiffDeuR already sets the *amount* of fine detail optimally for PSNR, given how much of it is correct. Hyperparameters, averaging and the INR only move along this amount, so PSNR gains are capped at a few tenths of a dB. A larger gain needs *more correct* detail, which means more information (a better prior or more measurements).
2. **The perception-distortion trade-off is real and measurable.** A smooth posterior mean wins PSNR; a sharp sample wins LPIPS. Our texture stage adds realistic detail only in the band the measurement cannot constrain, and with it one method spans the whole front.
3. **On the test set:**
   - *Ours: perceptual* beats DPS on all three metrics: +0.40 dB PSNR (25/25 patients), +0.017 SSIM (25/25), and LPIPS -0.008 (22/25, p = 1e-4).
   - *Ours: fidelity* beats the original DiffDeuR on all three: +0.52 dB, +0.008 SSIM, LPIPS -0.003.

## Limitations

- The texture added above ~0.2 cyc/px is a plausible guess from the prior, not information from the scan. It must not be read as diagnostic detail.
- The data is simulated, and the same operator is used in simulation and reconstruction. Real low-field data has a different, partly unknown degradation.
- 2D slices only. Neighbouring slices, a 2.5D prior, and a larger prior are the natural next steps for improving fidelity itself.
