# Final results - test set (100 slices, 25 held-out patients)

Simulated low-field data (2x downsampling + Gaussian PSF + noise sigma 0.02) from ProstateX T2 slices. Mean ± std over slices; **bold** = best. PSNR / SSIM: higher is better; LPIPS: lower is better.

| Method | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|
| Low-field input | 25.78 ± 0.99 | 0.6867 ± 0.0197 | 0.3457 ± 0.0399 |
| Bicubic+BM3D | 26.25 ± 1.14 | 0.7512 ± 0.0259 | 0.3204 ± 0.0273 |
| DPS | 27.30 ± 0.83 | 0.7523 ± 0.0175 | 0.1069 ± 0.0191 |
| DiffDeuR (original) | 28.75 ± 0.98 | 0.8109 ± 0.0185 | 0.1826 ± 0.0199 |
| Ours: fidelity | **29.27** ± 0.89 | **0.8192** ± 0.0187 | 0.1795 ± 0.0258 |
| Ours: balanced | 28.40 ± 0.86 | 0.7899 ± 0.0190 | 0.1071 ± 0.0212 |
| Ours: perceptual | 27.70 ± 0.86 | 0.7689 ± 0.0194 | **0.0986** ± 0.0191 |

Our settings:
- **Ours: fidelity**: multi-resolution grid INR, posterior mean of 3 samples
- **Ours: balanced**: fidelity + texture injection above 0.2 cyc/px, sigma 0.05, alpha 1
- **Ours: perceptual**: fidelity + texture injection above 0.2 cyc/px, sigma 0.1, alpha 1

## Paired comparisons (patient level)

Δ = mean difference over slices. 'Better' = number of patients whose mean improved. p = Wilcoxon signed-rank test on the per-patient means.

| Comparison | Δ PSNR | Δ SSIM | Δ LPIPS |
|---|---|---|---|
| Ours: fidelity vs DiffDeuR (original) | +0.52 (better 25/25, p=6e-08) | +0.0083 (better 24/25, p=4e-07) | -0.0031 (better 19/25, p=2e-02) |
| Ours: perceptual vs DiffDeuR (original) | -1.05 (better 0/25, p=6e-08) | -0.0419 (better 0/25, p=6e-08) | -0.0840 (better 25/25, p=6e-08) |
| Ours: fidelity vs DPS | +1.97 (better 25/25, p=6e-08) | +0.0669 (better 25/25, p=6e-08) | +0.0726 (better 0/25, p=6e-08) |
| Ours: balanced vs DPS | +1.09 (better 25/25, p=6e-08) | +0.0376 (better 25/25, p=6e-08) | +0.0002 (better 13/25, p=7e-01) |
| Ours: perceptual vs DPS | +0.40 (better 25/25, p=6e-08) | +0.0167 (better 25/25, p=6e-08) | -0.0083 (better 22/25, p=1e-04) |
| DiffDeuR (original) vs DPS | +1.45 (better 25/25, p=6e-08) | +0.0586 (better 25/25, p=6e-08) | +0.0757 (better 0/25, p=6e-08) |
