# Gaussian Splatting experiments

Direction A: replace the INR in DiffDeuR with a 2D Gaussian-splatting image representation (zero-shot).
Direction B: supervised network that predicts the HF Gaussian representation from LF (or from the LF Gaussians).

Baseline to beat (val, 30 slices, same slices and seeds): Grid INR + cosine lr,
K=1: 28.91 dB / SSIM 0.814 / LPIPS 0.167; K=3: 29.13 dB / 0.820 / 0.174.

Step 1: representation capacity of 2D GS on HF and LF slices vs Grid and PE (no diffusion).
