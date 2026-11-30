# Direction A: Gaussian splatting as the INR inside DiffDeuR (closed, negative result)

The question: does a 2D Gaussian-splatting image representation, replacing the INR (MultiResGrid) in
DiffDeuR's data-fidelity step, improve the zero-shot reconstruction?

- `gaussian_image.py`: GaussianImage, a sum of anisotropic 2D Gaussians with local rendering. Also
  MultiScaleGaussianImage and GridPlusGaussians. It has the same `forward(coords)` interface as the INRs
  (`build_inr("gs")`, `evaluate.py --inr gs`).
- `fit_capacity.py` (step 1, `local_results/gs_capacity`): plain fits with no diffusion. With 16k Gaussians,
  GS represents HF better than Grid128 (50.2 vs 43.0 dB) but also fits the LF noise faster.
  Anisotropic Gaussians beat isotropic ones by 4 dB.
- `compare_gs.py` (step 2, `local_results/compare_gs` and `compare_gs_r2`): runs inside DiffDeuR with K=1 and
  the cosine lr. 12 variants were tested: number of Gaussians, lr, init from LF, fixed positions,
  coarse-to-fine multi-scale, and Grid + GS residual. **Every variant lost to Grid128 on 8/8 slices, by
  -0.15 to -0.89 dB.** Variants with more capacity gave somewhat better LPIPS but lower PSNR.

Conclusion: the representation is not the bottleneck. This agrees with the spectral analysis: Grid is within
~0.06 dB of the ceiling set by the information in the measurement, so extra capacity only adds detail that
the measurement does not support. GS is next used as the space of the *prior* instead (`gs_prior/`,
trained on HF only, still zero-shot at test time).
