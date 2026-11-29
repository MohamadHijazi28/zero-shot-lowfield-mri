"""Where is each reconstruction far from HF? Frequency analysis on val slices.

Two steps:
    python analyze_spectrum.py --generate      # on the GPU pod: runs the methods, saves outputs.npz (~15 min)
    python analyze_spectrum.py --analyze       # anywhere (CPU is fine): spectra, figure and table

For each method, as a function of spatial frequency (cycles/pixel, 0.5 = HF Nyquist):
  1. Energy ratio  P_method / P_HF: < 1 = detail missing (smooth), > 1 = extra energy (noise / texture).
  2. Coherence with HF (real part of the normalised cross-spectrum): 1 = the detail is the right detail;
     ~0 = detail with the right amount of energy but in the wrong place (hallucinated texture).
  3. Error spectrum: where the MSE (= 10^(-PSNR/10)) is, by band. By Parseval the bands add up to the MSE.
The measurement A(HF) gives the information limit: above the frequency where its signal drops below the noise
floor, the LF image carries no information and any detail there comes from the prior.
"""
import os
import argparse
import numpy as np

OUT_DIR = "local_results/spectrum"
NPZ = f"{OUT_DIR}/outputs.npz"
BANDS = [("low  0-0.125", 0.0, 0.125), ("mid  0.125-0.25", 0.125, 0.25), ("high 0.25-0.5+", 0.25, 1.0)]
LF_NYQUIST = 0.25  # 2x downsampling


def generate(num_slices, grid_samples):
    import torch
    import main_diffdeur as m
    from diffdeur_inr import build_inr, INR_DEFAULT_LR
    from diffdeur_baselines import run_dps

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    forward_op, score_net, dataset, sigmas = m.load_experiment(DEVICE, split="val")
    indices = m.test_slice_indices(dataset, num_slices)
    out = {k: [] for k in ["hf", "lf", "a_hf", "dps", "pe"] + [f"grid_s{k}" for k in range(grid_samples)]}
    files = []
    for n, idx in enumerate(indices):
        torch.manual_seed(n)  # same LF noise and seeds as evaluate.py, so the numbers match
        lf, hf = dataset[idx]
        lf, hf = lf.unsqueeze(0).to(DEVICE), hf.unsqueeze(0).to(DEVICE)
        files.append(dataset.files[idx])
        print(f"[{n + 1}/{len(indices)}] {files[-1]}")
        res = {"hf": hf, "lf": lf, "a_hf": forward_op(hf, add_noise=False)}
        torch.manual_seed(1000 + n)
        res["dps"] = run_dps(lf, score_net, forward_op, sigmas)
        torch.manual_seed(1000 + n)
        res["pe"] = m.run_diffdeur(lf, score_net, build_inr("pe", m.INR_NUM_FREQS).to(DEVICE), forward_op, sigmas,
                                   DEVICE, **m.DIFFDEUR_SETTINGS)
        for k in range(grid_samples):
            torch.manual_seed(1000 + n + 100000 * k)
            res[f"grid_s{k}"] = m.run_diffdeur(lf, score_net, build_inr("grid").to(DEVICE), forward_op, sigmas,
                                               DEVICE, **dict(m.DIFFDEUR_SETTINGS, lr=INR_DEFAULT_LR["grid"]))
        for k, v in res.items():
            out[k].append(v.detach().clamp(0, 1).cpu().squeeze().numpy().astype(np.float32))
        os.makedirs(OUT_DIR, exist_ok=True)
        np.savez_compressed(NPZ, files=np.array(files), **{k: np.stack(v) for k, v in out.items()})
    print(f"Saved {NPZ}")


def radial_profile(power, nbins=64):
    """Mean of a 2D (fftshifted-free) spectrum over rings of equal |f|. Returns (bin centres, values)."""
    H, W = power.shape[-2:]
    fy, fx = np.meshgrid(np.fft.fftfreq(H), np.fft.fftfreq(W), indexing="ij")
    r = np.sqrt(fx ** 2 + fy ** 2)
    edges = np.linspace(0, 0.5, nbins + 1)
    idx = np.clip(np.digitize(r, edges) - 1, 0, nbins - 1)  # corners (|f| > 0.5) go to the last bin
    vals = np.bincount(idx.ravel(), weights=power.ravel(), minlength=nbins) / np.bincount(idx.ravel(), minlength=nbins)
    return (edges[:-1] + edges[1:]) / 2, vals


def band_sum(power, lo, hi):
    H, W = power.shape[-2:]
    fy, fx = np.meshgrid(np.fft.fftfreq(H), np.fft.fftfreq(W), indexing="ij")
    r = np.sqrt(fx ** 2 + fy ** 2)
    return power[(r >= lo) & (r < hi)].sum()


def analyze(noise_std=0.02):
    import matplotlib.pyplot as plt

    d = np.load(NPZ)
    hf = d["hf"]
    n, H, W = hf.shape
    grid_keys = sorted(k for k in d.files if k.startswith("grid_s"))
    methods = {"LF input": d["lf"], "DPS": d["dps"], "DiffDeuR PE": d["pe"], "DiffDeuR Grid k=1": d[grid_keys[0]]}
    if len(grid_keys) > 1:
        methods[f"DiffDeuR Grid k={len(grid_keys)}"] = np.mean([d[k] for k in grid_keys], axis=0)

    F_hf = np.fft.fft2(hf)
    P_hf = (np.abs(F_hf) ** 2).mean(0)
    f, P_hf_r = radial_profile(P_hf)

    # Information limit: energy of the noise-free measurement A(HF) vs the flat noise floor
    P_ahf_r = radial_profile((np.abs(np.fft.fft2(d["a_hf"])) ** 2).mean(0))[1]
    noise_floor = noise_std ** 2 * H * W  # E|FFT(noise)|^2 per frequency
    below = np.where(P_ahf_r < noise_floor)[0]
    f_info = f[below[0]] if len(below) else 0.5

    curves, table = {}, []
    for name, x in methods.items():
        F = np.fft.fft2(x)
        P = (np.abs(F) ** 2).mean(0)
        cross = (F * np.conj(F_hf)).real.mean(0)
        P_err = (np.abs(F - F_hf) ** 2).mean(0)
        P_r, cross_r, err_r = (radial_profile(a)[1] for a in (P, cross, P_err))
        curves[name] = (P_r / P_hf_r, cross_r / np.sqrt(P_r * P_hf_r), err_r)
        mse = ((x - hf) ** 2).mean()
        row = {"method": name, "psnr": 10 * np.log10(1 / mse)}
        total_err = P_err.sum()
        err_opt = err_full = 0.0
        for band, lo, hi in BANDS:
            p_hf, p = band_sum(P_hf, lo, hi), band_sum(P, lo, hi)
            c = band_sum(cross, lo, hi) / np.sqrt(p * p_hf)
            row[band] = (p / p_hf, c, band_sum(P_err, lo, hi) / total_err)
            # With the same coherence c: the MSE-optimal amplitude (energy ratio c^2) leaves p_hf * (1 - c^2);
            # the full HF amount of detail (energy ratio 1, i.e. HF-like texture) leaves p_hf * (2 - 2c)
            err_opt += p_hf * (1 - c ** 2)
            err_full += p_hf * (2 - 2 * c)
        to_psnr = lambda err: 10 * np.log10((H * W) ** 2 / err)  # Parseval: MSE = sum|F_err|^2 / (H W)^2
        row["psnr_opt"], row["psnr_full"] = to_psnr(err_opt), to_psnr(err_full)
        table.append(row)

    # Table
    lines = [f"{n} val slices | LF Nyquist = {LF_NYQUIST} cyc/px | measurement drops below the noise floor at "
             f"~{f_info:.3f} cyc/px (above it, detail can only come from the prior)",
             "Per band: energy ratio to HF / coherence with HF / share of the total MSE", ""]
    head = f"{'Method':<20} {'PSNR':>6}" + "".join(f" | {b:^24}" for b, _, _ in BANDS)
    lines += [head, "-" * len(head)]
    for row in table:
        lines.append(f"{row['method']:<20} {row['psnr']:6.2f}" + "".join(
            f" | E {row[b][0]:4.2f} C {row[b][1]:5.2f} MSE {100 * row[b][2]:3.0f}%" for b, _, _ in BANDS))
    lines += ["", "PSNR if only the amount of detail changed (coherence kept): best possible / with HF-like detail (E=1)"]
    for row in table:
        lines.append(f"{row['method']:<20} now {row['psnr']:6.2f} | best {row['psnr_opt']:6.2f} | "
                     f"HF-like detail {row['psnr_full']:6.2f}")
    summary = "\n".join(lines)
    print(summary)
    with open(f"{OUT_DIR}/summary.txt", "w") as fh:
        fh.write(summary + "\n")

    # Figure
    fig, axes = plt.subplots(1, 4, figsize=(22, 4.8))
    axes[0].semilogy(f, P_hf_r, "k", lw=2, label="HF")
    axes[0].semilogy(f, P_ahf_r, "k--", label="A(HF) (measurement, no noise)")
    axes[0].axhline(noise_floor, color="gray", ls=":", label="noise floor")
    axes[0].set_title("Power spectrum")
    for name, (ratio, coh, err) in curves.items():
        axes[1].semilogy(f, ratio, label=name)
        axes[2].plot(f, coh, label=name)
        axes[3].semilogy(f, err, label=name)
    axes[1].axhline(1, color="k", lw=1)
    axes[1].set_title("Energy ratio to HF (1 = right amount of detail)")
    axes[2].set_title("Coherence with HF (1 = right detail, 0 = wrong)")
    axes[2].set_ylim(-0.1, 1.05)
    axes[3].set_title("Error power spectrum (lower = closer to HF)")
    for ax in axes:
        ax.axvline(LF_NYQUIST, color="r", ls="--", lw=1)
        ax.axvline(f_info, color="gray", ls=":", lw=1)
        ax.set_xlabel("spatial frequency (cycles/pixel)")
        ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/spectrum.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {OUT_DIR}/summary.txt and spectrum.png (red line: LF Nyquist, dotted: information limit)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--num_slices", type=int, default=8)
    parser.add_argument("--grid_samples", type=int, default=3)
    args = parser.parse_args()
    if not (args.generate or args.analyze):
        parser.error("pass --generate (GPU) and/or --analyze")
    if args.generate:
        generate(args.num_slices, args.grid_samples)
    if args.analyze:
        analyze()
