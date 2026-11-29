"""Texture injection on top of DiffDeuR: how close to HF (LPIPS) can we get, and what does it cost in PSNR?

Starts from the reconstructions saved by `analyze_spectrum.py --generate` (local_results/spectrum/outputs.npz,
same 8 val slices), so DiffDeuR is not rerun. For each sigma_tex one texture sample is drawn per slice, and every
alpha is evaluated from that same sample (alpha only rescales the added detail), so the run is cheap (~5-10 min GPU).

Modes:  hp   = add the sampled detail only above ~0.2 cyc/px (where LF has no information)
        full = plain SDEdit blend at all frequencies (for comparison)

    python texture_injection.py
    python texture_injection.py --base grid_k1 --sigmas 0.03,0.05 --alphas 0.5,1,1.5
"""
import os
import csv
import argparse
import statistics
import numpy as np
import torch
import matplotlib.pyplot as plt

import main_diffdeur as m
from diffdeur_texture import texture_sample, highpass_mask, frequency_blend
from evaluate import load_lpips
from analyze_spectrum import band_sum

NPZ = "local_results/spectrum/outputs.npz"
OUT_DIR = "local_results/texture"


def high_band_stats(images, hf):
    """Energy ratio and coherence with HF above the LF Nyquist (0.25 cyc/px), pooled over slices."""
    F, F_hf = np.fft.fft2(images), np.fft.fft2(hf)
    P, P_hf, C = (np.abs(F) ** 2).mean(0), (np.abs(F_hf) ** 2).mean(0), (F * np.conj(F_hf)).real.mean(0)
    p, p_hf = band_sum(P, 0.25, 1.0), band_sum(P_hf, 0.25, 1.0)
    return p / p_hf, band_sum(C, 0.25, 1.0) / np.sqrt(p * p_hf)


def detail_crop(hf, size=96, margin=32):
    """Top-left corner of the size x size window with the most HF fine detail (high-pass energy), searched
    away from the image border (the edge of the black field of view would otherwise win)."""
    hp = hf - torch.nn.functional.avg_pool2d(torch.from_numpy(hf)[None, None], 5, 1, 2)[0, 0].numpy()
    inner = hp[margin:-margin, margin:-margin]
    energy = torch.nn.functional.avg_pool2d(torch.from_numpy(inner ** 2)[None, None], size, 8)[0, 0].numpy()
    i, j = np.unravel_index(np.argmax(energy), energy.shape)
    return margin + i * 8, margin + j * 8


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="grid_k3", choices=["grid_k3", "grid_k1", "pe"])
    parser.add_argument("--sigmas", default="0.02,0.05,0.1,0.2", help="sigma_tex values (noise level to restart from)")
    parser.add_argument("--alphas", default="0.5,1.0,1.5,2.0",
                        help=">1 amplifies the sampled detail (on one slice, sigma 0.05 / alpha 1 reached only ~2/3 of HF energy)")
    parser.add_argument("--f_c", type=float, default=0.2, help="hp mode: frequency (cyc/px) above which detail is added")
    args = parser.parse_args()
    sigma_texs = [float(s) for s in args.sigmas.split(",")]
    alphas = [float(a) for a in args.alphas.split(",")]

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(OUT_DIR, exist_ok=True)
    d = np.load(NPZ)
    grid = sorted(k for k in d.files if k.startswith("grid_s"))
    bases = {"grid_k3": np.mean([d[k] for k in grid], axis=0), "grid_k1": d[grid[0]], "pe": d["pe"]}
    hf_all = d["hf"]
    _, score_net, _, sigmas = m.load_experiment(DEVICE, split="val")
    lpips_fn = load_lpips(DEVICE)
    if lpips_fn is None:
        raise SystemExit("This experiment is about LPIPS: pip install lpips")
    mask = highpass_mask(*hf_all.shape[-2:], f_c=args.f_c, device=DEVICE)

    to_t = lambda a: torch.from_numpy(a).float()[None, None].to(DEVICE)
    configs = {"LF input": d["lf"], "DPS": d["dps"], "DiffDeuR PE": d["pe"],
               f"base ({args.base})": bases[args.base]}
    outputs = {k: list(v) for k, v in configs.items()}
    for n in range(len(hf_all)):
        x_hat = to_t(bases[args.base][n])
        for s_tex in sigma_texs:
            torch.manual_seed(2000 + n)
            sample = texture_sample(x_hat, score_net, sigmas, s_tex)
            for a in alphas:
                for mode, mk in (("hp", mask), ("full", None)):
                    out = frequency_blend(x_hat, sample, a, mk)
                    outputs.setdefault(f"{mode} s={s_tex} a={a}", []).append(out.cpu().squeeze().numpy())
        print(f"[{n + 1}/{len(hf_all)}] {d['files'][n]}")

    rows, table = [], []
    for name, imgs in outputs.items():
        imgs = np.stack(imgs)
        per = []
        for n, (x, hf) in enumerate(zip(imgs, hf_all)):
            xt, ht = to_t(x), to_t(hf)
            per.append({"config": name, "slice": str(d["files"][n]), "psnr": m.psnr(xt, ht), "ssim": m.ssim(xt, ht),
                        "lpips": lpips_fn(xt, ht)})
        rows += per
        e_high, c_high = high_band_stats(imgs, hf_all)
        table.append((name, *(statistics.mean(r[k] for r in per) for k in ("psnr", "ssim", "lpips")), e_high, c_high))
    with open(f"{OUT_DIR}/per_slice.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Summary: best LPIPS first; '*' = Pareto-optimal (no config is better in both PSNR and LPIPS)
    pareto = {t[0] for t in table if not any(o[1] > t[1] and o[3] < t[3] for o in table)}
    lines = [f"{len(hf_all)} val slices | base: {args.base} | hp cutoff {args.f_c} cyc/px | "
             f"E_high / C_high = energy ratio / coherence with HF above 0.25 cyc/px (HF itself: 1 / 1)",
             f"{'Config':<22} {'PSNR':>7} {'SSIM':>7} {'LPIPS':>7} {'E_high':>7} {'C_high':>7}"]
    for name, p, s, l, e, c in sorted(table, key=lambda t: t[3]):
        lines.append(f"{name:<22} {p:7.2f} {s:7.4f} {l:7.4f} {e:7.2f} {c:7.2f} {'*' if name in pareto else ''}")
    summary = "\n".join(lines)
    print("\n" + summary)
    with open(f"{OUT_DIR}/summary.txt", "w") as f:
        f.write(summary + "\n")

    # Trade-off plot: PSNR vs LPIPS, one line per (mode, sigma) going through the alphas
    fig, ax = plt.subplots(figsize=(8, 6))
    stats = {t[0]: t for t in table}
    base_pt = stats[f"base ({args.base})"]
    for mode, style in (("hp", "-o"), ("full", "--s")):
        for s_tex in sigma_texs:
            pts = [base_pt] + [stats[f"{mode} s={s_tex} a={a}"] for a in alphas]
            ax.plot([p[1] for p in pts], [p[3] for p in pts], style, ms=4, label=f"{mode} sigma_tex={s_tex}")
    for name in ("LF input", "DPS", "DiffDeuR PE", f"base ({args.base})"):
        ax.plot(stats[name][1], stats[name][3], "k*", ms=12)
        ax.annotate(name, (stats[name][1], stats[name][3]), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xlabel("PSNR (dB)  -> better")
    ax.set_ylabel("LPIPS  -> lower is better")
    ax.set_title("Texture injection: alpha grows along each line, starting at the base")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.savefig(f"{OUT_DIR}/tradeoff.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # Visual comparison on the slice/region with the most HF detail
    n = int(np.argmax([np.mean((h - np.mean(h)) ** 2) for h in hf_all]))
    i, j = detail_crop(hf_all[n])
    mid = sigma_texs[len(sigma_texs) // 2]
    show = ["LF input", "DPS", f"base ({args.base})", f"hp s={mid} a={alphas[len(alphas) // 2]}",
            f"hp s={mid} a={alphas[-1]}", f"full s={mid} a={alphas[-1]}"]
    panels = [(k, np.stack(outputs[k])[n]) for k in show] + [("HF", hf_all[n])]
    fig, axes = plt.subplots(2, len(panels), figsize=(3.4 * len(panels), 7))
    for col, (name, img) in enumerate(panels):
        title = name if name == "HF" else f"{name}\nLPIPS {lpips_fn(to_t(img), to_t(hf_all[n])):.3f}"
        axes[0, col].imshow(img, cmap="gray", vmin=0, vmax=1)
        axes[0, col].add_patch(plt.Rectangle((j, i), 96, 96, fill=False, ec="r", lw=1))
        axes[0, col].set_title(title, fontsize=9)
        axes[1, col].imshow(img[i:i + 96, j:j + 96], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        for ax in axes[:, col]:
            ax.axis("off")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/compare.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {OUT_DIR}/summary.txt, per_slice.csv, tradeoff.png, compare.png")
