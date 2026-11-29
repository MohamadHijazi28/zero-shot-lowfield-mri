"""Qualitative figure for the report: full slices + zoomed crops, all methods side by side.

Three steps (outputs go to report/):
    python report_figures.py --generate --split test --num_slices 4    # GPU: runs every method, saves outputs_test.npz
    python report_figures.py --from_npz local_results/spectrum/outputs.npz --num_slices 3
                                          # reuses saved val reconstructions, only adds texture (CPU is fine, ~10 min/slice)
    python report_figures.py --figures report/outputs_test.npz          # draws the figure from a saved npz
"""
import os
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt

import main_diffdeur as m
from diffdeur_texture import texture_sample, highpass_mask, frequency_blend
from texture_injection import detail_crop

OUT_DIR = "report"
TEXTURES = {"tex_005": 0.05, "tex_01": 0.1}
COLUMNS = [("lf", "Low-field input"), ("dps", "DPS"), ("pe", "DiffDeuR (original)"),
           ("grid_k3", "Ours: fidelity\n(Grid, k=3)"), ("tex_005", "Ours: balanced\n(+texture s=0.05)"),
           ("tex_01", "Ours: perceptual\n(+texture s=0.1)"), ("hf", "High-field (target)")]


def add_texture(out, score_net, sigmas, device):
    """Texture stage exactly as in evaluate.py (seed 2000 + n, alpha 1, high-pass above 0.2 cyc/px)."""
    mask = highpass_mask(256, 256, f_c=0.2, device=device)
    for key, s_tex in TEXTURES.items():
        out[key] = []
        for n, base in enumerate(out["grid_k3"]):
            x = torch.from_numpy(base).float()[None, None].to(device)
            torch.manual_seed(2000 + n)
            sample = texture_sample(x, score_net, sigmas, s_tex)
            out[key].append(frequency_blend(x, sample, 1.0, mask).cpu().squeeze().numpy())
            print(f"  texture s={s_tex} slice {n + 1}/{len(out['grid_k3'])}")
    return out


def generate(split, num_slices, device):
    from diffdeur_inr import build_inr, INR_DEFAULT_LR
    from diffdeur_baselines import run_dps

    forward_op, score_net, dataset, sigmas = m.load_experiment(device, split=split)
    out = {k: [] for k in ("lf", "hf", "dps", "pe", "grid_k3")}
    files = []
    for n, idx in enumerate(m.test_slice_indices(dataset, num_slices)):
        torch.manual_seed(n)
        lf, hf = dataset[idx]
        lf, hf = lf.unsqueeze(0).to(device), hf.unsqueeze(0).to(device)
        files.append(dataset.files[idx])
        print(f"[{n + 1}/{num_slices}] {files[-1]}")
        torch.manual_seed(1000 + n)
        res = {"lf": lf, "hf": hf, "dps": run_dps(lf, score_net, forward_op, sigmas)}
        torch.manual_seed(1000 + n)
        res["pe"] = m.run_diffdeur(lf, score_net, build_inr("pe", m.INR_NUM_FREQS).to(device), forward_op, sigmas,
                                   device, **m.DIFFDEUR_SETTINGS)
        grid = []
        for k in range(3):
            torch.manual_seed(1000 + n + 100000 * k)
            grid.append(m.run_diffdeur(lf, score_net, build_inr("grid").to(device), forward_op, sigmas, device,
                                       **dict(m.DIFFDEUR_SETTINGS, lr=INR_DEFAULT_LR["grid"])))
        res["grid_k3"] = torch.stack(grid).mean(0)
        for k, v in res.items():
            out[k].append(v.detach().clamp(0, 1).cpu().squeeze().numpy())
    out = add_texture(out, score_net, sigmas, device)
    path = f"{OUT_DIR}/outputs_{split}.npz"
    np.savez_compressed(path, files=np.array(files), **{k: np.stack(v) for k, v in out.items()})
    return path


def from_npz(src, num_slices, device):
    d = np.load(src)
    grid = sorted(k for k in d.files if k.startswith("grid_s"))
    n = min(num_slices, len(d["hf"]))
    out = {"lf": list(d["lf"][:n]), "hf": list(d["hf"][:n]), "dps": list(d["dps"][:n]), "pe": list(d["pe"][:n]),
           "grid_k3": list(np.mean([d[k] for k in grid], axis=0)[:n])}
    sigmas = torch.exp(torch.linspace(np.log(m.SAMPLING_SIGMA_MIN), np.log(80.0), m.NUM_STEPS)).to(device)
    from diffdeur_score_model import load_score_model
    score_net, _ = load_score_model(m.CHECKPOINT, device)
    out = add_texture(out, score_net, sigmas, device)
    path = f"{OUT_DIR}/outputs_val.npz"
    np.savez_compressed(path, files=d["files"][:n], **{k: np.stack(v) for k, v in out.items()})
    return path


def figures(path, device):
    from evaluate import load_lpips
    d = np.load(path)
    lpips_fn = load_lpips(device)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).float()[None, None].to(device)
    split = os.path.basename(path).replace("outputs_", "").replace(".npz", "")
    for n in range(len(d["hf"])):
        hf = d["hf"][n]
        i, j = detail_crop(hf)
        fig, axes = plt.subplots(2, len(COLUMNS), figsize=(2.9 * len(COLUMNS), 6.4))
        for col, (key, title) in enumerate(COLUMNS):
            img = d[key][n]
            if key != "hf":
                metrics = f"{m.psnr(t(img), t(hf)):.2f} dB | SSIM {m.ssim(t(img), t(hf)):.3f}"
                if lpips_fn:
                    metrics += f"\nLPIPS {lpips_fn(t(img), t(hf)):.3f}"
                title = f"{title}\n{metrics}"
            axes[0, col].imshow(img, cmap="gray", vmin=0, vmax=1)
            axes[0, col].add_patch(plt.Rectangle((j, i), 96, 96, fill=False, ec="r", lw=1.2))
            axes[0, col].set_title(title, fontsize=8.5)
            axes[1, col].imshow(img[i:i + 96, j:j + 96], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            for ax in axes[:, col]:
                ax.axis("off")
        fig.suptitle(f"{d['files'][n]} ({split})  -  bottom row: 96x96 zoom of the red box", fontsize=10)
        plt.tight_layout()
        out = f"{OUT_DIR}/qualitative_{split}_{n:02d}.png"
        plt.savefig(out, dpi=170, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--split", default="test")
    parser.add_argument("--from_npz", default=None)
    parser.add_argument("--figures", default=None, help="npz to draw (implied after --generate / --from_npz)")
    parser.add_argument("--num_slices", type=int, default=4)
    args = parser.parse_args()
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(OUT_DIR, exist_ok=True)
    path = args.figures
    if args.generate:
        path = generate(args.split, args.num_slices, DEVICE)
    elif args.from_npz:
        path = from_npz(args.from_npz, args.num_slices, DEVICE)
    if not path:
        parser.error("pass --generate, --from_npz or --figures")
    figures(path, DEVICE)
