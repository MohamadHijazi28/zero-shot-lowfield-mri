"""Table-1 style evaluation on held-out patients: PSNR / SSIM / LPIPS as mean +- std per method.

Examples:
    python evaluate.py                                   # all methods, 50 held-out slices
    python evaluate.py --methods lf,diffdeur --num_slices 20 --num_freqs 7 --tag f7
    python evaluate.py --methods lf,diffdeur --sigma_start none --tag paper_schedule
    python evaluate.py --split test --num_slices 1000 --tag final    # final numbers: run ONCE, after tuning on val
    python evaluate.py --methods lf,dps,diffdeur --num_samples 4 --tag avg4   # posterior mean of 4 samples
    python evaluate.py --methods lf,diffdeur --inr grid --num_slices 30 --tag grid128   # other INR (lr: per-INR default)
    python evaluate.py --methods lf,dps,diffdeur --inr grid --num_samples 3 --texture 0.05:1,0.1:1 --tag tex
                                         # + texture injection on the DiffDeuR output (extra rows, one per sigma:alpha)
"""
import os
import csv
import time
import argparse
import statistics
import torch
import matplotlib.pyplot as plt

import main_diffdeur as m
from diffdeur_inr import build_inr, INR_KINDS, INR_DEFAULT_LR
from diffdeur_baselines import run_bm3d, run_dps
from diffdeur_texture import texture_sample, highpass_mask, frequency_blend

METHOD_NAMES = {"lf": "Low-Field input", "bm3d": "Bicubic+BM3D", "dps": "DPS", "diffdeur": "DiffDeuR"}
STOCHASTIC = ("dps", "diffdeur")  # methods averaged over --num_samples runs


def load_lpips(device):
    """LPIPS (as in the paper) if the package is installed: pip install lpips. Otherwise skipped."""
    try:
        import lpips
    except ImportError:
        print("lpips not installed -> LPIPS column skipped (pip install lpips)")
        return None
    net = lpips.LPIPS(net="alex", verbose=False).to(device).eval()

    def lpips_fn(a, b):
        with torch.no_grad():  # LPIPS expects 3-channel images in [-1, 1]
            return net(a.repeat(1, 3, 1, 1) * 2 - 1, b.repeat(1, 3, 1, 1) * 2 - 1).item()
    return lpips_fn


def mean_std(values):
    values = [v for v in values if v == v]  # drop NaN (e.g. LPIPS when lpips isn't installed)
    if not values:
        return float("nan"), float("nan")
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", default="lf,bm3d,dps,diffdeur")
    parser.add_argument("--split", default="val", choices=["val", "test", "all_heldout"],
                        help="tune on 'val'; 'test' only for the final run; 'all_heldout' = the pre-split protocol")
    parser.add_argument("--checkpoint", default=m.CHECKPOINT,
                        help="score model; pass a fixed snapshot while training is still writing score_latest.pth")
    parser.add_argument("--num_slices", type=int, default=50)
    parser.add_argument("--tag", default="main", help="results go to local_results/eval_<tag>/")
    parser.add_argument("--save_images", type=int, default=5, help="save comparison figures for the first N slices")
    # DiffDeuR settings (defaults = main_diffdeur.DIFFDEUR_SETTINGS); use these for sweeps
    parser.add_argument("--inr", default="pe", choices=INR_KINDS, help="data-fidelity representation")
    parser.add_argument("--num_freqs", type=int, default=m.INR_NUM_FREQS, help="--inr pe only")
    parser.add_argument("--ff_scale", type=float, default=2.0, help="--inr gaussff only")
    parser.add_argument("--grid_max_res", type=int, default=128, help="--inr grid only")
    parser.add_argument("--gs_num", type=int, default=4096, help="--inr gs only: number of Gaussians")
    parser.add_argument("--gs_isotropic", action="store_true", help="--inr gs only: circular Gaussians")
    parser.add_argument("--gs_init_lf", action="store_true",
                        help="--inr gs only: start the Gaussian intensities from the LF image (before warm-up)")
    parser.add_argument("--lambda_base", type=float, default=m.DIFFDEUR_SETTINGS["lambda_base"])
    parser.add_argument("--sigma_start", default=str(m.DIFFDEUR_SETTINGS["sigma_start"]),
                        help="float, or 'none' for the paper's full schedule")
    parser.add_argument("--inr_inner_iters", type=int, default=m.DIFFDEUR_SETTINGS["inr_inner_iters"])
    parser.add_argument("--mc_weighting", default=m.DIFFDEUR_SETTINGS["mc_weighting"], choices=["paper", "diffpir"],
                        help="'paper' = Eq. 8 (MC weight lambda*sigma_T^2/sigma_t^2, use --lambda_base 0.1)")
    parser.add_argument("--lr", type=float, default=None, help=f"default per INR: {INR_DEFAULT_LR}")
    parser.add_argument("--warmup_iters", type=int, default=m.DIFFDEUR_SETTINGS["warmup_iters"])
    parser.add_argument("--xi", type=float, default=m.DIFFDEUR_SETTINGS["xi"])
    parser.add_argument("--mu", type=float, default=m.DIFFDEUR_SETTINGS["mu"])
    parser.add_argument("--inr_lr_schedule", default=m.DIFFDEUR_SETTINGS["inr_lr_schedule"],
                        choices=["constant", "sigma", "cosine"], help="INR learning rate over the reverse steps")
    parser.add_argument("--inr_lr_min", type=float, default=m.DIFFDEUR_SETTINGS["inr_lr_min"],
                        help="final INR lr as a fraction of --lr (sigma / cosine schedules)")
    parser.add_argument("--num_steps", type=int, default=m.NUM_STEPS, help="length of the full sigma schedule")
    parser.add_argument("--num_samples", type=int, default=1,
                        help="average K samples of DPS / DiffDeuR (posterior mean). Sample 0 uses the same seed as a "
                             "K=1 run, and ensemble_curve.csv gives the metrics for every k <= K")
    parser.add_argument("--texture", default="",
                        help="texture injection on the DiffDeuR output, comma-separated sigma:alpha pairs, e.g. "
                             "0.05:1,0.1:1. Each one adds a row; DiffDeuR without texture is still reported")
    parser.add_argument("--texture_fc", type=float, default=0.2,
                        help="texture is added only above this frequency (cycles/pixel); 0 = all frequencies")
    # DPS step size
    parser.add_argument("--dps_zeta", type=float, default=1.0)
    args = parser.parse_args()

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    methods = [s.strip() for s in args.methods.split(",")]
    out_dir = f"local_results/eval_{args.tag}"
    os.makedirs(out_dir, exist_ok=True)
    print(f"Running on: {DEVICE} | methods: {methods} | output: {out_dir}")

    if args.lr is None:
        args.lr = INR_DEFAULT_LR[args.inr]
    inr_desc = {"pe": f"num_freqs={args.num_freqs}", "gaussff": f"ff_scale={args.ff_scale}", "siren": "",
                "grid": f"grid_max_res={args.grid_max_res}",
                "gs": f"gs_num={args.gs_num}{' isotropic' if args.gs_isotropic else ''}"
                      f"{' init_lf' if args.gs_init_lf else ''}"}[args.inr]
    inr_desc = f"inr={args.inr} {inr_desc}".strip()
    diffdeur_settings = dict(m.DIFFDEUR_SETTINGS, lambda_base=args.lambda_base, inr_inner_iters=args.inr_inner_iters,
                             mc_weighting=args.mc_weighting, lr=args.lr, warmup_iters=args.warmup_iters,
                             xi=args.xi, mu=args.mu, inr_lr_schedule=args.inr_lr_schedule,
                             inr_lr_min=args.inr_lr_min,
                             sigma_start=None if args.sigma_start.lower() == "none" else float(args.sigma_start))
    print(f"DiffDeuR settings: {inr_desc}, num_steps={args.num_steps}, {diffdeur_settings}")

    forward_op, score_net, dataset, sigmas = m.load_experiment(DEVICE, checkpoint=args.checkpoint,
                                                               num_steps=args.num_steps, split=args.split)
    lpips_fn = load_lpips(DEVICE)
    indices = m.test_slice_indices(dataset, args.num_slices)

    # Texture injection configs: one texture sample per sigma, shared by its alphas
    textures = [tuple(float(v) for v in pair.split(":")) for pair in args.texture.split(",") if pair.strip()]
    if textures and "diffdeur" not in methods:
        raise SystemExit("--texture is applied to DiffDeuR: include diffdeur in --methods")
    tex_mask = highpass_mask(256, 256, f_c=args.texture_fc, device=DEVICE) if args.texture_fc > 0 else None
    names = dict(METHOD_NAMES)
    report_methods = []
    for method in methods:
        report_methods.append(method)
        if method == "diffdeur":
            for s_tex, a_tex in textures:
                key = f"diffdeur+tex_s{s_tex}_a{a_tex}"
                names[key] = f"DiffDeuR+tex s={s_tex} a={a_tex}"
                report_methods.append(key)
    W = max(len(names[k]) for k in report_methods) + 2

    rows, curve_rows = [], []
    for n, idx in enumerate(indices):
        torch.manual_seed(n)  # same LF noise realisation for every method and every run
        lf_tensor, hf_tensor = dataset[idx]
        lf, hf = lf_tensor.unsqueeze(0).to(DEVICE), hf_tensor.unsqueeze(0).to(DEVICE)
        print(f"\n[{n + 1}/{len(indices)}] {dataset.files[idx]}")

        outputs = {}
        for method in methods:
            if method not in METHOD_NAMES:
                raise ValueError(f"Unknown method '{method}'. Choose from {list(METHOD_NAMES)}")
            t0 = time.time()
            samples = []
            for k in range(args.num_samples if method in STOCHASTIC else 1):
                torch.manual_seed(1000 + n + 100000 * k)
                if method == "lf":
                    samples.append(lf)
                elif method == "bm3d":
                    samples.append(run_bm3d(lf, noise_std=forward_op.noise_std))
                elif method == "dps":
                    samples.append(run_dps(lf, score_net, forward_op, sigmas, zeta=args.dps_zeta))
                else:
                    inr = build_inr(args.inr, args.num_freqs, args.ff_scale, args.grid_max_res, args.gs_num,
                                    args.gs_isotropic, init_image=lf if args.gs_init_lf else None).to(DEVICE)
                    # clamp: the GS output is an unbounded sum (the MLP INRs end in a sigmoid)
                    samples.append(m.run_diffdeur(lf, score_net, inr, forward_op, sigmas, DEVICE,
                                                  **diffdeur_settings).clamp(0, 1))
            out = torch.stack(samples).mean(dim=0)
            outputs[method] = out

            if len(samples) > 1:  # metrics of the running average after k samples
                for k in range(1, len(samples) + 1):
                    avg = torch.stack(samples[:k]).mean(dim=0)
                    curve_rows.append({"slice": dataset.files[idx], "method": method, "k": k, "psnr": m.psnr(avg, hf),
                                       "ssim": m.ssim(avg, hf),
                                       "lpips": lpips_fn(avg, hf) if lpips_fn else float("nan")})

            def add_row(key, img, seconds):
                row = {"slice": dataset.files[idx], "method": key, "psnr": m.psnr(img, hf), "ssim": m.ssim(img, hf),
                       "lpips": lpips_fn(img, hf) if lpips_fn else float("nan"), "seconds": seconds}
                rows.append(row)
                print(f"  {names[key]:<{W}} PSNR {row['psnr']:.2f} dB | SSIM {row['ssim']:.4f}"
                      + (f" | LPIPS {row['lpips']:.4f}" if lpips_fn else "") + f" | {row['seconds']:.0f}s")

            base_seconds = time.time() - t0
            add_row(method, out, base_seconds)
            if method == "diffdeur":
                for s_tex in dict.fromkeys(s for s, _ in textures):  # unique sigmas, in order
                    t1 = time.time()
                    torch.manual_seed(2000 + n)
                    sample = texture_sample(out, score_net, sigmas, s_tex)
                    for a_tex in (a for s, a in textures if s == s_tex):
                        key = f"diffdeur+tex_s{s_tex}_a{a_tex}"
                        outputs[key] = frequency_blend(out, sample, a_tex, tex_mask)
                        add_row(key, outputs[key], base_seconds + time.time() - t1)

        if n < args.save_images:
            panels = [(names[k], v) for k, v in outputs.items()] + [("High-Field", hf)]
            fig, axes = plt.subplots(1, len(panels), figsize=(4.5 * len(panels), 5))
            for ax, (name, img) in zip(axes, panels):
                ax.imshow(img.detach().cpu().squeeze().numpy(), cmap="gray", vmin=0, vmax=1)
                ax.set_title(f"{name}\n{m.psnr(img, hf):.2f} dB" if name != "High-Field" else name)
                ax.axis("off")
            plt.tight_layout()
            plt.savefig(f"{out_dir}/slice_{n:02d}.png", bbox_inches="tight")
            plt.close(fig)

        # Write after every slice so a partial run still leaves usable results
        with open(f"{out_dir}/per_slice.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        if curve_rows:
            with open(f"{out_dir}/ensemble_curve.csv", "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(curve_rows[0]))
                writer.writeheader()
                writer.writerows(curve_rows)

    # Summary table (mean +- std over slices)
    lines = [f"Checkpoint: {args.checkpoint}",
             f"Split: {args.split} | slices: {len(indices)} | DiffDeuR: {inr_desc}, "
             f"num_steps={args.num_steps}, num_samples={args.num_samples}, {diffdeur_settings}"
             + (f" | texture fc={args.texture_fc}" if textures else ""),
             f"{'Method':<{W}} {'PSNR':>16} {'SSIM':>18} {'LPIPS':>18} {'s/slice':>8}"]
    for method in report_methods:
        r = [row for row in rows if row["method"] == method]
        p, s, l = (mean_std([x[k] for x in r]) for k in ("psnr", "ssim", "lpips"))
        lpips_str = f"{l[0]:.4f} +- {l[1]:.4f}" if lpips_fn else "-"
        lines.append(f"{names[method]:<{W}} {p[0]:7.3f} +- {p[1]:5.3f} {s[0]:8.4f} +- {s[1]:6.4f} "
                     f"{lpips_str:>18} {statistics.mean(x['seconds'] for x in r):8.1f}")
    if curve_rows:
        lines += ["", "Posterior mean of the first k samples:",
                  f"{'Method':<{W}} {'k':>3} {'PSNR':>16} {'SSIM':>18} {'LPIPS':>18}"]
        for method in methods:
            for k in range(1, args.num_samples + 1):
                r = [x for x in curve_rows if x["method"] == method and x["k"] == k]
                if not r:
                    continue
                p, s, l = (mean_std([x[key] for x in r]) for key in ("psnr", "ssim", "lpips"))
                lpips_str = f"{l[0]:.4f} +- {l[1]:.4f}" if lpips_fn else "-"
                lines.append(f"{names[method]:<{W}} {k:>3} {p[0]:7.3f} +- {p[1]:5.3f} "
                             f"{s[0]:8.4f} +- {s[1]:6.4f} {lpips_str:>18}")
    summary = "\n".join(lines)
    print("\n" + summary)
    with open(f"{out_dir}/summary.txt", "w") as f:
        f.write(summary + "\n")
    print(f"\nSaved {out_dir}/summary.txt, per_slice.csv and slice_XX.png")
