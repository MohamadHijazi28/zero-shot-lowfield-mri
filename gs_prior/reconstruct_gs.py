"""Way 1, step 3: zero-shot reconstruction of LF slices with the GS-space prior.

Nothing here uses LF/HF pairs: the prior (train_gs_prior.py) and the autoencoder were trained on HF slices only,
and the only knowledge about the LF data is the forward model A (2x down/up + PSF, noise sigma_n).
HF is used only to compute the metrics.

DiffPIR-style HQS in normalised map space z (the same loop as DiffDeuR, with the GS map in place of the INR):
    z_T = z_init + sigma_start * noise                          z_init = normalise(encoder(LF)), SDEdit-style
    for each sigma_t (EDM/Karras steps, sigma_start -> sigma_min):
        z0     = D(z_t, sigma_t)                                Tweedie denoiser (the prior)
        z0_hat = argmin_z ||A(render(z)) - y||^2 / sigma_n^2 + lam * ||z - z0||^2 / sigma_t^2
                                                                data step: `inner` Adam iterations from z0
        z_t'   = z0_hat + sigma_t' * (sqrt(xi) * noise + sqrt(1 - xi) * (z_t - z0_hat) / sigma_t)
    output = render(z0_hat) at the last step
lam = 1 is the Bayesian weighting (Tweedie error ~ sigma_t); larger lam trusts the prior more.

Also reported, on the same slices and LF noise as evaluate.py (torch.manual_seed(n)):
  - LF input, and the encoder's map of the LF slice (the starting point),
  - "no prior": the same map fitted to y through A only (as many Adam steps as the full run), which shows what
    the prior adds; and DiffDeuR (Grid + cosine) per slice from local_results/eval_val_k1_cosine when present.
Every comma-separated value of --sigma_start / --lam / --xi is a separate configuration (a sweep in one run).

    python gs_prior/reconstruct_gs.py --num_slices 8 --sigma_start 0.5,1,2 --lam 0.3,1,3 --tag sweep1
    python gs_prior/reconstruct_gs.py --num_slices 30 --sigma_start 2 --lam 0.3 --tag main
    # speed: steps x Adam iterations x rendering window
    python gs_prior/reconstruct_gs.py --num_slices 8 --sigma_start 2 --lam 0.3 --steps 100,50 --inner 20,10 --radius full,7 --skip_no_prior --tag speed
    # + uncertainty: per-pixel std over 4 samples of the first batch (where the samples disagree, the detail is
    #   not determined by the LF data, i.e. invented by the prior)
    python gs_prior/reconstruct_gs.py --num_slices 8 --sigma_start 2,4,8,max --lam 0.1,0.3 --xi 0.5,0.3 --radius 5 --skip_no_prior --uncertainty 4 --tag sweep2

Results: local_results/gs_recon_<tag>/{summary.txt, per_slice.csv, trace.csv, slice_XX.png, uncertainty_XX.png}
"""
import os
import sys
import csv
import time
import math
import argparse
import itertools

import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
from gs_prior.gs_maps import load_gs_prior, karras_sigmas  # noqa: E402
from gs_prior.gs_autoencoder import GSAutoencoder  # noqa: E402
from gs_prior.anchored_gs import AnchoredGS  # noqa: E402
from diffdeur_physics import ForwardDegradation, LocalZeroShotDataset, split_by_patient, split_val_test  # noqa: E402
from main_diffdeur import DATA_DIR, test_slice_indices, psnr, ssim  # noqa: E402
from evaluate import load_lpips, mean_std  # noqa: E402

CROP = (slice(96, 192), slice(80, 176))
DIFFDEUR_CSV = "local_results/eval_val_k1_cosine/per_slice.csv"


def data_step(z_init, z0, y, A, render, sigma_n, prior_w, iters, lr):
    """argmin_z sum||A(render(z)) - y||^2 / sigma_n^2 + prior_w * sum||z - z0||^2 (per image), with Adam."""
    z = z_init.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=lr)
    for _ in range(iters):
        opt.zero_grad()
        loss = ((A(render(z)) - y) ** 2).sum() / sigma_n ** 2
        if prior_w > 0:
            loss = loss + prior_w * ((z - z0) ** 2).sum()
        loss.backward()
        opt.step()
    return z.detach()


def sync_time():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.time()


def reconstruct(y, z_init, prior, render, A, sigma_n, sigma_start, lam, xi, steps, inner, lr, hf=None, trace=None,
                sigma_min=0.01, timing=None):
    """GS-prior HQS reconstruction of a batch of LF images y (B, 1, H, W). Returns the rendered output.
    timing: dict that accumulates the seconds spent in the prior (U-Net) and in the data steps (rendering)."""
    sigmas = karras_sigmas(sigma_start, sigma_min=sigma_min, steps=steps, device=y.device)
    z_t = z_init + sigma_start * torch.randn_like(z_init)
    timing = timing if timing is not None else {}
    for i in range(steps):
        s, s_next = sigmas[i], sigmas[i + 1]
        t0 = sync_time()
        with torch.no_grad():
            z0 = prior.denoise(z_t, s.expand(z_t.shape[0]))
        t1 = sync_time()
        z0_hat = data_step(z0, z0, y, A, render, sigma_n, lam / s.item() ** 2, inner, lr)
        t2 = sync_time()
        timing["prior"] = timing.get("prior", 0.0) + t1 - t0
        timing["data"] = timing.get("data", 0.0) + t2 - t1
        if trace is not None and hf is not None:
            with torch.no_grad():
                trace.append({"step": i, "sigma": s.item(),
                              "psnr_prior": batch_psnr(render(z0).clamp(0, 1), hf).mean().item(),
                              "psnr_data_step": batch_psnr(render(z0_hat).clamp(0, 1), hf).mean().item()})
        if s_next > 0 and i < steps - 1:
            eps_hat = (z_t - z0_hat) / s
            z_t = z0_hat + s_next * (math.sqrt(xi) * torch.randn_like(z_t) + math.sqrt(1 - xi) * eps_hat)
    with torch.no_grad():
        return render(z0_hat).clamp(0, 1)


def batch_psnr(a, b):
    return 10 * torch.log10(1.0 / ((a - b) ** 2).flatten(1).mean(1))


def diffdeur_rows():
    if not os.path.exists(DIFFDEUR_CSV):
        return {}
    with open(DIFFDEUR_CSV) as f:
        return {r["slice"]: r for r in csv.DictReader(f) if r["method"] == "diffdeur"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prior", default="weights_gs/prior_g96/score_latest.pth")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--num_slices", type=int, default=30)
    parser.add_argument("--batch", type=int, default=8, help="slices reconstructed together")
    parser.add_argument("--sigma_start", default="1.0", help="comma-separated; 'max' = pure noise from sigma_max")
    parser.add_argument("--lam", default="1.0", help="comma-separated prior weights (DiffPIR lambda)")
    parser.add_argument("--xi", default="0.5", help="comma-separated fractions of fresh noise when re-noising")
    parser.add_argument("--steps", default="100", help="comma-separated numbers of reverse steps")
    parser.add_argument("--inner", default="20", help="comma-separated Adam iterations of each data step")
    parser.add_argument("--radius", default="full",
                        help="comma-separated rendering window half-widths in pixels ('full' = exact, 14 at G=96)")
    parser.add_argument("--skip_no_prior", action="store_true", help="skip the no-prior baseline (saves time)")
    parser.add_argument("--inner_lr", type=float, default=2e-2)
    parser.add_argument("--tag", default="main")
    parser.add_argument("--num_figures", type=int, default=4)
    parser.add_argument("--uncertainty", type=int, default=0,
                        help="K >= 2: K samples per slice of the first batch (other seeds) -> per-pixel std map. "
                             "Diagnostic only: the reported output stays the first (single) sample")
    args = parser.parse_args()

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = f"local_results/gs_recon_{args.tag}"
    os.makedirs(out_dir, exist_ok=True)

    prior, norm, renderer, config = load_gs_prior(args.prior, DEVICE)
    ck = torch.load(args.prior, map_location="cpu")
    ae_state = torch.load(config["stats"]["ae_ckpt"], map_location=DEVICE)
    ae = GSAutoencoder(ae_state["G"], ae_state["base"], device=DEVICE).to(DEVICE).eval()
    ae.load_state_dict(ae_state["model"])
    forward_op = ForwardDegradation(downsample_factor=2).to(DEVICE)
    A = lambda x: forward_op(x, add_noise=False)
    sigma_n = forward_op.noise_std
    renderers = {r: (renderer if r == "full" else AnchoredGS(renderer.G, device=DEVICE, R=int(r)))
                 for r in args.radius.split(",")}
    render_full = lambda z: renderer.render(norm.denormalize(z))
    make_render = lambda r: (lambda z: renderers[r].render(norm.denormalize(z)))
    render = render_full
    print(f"Running on {DEVICE} | prior {args.prior} (epoch {ck['epoch']}) | AE {config['stats']['ae_ckpt']}")
    del ck

    _, heldout = split_by_patient(DATA_DIR)
    val_files, test_files = split_val_test(heldout)
    dataset = LocalZeroShotDataset(DATA_DIR, forward_op, files=val_files if args.split == "val" else test_files)
    indices = test_slice_indices(dataset, args.num_slices)
    lfs, hfs, names = [], [], []
    for n, idx in enumerate(indices):
        torch.manual_seed(n)  # same LF noise realisation as evaluate.py
        lf, hf = dataset[idx]
        lfs.append(lf)
        hfs.append(hf)
        names.append(dataset.files[idx])
    lf_all, hf_all = torch.stack(lfs).to(DEVICE), torch.stack(hfs).to(DEVICE)

    configs = [(None if s == "max" else float(s), float(l), float(x), int(st), int(it), r) for s, l, x, st, it, r in
               itertools.product(args.sigma_start.split(","), args.lam.split(","), args.xi.split(","),
                                 args.steps.split(","), args.inner.split(","), args.radius.split(","))]
    first_steps, first_inner = int(args.steps.split(",")[0]), int(args.inner.split(",")[0])
    outputs = {"lf": lf_all, "lf_encoder": []}
    if not args.skip_no_prior:
        outputs["no_prior"] = []
    num_fixed = len(outputs)
    config_keys = []
    for s0, lam, xi, st, it, r in configs:
        key = f"gs s{s0 if s0 is not None else 'max'} lam{lam:g} xi{xi:g} {st}x{it} R{r}"
        config_keys.append(key)
        outputs[key] = []
    times = {k: 0.0 for k in outputs}
    split_times = {k: {} for k in config_keys}
    trace_rows = []
    unc = {}  # config -> (per-pixel std over the samples, |error| of the first sample), first batch only

    # Accuracy of the truncated rendering windows: render(z) with radius R vs the exact renderer, on the start maps
    with torch.no_grad():
        z_check = norm.normalize(ae.encode(lf_all[:args.batch]))
        exact = render_full(z_check)
        for r in renderers:
            if r != "full":
                err = batch_psnr(make_render(r)(z_check), exact).mean().item()
                print(f"Rendering window R={r} ({(2 * int(r) + 1) ** 2} px per Gaussian vs "
                      f"{(2 * renderer.R + 1) ** 2}): PSNR to the exact render {err:.1f} dB")

    for b in range(0, len(names), args.batch):
        y, hf = lf_all[b:b + args.batch], hf_all[b:b + args.batch]
        with torch.no_grad():
            z_init = norm.normalize(ae.encode(y))  # encoder of HF images applied to the LF slice
            outputs["lf_encoder"].append(render(z_init).clamp(0, 1))
        if not args.skip_no_prior:
            t0 = sync_time()
            z_fit = data_step(z_init, z_init, y, A, render, sigma_n, 0.0, first_steps * first_inner, args.inner_lr)
            with torch.no_grad():
                outputs["no_prior"].append(render(z_fit).clamp(0, 1))
            times["no_prior"] += sync_time() - t0
        for (s0, lam, xi, st, it, r), key in zip(configs, config_keys):
            torch.manual_seed(1000 + b)
            t0 = sync_time()
            trace = [] if b == 0 else None
            out = reconstruct(y, z_init, prior, make_render(r), A, sigma_n,
                              s0 if s0 is not None else config["sigma_max"], lam, xi, st, it, args.inner_lr,
                              hf=hf, trace=trace, timing=split_times[key])
            times[key] += sync_time() - t0
            outputs[key].append(out)
            if trace:
                trace_rows += [{"config": key, **r} for r in trace]
            print(f"  slices {b}-{b + y.shape[0] - 1} | {key:<40} PSNR {batch_psnr(out, hf).mean():.2f} | "
                  f"{time.time() - t0:.0f}s", flush=True)
            if b == 0 and args.uncertainty > 1:
                samples = [out]
                for k in range(1, args.uncertainty):
                    torch.manual_seed(5000 + 100 * k)
                    samples.append(reconstruct(y, z_init, prior, make_render(r), A, sigma_n,
                                               s0 if s0 is not None else config["sigma_max"], lam, xi, st, it,
                                               args.inner_lr))
                unc[key] = (torch.stack(samples).std(dim=0), (out - hf).abs())
    for k in outputs:
        if isinstance(outputs[k], list):
            outputs[k] = torch.cat(outputs[k])

    # ---- metrics
    lpips_fn = load_lpips(DEVICE)
    dd = diffdeur_rows()
    rows = []
    for i, name in enumerate(names):
        hf = hf_all[i:i + 1]
        for k, imgs in outputs.items():
            img = imgs[i:i + 1]
            rows.append({"slice": name, "method": k, "psnr": psnr(img, hf), "ssim": ssim(img, hf),
                         "lpips": lpips_fn(img, hf) if lpips_fn else float("nan")})
        if name in dd:
            rows.append({"slice": name, "method": "DiffDeuR (eval_val_k1_cosine)", "psnr": float(dd[name]["psnr"]),
                         "ssim": float(dd[name]["ssim"]), "lpips": float(dd[name]["lpips"])})
    with open(f"{out_dir}/per_slice.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if trace_rows:
        with open(f"{out_dir}/trace.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(trace_rows[0]))
            writer.writeheader()
            writer.writerows(trace_rows)

    methods = list(dict.fromkeys(r["method"] for r in rows))
    lines = [f"GS-prior zero-shot reconstruction | {args.split} | {len(names)} slices | prior {args.prior} | "
             f"Adam lr {args.inner_lr} | batch {args.batch} slices | {DEVICE}",
             "gs <sigma_start> <lambda> <xi> <steps>x<Adam iters per step> R<rendering window half-width>",
             f"{'Method':<42} {'n':>3} {'PSNR':>15} {'SSIM':>17} {'LPIPS':>17} {'s/slice':>8}"]
    for meth in methods:
        r = [x for x in rows if x["method"] == meth]
        ms = {k: mean_std([x[k] for x in r]) for k in ("psnr", "ssim", "lpips")}  # NaN (no lpips) dropped
        sec = times.get(meth, float("nan")) / len(names)
        lines.append(f"{meth:<42} {len(r):>3} {ms['psnr'][0]:7.3f} +- {ms['psnr'][1]:5.3f} "
                     f"{ms['ssim'][0]:7.4f} +- {ms['ssim'][1]:6.4f} {ms['lpips'][0]:7.4f} +- {ms['lpips'][1]:6.4f} "
                     f"{sec:8.1f}")
    lines += ["", "Time per slice (amortised over the batch): prior (U-Net) vs data steps (rendering + A + Adam)"]
    for key in config_keys:
        t = split_times[key]
        lines.append(f"{key:<42} total {times[key] / len(names):6.2f} s | prior {t.get('prior', 0) / len(names):6.2f} s"
                     f" | data steps {t.get('data', 0) / len(names):6.2f} s")
    if dd and any(n in dd for n in names):
        lines.append("")
        for meth in methods[2:]:
            if meth.startswith("DiffDeuR"):
                continue
            wins = sum(next(x["psnr"] for x in rows if x["slice"] == n and x["method"] == meth) > float(dd[n]["psnr"])
                       for n in names if n in dd)
            lines.append(f"{meth}: higher PSNR than DiffDeuR on {wins}/{sum(n in dd for n in names)} slices")
    if unc:
        n_unc = next(iter(unc.values()))[0].shape[0]
        lines += ["", f"Uncertainty ({args.uncertainty} samples per slice, first {n_unc} slices): mean per-pixel std "
                      "between the samples (whole image / prostate crop), mean |error| of sample 1, and the "
                      "correlation between the std map and the |error| map (does the disagreement show where the "
                      "errors are?)"]
        for key, (sd, err) in unc.items():
            corr = torch.stack([torch.corrcoef(torch.stack([a.flatten(), e.flatten()]))[0, 1]
                                for a, e in zip(sd, err)]).mean().item()
            lines.append(f"{key:<42} std {sd.mean():.4f} | crop {sd[..., CROP[0], CROP[1]].mean():.4f} | "
                         f"|error| {err.mean():.4f} | corr(std, |error|) {corr:.2f}")
    summary = "\n".join(lines)
    print("\n" + summary)
    with open(f"{out_dir}/summary.txt", "w") as f:
        f.write(summary + "\n")

    # ---- figures: every method (full + crop) for the first slices
    keys = list(outputs)
    for i in range(min(args.num_figures, len(names))):
        panels = [(k, outputs[k][i]) for k in keys] + [("High-Field", hf_all[i])]
        fig, axes = plt.subplots(2, len(panels), figsize=(3.0 * len(panels), 6.2))
        for col, (k, img) in enumerate(panels):
            im = img.squeeze().cpu().numpy()
            title = k if k == "High-Field" else f"{k}\n{psnr(img[None], hf_all[i:i + 1]):.2f} dB"
            axes[0, col].imshow(im, cmap="gray", vmin=0, vmax=1)
            axes[0, col].set_title(title, fontsize=7)
            axes[1, col].imshow(im[CROP], cmap="gray", vmin=0, vmax=1)
        for ax in axes.flat:
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(f"{out_dir}/slice_{i:02d}.png", dpi=90, bbox_inches="tight")
        plt.close(fig)
    # ---- uncertainty figures (prostate crop): a row per configuration: output | std map | |error| map | HF
    if unc:
        n_fig = min(args.num_figures, next(iter(unc.values()))[0].shape[0])
        vmax = max(torch.quantile(sd[:n_fig, 0][:, CROP[0], CROP[1]].flatten().float(), 0.995).item()
                   for sd, _ in unc.values())
        for i in range(n_fig):
            fig, axes = plt.subplots(len(unc), 4, figsize=(10, 2.6 * len(unc)), squeeze=False)
            for row, (key, (sd, err)) in enumerate(unc.items()):
                panels = [(outputs[key][i, 0], "gray", 1, key), (sd[i, 0], "magma", vmax, "std between samples"),
                          (err[i, 0], "magma", 3 * vmax, "|sample - HF| (3x colour scale)"),
                          (hf_all[i, 0], "gray", 1, "High-Field")]
                for col, (img, cmap, vm, title) in enumerate(panels):
                    axes[row, col].imshow(img[CROP].cpu().numpy(), cmap=cmap, vmin=0, vmax=vm)
                    axes[row, col].set_title(title, fontsize=7)
            for ax in axes.flat:
                ax.axis("off")
            plt.tight_layout()
            plt.savefig(f"{out_dir}/uncertainty_{i:02d}.png", dpi=80, bbox_inches="tight")
            plt.close(fig)
    print(f"Saved {out_dir}/summary.txt, per_slice.csv, trace.csv, slice_XX.png"
          + (" and uncertainty_XX.png" if unc else ""))
