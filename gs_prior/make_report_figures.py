"""Report figures for Way 1 (GS-space prior) from the result folders in local_results/.

    python gs_prior/make_report_figures.py

Reads eval_test_k1_cosine, gs_recon_final_test (test, 100 slices), eval_val_k1_cosine, gs_recon_final_val
(val, 30 slices), gs_recon_sweep1/2 (noise level, 8 val slices), gs_recon_speed_b1 (single-slice time),
gs_prior_g96/samples_epoch0210.png and the slice / uncertainty figures. Writes report/gs_prior/fig*.png.
"""
import os
import re
import csv
import statistics

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

R = "local_results"
OUT = "report/gs_prior"
# Light, print-friendly: neutral grey for the LF input, then categorical slots 1-2 of the reference palette
COL = {"lf": "#9c9c9c", "dd": "#257de0", "gs": "#f47230"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.edgecolor": "#bdbdbd", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": "white"})


def per_slice(path, method):
    with open(path) as f:
        return {r["slice"]: {k: float(r[k]) for k in ("psnr", "ssim", "lpips")}
                for r in csv.DictReader(f) if r["method"] == method}


def gs_method(path):
    with open(path) as f:
        return next(r["method"] for r in csv.DictReader(f) if r["method"].startswith("gs"))


def mean(d, k):
    return statistics.mean(v[k] for v in d.values())


def save(fig, name):
    fig.savefig(f"{OUT}/{name}", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("saved", f"{OUT}/{name}")


def panels(path, thresh=245, min_frac=0.5):
    """Bounding boxes (x0, y0, x1, y1) of the image panels of a matplotlib grid figure (dark, dense regions)."""
    g = np.asarray(Image.open(path).convert("L"))
    dark = g < thresh

    def runs(mask):
        out, start = [], None
        for i, v in enumerate(list(mask) + [False]):
            if v and start is None:
                start = i
            elif not v and start is not None:
                if i - start > 20:
                    out.append((start, i))
                start = None
        return out
    rows = runs(dark.mean(1) > min_frac * 0.5)
    boxes = []
    for y0, y1 in rows:
        for x0, x1 in runs(dark[y0:y1].mean(0) > min_frac):
            boxes.append((x0, y0, x1, y1))
    return boxes


def crop_zoom(img):
    """The prostate crop used everywhere (rows 96-192, cols 80-176 of 256), relative to the panel."""
    w, h = img.size
    return img.crop((int(w * 80 / 256), int(h * 96 / 256), int(w * 176 / 256), int(h * 192 / 256)))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)

    # ---------------- test data
    t_dd = per_slice(f"{R}/eval_test_k1_cosine/per_slice.csv", "diffdeur")
    t_lf = per_slice(f"{R}/eval_test_k1_cosine/per_slice.csv", "lf")
    t_gs = per_slice(f"{R}/gs_recon_final_test/per_slice.csv", gs_method(f"{R}/gs_recon_final_test/per_slice.csv"))
    names = [("Low-field\ninput", t_lf, "lf"), ("DiffDeuR", t_dd, "dd"), ("GS-prior\n(ours)", t_gs, "gs")]

    # Fig 1: the three metrics on the test set
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, (k, title, fmt) in zip(axes, [("psnr", "PSNR (dB)  -  higher is better", "{:.2f}"),
                                          ("ssim", "SSIM  -  higher is better", "{:.3f}"),
                                          ("lpips", "LPIPS  -  lower is better", "{:.3f}")]):
        vals = [mean(d, k) for _, d, _ in names]
        bars = ax.bar([n for n, _, _ in names], vals, color=[COL[c] for _, _, c in names], width=0.6,
                      edgecolor="white", linewidth=2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", fontsize=9,
                    color=TEXT)
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, max(vals) * 1.15)
    fig.suptitle("Test set (100 slices, unseen patients): basic versions, one sample, no texture step",
                 fontsize=11, x=0.01, ha="left", color=TEXT)
    plt.tight_layout()
    save(fig, "fig1_test_metrics.png")

    # Fig 2: per slice, every test slice (GS-prior vs DiffDeuR)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, k, title, better in [(axes[0], "psnr", "PSNR (dB) per slice", "below"),
                                 (axes[1], "lpips", "LPIPS per slice (lower is better)", "below")]:
        x = np.array([t_dd[s][k] for s in t_gs])
        y = np.array([t_gs[s][k] for s in t_gs])
        lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
        pad = (hi - lo) * 0.05
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=TEXT2, lw=1, ls="--", zorder=1)
        ax.scatter(x, y, s=22, color=COL["gs"], edgecolor="white", linewidth=0.8, zorder=2)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect("equal")
        ax.set_xlabel("DiffDeuR")
        ax.set_ylabel("GS-prior (ours)")
        ax.set_title(title, fontsize=10, loc="left")
        wins = int((y > x).sum()) if k == "psnr" else int((y < x).sum())
        msg = (f"GS-prior higher on {wins}/{len(x)} slices" if k == "psnr"
               else f"GS-prior better on {wins}/{len(x)} slices")
        ax.text(0.03, 0.95, msg + "\n(dashed line: equal)", transform=ax.transAxes, va="top", fontsize=9,
                color=TEXT)
    fig.suptitle("Every test slice: each dot is one slice", fontsize=11, x=0.01, ha="left")
    plt.tight_layout()
    save(fig, "fig2_test_per_slice.png")

    # Fig 3: speed
    sp = open(f"{R}/gs_recon_speed_b1/summary.txt").read()
    gs_single = float(re.search(r"total\s+([\d.]+) s", sp).group(1))
    gs_batch = float(re.search(r"total\s+([\d.]+) s", open(f"{R}/gs_recon_final_test/summary.txt").read()).group(1))
    dd_time = float(re.search(r"DiffDeuR .*?([\d.]+)\s*$", open(f"{R}/eval_test_k1_cosine/summary.txt").read(),
                              re.M).group(1))
    rows = [("DiffDeuR (one slice)", dd_time, COL["dd"]), ("GS-prior (one slice)", gs_single, COL["gs"]),
            ("GS-prior (8 slices together)", gs_batch, COL["gs"])]
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.barh([r[0] for r in rows][::-1], [r[1] for r in rows][::-1], color=[r[2] for r in rows][::-1], height=0.55,
            edgecolor="white", linewidth=2)
    for i, (n, v, _) in enumerate(rows[::-1]):
        extra = "" if n.startswith("DiffDeuR") else f"   (x{dd_time / v:.1f} faster)"
        ax.text(v, i, f"  {v:.1f} s{extra}", va="center", fontsize=9, color=TEXT)
    ax.set_xlabel("seconds per slice (one GPU)")
    ax.set_xlim(0, dd_time * 1.45)
    ax.grid(axis="y", visible=False)
    ax.set_title("Reconstruction time per slice  -  shorter is better", fontsize=10, loc="left")
    plt.tight_layout()
    save(fig, "fig3_speed.png")

    # Fig 4: perception-distortion map (val, 30 slices, all methods on the same slices and LF noise)
    v_csv = f"{R}/eval_val_k1_cosine/per_slice.csv"
    pts = [("Low-field input", per_slice(v_csv, "lf"), COL["lf"], "o"),
           ("DiffDeuR", per_slice(v_csv, "diffdeur"), COL["dd"], "o"),
           ("DiffDeuR + texture 0.05", per_slice(v_csv, "diffdeur+tex_s0.05_a1.0"), COL["dd"], "^"),
           ("DiffDeuR + texture 0.1", per_slice(v_csv, "diffdeur+tex_s0.1_a1.0"), COL["dd"], "s"),
           ("GS-prior (ours)", per_slice(f"{R}/gs_recon_final_val/per_slice.csv",
                                         gs_method(f"{R}/gs_recon_final_val/per_slice.csv")), COL["gs"], "*")]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    offsets = {"Low-field input": (8, -4), "DiffDeuR": (-8, 8), "DiffDeuR + texture 0.05": (10, -4),
               "DiffDeuR + texture 0.1": (-12, -4), "GS-prior (ours)": (6, 16)}
    for n, d, c, m in pts:
        x, y = mean(d, "psnr"), mean(d, "lpips")
        ax.scatter(x, y, s=260 if m == "*" else 110, color=c, marker=m, edgecolor="white", linewidth=1.5, zorder=3)
        dx, dy = offsets[n]
        ax.annotate(n, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=9, color=TEXT,
                    ha="right" if dx < 0 else "left")
    ax.set_ylim(0.37, 0.07)  # inverted: up = more realistic
    ax.set_xlabel("PSNR (dB): fidelity to the true image  ->  better")
    ax.set_ylabel("LPIPS: perceptual difference  (up = looks more real)")
    ax.annotate("", xy=(0.92, 0.55), xytext=(0.72, 0.35), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="->", color=TEXT2, lw=1.5))
    ax.text(0.70, 0.36, "better:\nsharper and more faithful", transform=ax.transAxes, fontsize=9, color=TEXT2,
            ha="right", va="center")
    ax.set_title("Fidelity vs. realism (validation, 30 slices)", fontsize=10, loc="left")
    plt.tight_layout()
    save(fig, "fig4_fidelity_vs_realism.png")

    # Fig 5: effect of the starting noise level (8 val slices, lambda 0.3, xi 0.5)
    s1 = open(f"{R}/gs_recon_sweep1/summary.txt").read()
    s2 = open(f"{R}/gs_recon_sweep2/summary.txt").read()
    levels, psnr_v, lpips_v, std_v = [], [], [], []
    for lvl, txt, pat in [("0.5", s1, r"gs_prior s0\.5 lam0\.3 xi0\.5"), ("1", s1, r"gs_prior s1\.0 lam0\.3 xi0\.5"),
                          ("2", s2, r"gs s2\.0 lam0\.3 xi0\.5 100x20 R5"), ("4", s2, r"gs s4\.0 lam0\.3 xi0\.5 100x20 R5"),
                          ("8", s2, r"gs s8\.0 lam0\.3 xi0\.5 100x20 R5"),
                          ("max\n(pure noise)", s2, r"gs smax lam0\.3 xi0\.5 100x20 R5")]:
        m = re.search(pat + r"\s+8\s+([\d.]+) \+- [\d.]+\s+([\d.]+) \+- [\d.]+\s+([\d.]+)", txt)
        levels.append(lvl)
        psnr_v.append(float(m.group(1)))
        lpips_v.append(float(m.group(3)))
        u = re.search(pat + r"\s+std ([\d.]+)", txt)
        std_v.append(float(u.group(1)) if u else np.nan)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    xs = np.arange(len(levels))
    for ax, vals, title in [(axes[0], psnr_v, "PSNR (dB)  -  higher is better"),
                            (axes[1], lpips_v, "LPIPS  -  lower is better"),
                            (axes[2], std_v, "Disagreement between samples\n(how much is invented)  -  lower = safer")]:
        ax.axvspan(1.6, 2.4, color=COL["gs"], alpha=0.12, lw=0)
        ok = ~np.isnan(np.array(vals, dtype=float))
        ax.plot(xs[ok], np.array(vals)[ok], color=COL["gs"], lw=2, marker="o", ms=8, markeredgecolor="white",
                markeredgewidth=1.5)
        ax.set_xticks(xs)
        ax.set_xticklabels(levels, fontsize=8)
        ax.set_xlabel("starting noise level")
        ax.set_title(title, fontsize=10, loc="left")
    for ax, ypos in zip(axes, (0.02, 0.02, 0.97)):  # away from the curve
        ax.text(2, ypos, "chosen", transform=ax.get_xaxis_transform(), ha="center",
                va="bottom" if ypos < 0.5 else "top", fontsize=8, color=TEXT2)
    axes[2].text(0.5, 0.5, "not\nmeasured", transform=axes[2].get_xaxis_transform(), ha="center", va="center",
                 fontsize=8, color=TEXT2)
    fig.suptitle("Starting noise level: more noise sharpens up to a point, then invents more and loses fidelity "
                 "(8 validation slices)", fontsize=11, x=0.01, ha="left")
    plt.tight_layout()
    save(fig, "fig5_noise_level.png")

    # Fig 6: visual comparison on test slices (panels cropped from the evaluation figures)
    sl = [0, 1, 2]
    fig, axes = plt.subplots(2 * len(sl), 4, figsize=(11, 5.6 * len(sl)))
    for r, i in enumerate(sl):
        dd_boxes = panels(f"{R}/eval_test_k1_cosine/slice_{i:02d}.png")  # LF, DiffDeuR, HF
        gs_boxes = panels(f"{R}/gs_recon_final_test/slice_{i:02d}.png")  # lf, lf_enc, gs, HF (full row first)
        dd_img = Image.open(f"{R}/eval_test_k1_cosine/slice_{i:02d}.png").convert("RGB")
        gs_img = Image.open(f"{R}/gs_recon_final_test/slice_{i:02d}.png").convert("RGB")
        gs_sorted = sorted(gs_boxes, key=lambda b: (b[1], b[0]))
        gs_full, gs_zoom = gs_sorted[:4], gs_sorted[4:8]  # lf, lf_encoder, GS-prior, HF; the zoom row below
        ims = [dd_img.crop(dd_boxes[0]), dd_img.crop(dd_boxes[1]), gs_img.crop(gs_full[2]), dd_img.crop(dd_boxes[2])]
        # Zooms at >= native resolution: the GS figure's own zoom row (LF, GS-prior, HF), DiffDeuR from its full panel
        zooms = [gs_img.crop(gs_zoom[0]), crop_zoom(ims[1]), gs_img.crop(gs_zoom[2]), gs_img.crop(gs_zoom[3])]
        titles = ["Low-field input", "DiffDeuR", "GS-prior (ours)", "High-field (truth)"]
        for c, (im, zm, t) in enumerate(zip(ims, zooms, titles)):
            axes[2 * r, c].imshow(im)
            axes[2 * r, c].set_title(t, fontsize=10)
            axes[2 * r + 1, c].imshow(zm)
        axes[2 * r + 1, 0].set_ylabel("zoom: prostate", fontsize=9)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for sp_ in ax.spines.values():
            sp_.set_visible(False)
    plt.tight_layout()
    save(fig, "fig6_visual_test.png")

    # Fig 7: samples from the prior (it learned the anatomy from HF Gaussian maps only)
    Image.open(f"{R}/gs_prior_g96/samples_epoch0210.png").convert("RGB").save(f"{OUT}/fig7_prior_samples.png")
    print("saved", f"{OUT}/fig7_prior_samples.png")

    # Fig 8: uncertainty maps for the four noise levels (rows lambda 0.3, xi 0.5 of the sweep2 figure)
    path = f"{R}/gs_recon_sweep2/uncertainty_00.png"
    img = Image.open(path).convert("RGB")
    boxes = sorted(panels(path, min_frac=0.3), key=lambda b: (b[1], b[0]))
    rows_ = [boxes[i:i + 4] for i in range(0, len(boxes), 4)]
    pick = [(2, "start noise 2 (chosen)"), (6, "start noise 4"), (10, "start noise 8"), (14, "pure noise")]
    fig, axes = plt.subplots(len(pick), 3, figsize=(8, 2.9 * len(pick)))
    for r, (ri, label) in enumerate(pick):
        row = rows_[ri]
        for c, (bi, t) in enumerate([(0, "GS-prior output"), (1, "where samples disagree\n(invented detail)"),
                                     (3, "High-field (truth)")]):
            axes[r, c].imshow(img.crop(row[bi]))
            if r == 0:
                axes[r, c].set_title(t, fontsize=10)
        axes[r, 0].set_ylabel(label, fontsize=10)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for sp_ in ax.spines.values():
            sp_.set_visible(False)
    fig.suptitle("Uncertainty (prostate zoom, 4 samples): bright = the samples disagree", fontsize=11,
                 x=0.01, ha="left")
    plt.tight_layout()
    save(fig, "fig8_uncertainty.png")
