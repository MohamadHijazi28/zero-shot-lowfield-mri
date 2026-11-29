"""Report tables and charts from the saved evaluation CSVs (no GPU needed). Everything goes to report/.

    python make_report.py

Test set (final, run once): local_results/eval_test_baselines + eval_test_ours (100 slices, 25 patients)
Validation journey:         local_results/eval_val_* (30 slices, 10 patients)
"""
import os
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

R = "local_results"
OUT = "report"
METRICS = [("psnr", "PSNR (dB)", "higher is better"), ("ssim", "SSIM", "higher is better"),
           ("lpips", "LPIPS", "lower is better")]

# Colour by group (reference palette, first three categorical slots: validated all-pairs; aqua < 3:1 on the
# surface, so every mark is also labelled on the axis or directly). Context methods are muted grey.
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
OURS, DPS_C, ORIG = "#2a78d6", "#eb6834", "#1baf7a"

# key: (label, csv folder, method in that csv, colour)
METHODS = {
    "lf": ("Low-field input", "eval_test_baselines", "lf", MUTED),
    "bm3d": ("Bicubic+BM3D", "eval_test_baselines", "bm3d", MUTED),
    "dps": ("DPS", "eval_test_baselines", "dps", DPS_C),
    "pe": ("DiffDeuR (original)", "eval_test_baselines", "diffdeur", ORIG),
    "grid": ("Ours: fidelity", "eval_test_ours", "diffdeur", OURS),
    "tex005": ("Ours: balanced", "eval_test_ours", "diffdeur+tex_s0.05_a1.0", OURS),
    "tex01": ("Ours: perceptual", "eval_test_ours", "diffdeur+tex_s0.1_a1.0", OURS),
}
SETTINGS = {
    "grid": "multi-resolution grid INR, posterior mean of 3 samples",
    "tex005": "fidelity + texture injection above 0.2 cyc/px, sigma 0.05, alpha 1",
    "tex01": "fidelity + texture injection above 0.2 cyc/px, sigma 0.1, alpha 1",
}


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def load_test():
    frames = {}
    for key, (_, folder, method, _) in METHODS.items():
        df = pd.read_csv(f"{R}/{folder}/per_slice.csv")
        frames[key] = df[df.method == method].set_index("slice")[["psnr", "ssim", "lpips"]]
    slices = frames["lf"].index
    assert all(set(f.index) == set(slices) for f in frames.values()), "runs do not cover the same slices"
    return {k: f.loc[slices] for k, f in frames.items()}


def paired(a, b):
    """Patient-level paired comparison (slices of one patient are not independent)."""
    d = a - b
    per_patient = d.groupby(d.index.str.split("_").str[0]).mean()
    out = {}
    for k in ("psnr", "ssim", "lpips"):
        better = (per_patient[k] < 0) if k == "lpips" else (per_patient[k] > 0)
        out[k] = (d[k].mean(), int(better.sum()), len(per_patient), wilcoxon(per_patient[k]).pvalue)
    return out


def tables(T):
    n_slices, n_pat = len(T["lf"]), T["lf"].index.str.split("_").str[0].nunique()
    rows = []
    for key, (label, *_rest) in METHODS.items():
        f = T[key]
        rows.append({"method": label, **{f"{k}_mean": f[k].mean() for k in ("psnr", "ssim", "lpips")},
                     **{f"{k}_std": f[k].std() for k in ("psnr", "ssim", "lpips")}})
    pd.DataFrame(rows).to_csv(f"{OUT}/results_test.csv", index=False, float_format="%.4f")

    best = {k: (max if k != "lpips" else min)(r[f"{k}_mean"] for r in rows) for k in ("psnr", "ssim", "lpips")}
    fmt = lambda r, k, d: (f"**{r[f'{k}_mean']:.{d}f}**" if np.isclose(r[f"{k}_mean"], best[k]) else
                           f"{r[f'{k}_mean']:.{d}f}") + f" ± {r[f'{k}_std']:.{d}f}"
    md = [f"# Final results - test set ({n_slices} slices, {n_pat} held-out patients)", "",
          "Simulated low-field data (2x downsampling + Gaussian PSF + noise sigma 0.02) from ProstateX T2 slices. "
          "Mean ± std over slices; **bold** = best. PSNR / SSIM: higher is better; LPIPS: lower is better.", "",
          "| Method | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |", "|---|---|---|---|"]
    md += [f"| {r['method']} | {fmt(r, 'psnr', 2)} | {fmt(r, 'ssim', 4)} | {fmt(r, 'lpips', 4)} |" for r in rows]
    md += ["", "Our settings:"] + [f"- **{METHODS[k][0]}**: {v}" for k, v in SETTINGS.items()]

    md += ["", "## Paired comparisons (patient level)", "",
           "Δ = mean difference over slices. 'Better' = number of patients whose mean improved. "
           "p = Wilcoxon signed-rank test on the per-patient means.", "",
           "| Comparison | Δ PSNR | Δ SSIM | Δ LPIPS |", "|---|---|---|---|"]
    for a, b in [("grid", "pe"), ("tex01", "pe"), ("grid", "dps"), ("tex005", "dps"), ("tex01", "dps"),
                 ("pe", "dps")]:
        st = paired(T[a], T[b])
        cell = lambda k, d: (f"{st[k][0]:+.{d}f} (better {st[k][1]}/{st[k][2]}, p={st[k][3]:.0e})")
        md.append(f"| {METHODS[a][0]} vs {METHODS[b][0]} | {cell('psnr', 2)} | {cell('ssim', 4)} | "
                  f"{cell('lpips', 4)} |")
    with open(f"{OUT}/results_test.md", "w", encoding="utf8") as f:
        f.write("\n".join(md) + "\n")


def boxplots(T):
    keys = list(METHODS)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), facecolor=SURFACE)
    rng = np.random.default_rng(0)
    for ax, (k, label, note) in zip(axes, METRICS):
        style(ax)
        data = [T[key][k].values for key in keys]
        bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False,
                        medianprops=dict(color=INK, lw=1.5), whiskerprops=dict(color=INK2, lw=1),
                        capprops=dict(color=INK2, lw=1))
        for patch, key in zip(bp["boxes"], keys):
            patch.set(facecolor=METHODS[key][3], alpha=0.35, edgecolor=METHODS[key][3], lw=1.5)
        for x, (vals, key) in enumerate(zip(data, keys), start=1):
            ax.scatter(x + rng.uniform(-0.15, 0.15, len(vals)), vals, s=8, color=METHODS[key][3], alpha=0.45, lw=0)
        short = {"lf": "Low-field\ninput", "bm3d": "Bicubic\n+BM3D", "pe": "DiffDeuR\n(original)"}
        ax.set_xticks(range(1, len(keys) + 1), [short.get(key, METHODS[key][0].replace(": ", ":\n")) for key in keys],
                      rotation=0, fontsize=8)
        ax.set_title(f"{label}  ({note})", fontsize=11, color=INK, loc="left")
    fig.suptitle(f"Test set: {len(T['lf'])} slices, {T['lf'].index.str.split('_').str[0].nunique()} patients",
                 color=INK2, fontsize=10, x=0.01, ha="left")
    plt.tight_layout()
    plt.savefig(f"{OUT}/metrics_boxplot_test.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def tradeoff(T):
    fig, ax = plt.subplots(figsize=(8, 5.6), facecolor=SURFACE)
    style(ax)
    ax.grid(axis="x", color=GRID, lw=0.8)
    pts = {k: (T[k]["psnr"].mean(), T[k]["lpips"].mean()) for k in METHODS}
    ours = ["grid", "tex005", "tex01"]
    ax.plot([pts[k][0] for k in ours], [pts[k][1] for k in ours], color=OURS, lw=2, zorder=2)
    # (dx, dy in points, horizontal alignment); the y axis is inverted, so dy > 0 is towards lower LPIPS
    offsets = {"lf": (8, -4, "left"), "bm3d": (8, -4, "left"), "dps": (-8, -14, "right"),
               "pe": (-8, -14, "right"), "grid": (0, -18, "right"), "tex005": (0, 10, "center"),
               "tex01": (0, 10, "center")}
    for k, (x, y) in pts.items():
        dx, dy, ha = offsets[k]
        ax.scatter(x, y, s=70, color=METHODS[k][3], edgecolor=SURFACE, lw=2, zorder=3)
        ax.annotate(METHODS[k][0], (x, y), textcoords="offset points", xytext=(dx, dy), fontsize=9, color=INK,
                    ha=ha, va="center")
    ax.set_xlabel("PSNR (dB)  →  more faithful", color=INK2)
    ax.set_ylabel("LPIPS  ↓  looks more like high-field", color=INK2)
    ax.set_title("Fidelity vs perceptual quality (test set)", color=INK, loc="left", fontsize=12)
    ax.invert_yaxis()  # up = better on both axes
    plt.tight_layout()
    plt.savefig(f"{OUT}/tradeoff_test.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def journey():
    """What each step did, on the same 30 validation slices, relative to the original DiffDeuR."""
    curve = pd.read_csv(f"{R}/eval_val_avg4/ensemble_curve.csv")
    base = curve[(curve.method == "diffdeur") & (curve.k == 1)].set_index("slice")
    dps = curve[(curve.method == "dps") & (curve.k == 1)].set_index("slice")
    grid = pd.read_csv(f"{R}/eval_val_grid_avg3/ensemble_curve.csv")
    tex = pd.read_csv(f"{R}/eval_val_tex/per_slice.csv")
    gff = pd.read_csv(f"{R}/eval_val_gff2/per_slice.csv")
    steps = [
        ("Average 4 samples (original INR)", curve[(curve.method == "diffdeur") & (curve.k == 4)]),
        ("Random Fourier-feature INR", gff[gff.method == "diffdeur"]),
        ("Grid INR (1 sample)", grid[grid.k == 1]),
        ("Grid INR, average of 3 = Ours: fidelity", grid[grid.k == 3]),
        ("+ texture sigma 0.05 = Ours: balanced", tex[tex.method == "diffdeur+tex_s0.05_a1.0"]),
        ("+ texture sigma 0.1 = Ours: perceptual", tex[tex.method == "diffdeur+tex_s0.1_a1.0"]),
        ("DPS (reference)", dps.reset_index()),
    ]
    rows = []
    for name, df in steps:
        df = df.set_index("slice").loc[base.index]
        rows.append((name, (df.psnr - base.psnr).mean(), (df.lpips - base.lpips).mean()))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), facecolor=SURFACE, sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, col, title in ((axes[0], 1, "Δ PSNR (dB)  →  more faithful"),
                           (axes[1], 2, "Δ LPIPS  ←  looks more like high-field")):
        style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, lw=0.8)
        vals = [r[col] for r in rows]
        colors = [DPS_C if r[0].startswith("DPS") else (OURS if "Ours" in r[0] else MUTED) for r in rows]
        ax.barh(y, vals, height=0.55, color=colors)
        ax.axvline(0, color=INK2, lw=1)
        for yi, v in zip(y, vals):
            ax.annotate(f"{v:+.2f}" if col == 1 else f"{v:+.3f}", (v, yi), textcoords="offset points",
                        xytext=(5 if v >= 0 else -5, 0), va="center", ha="left" if v >= 0 else "right",
                        fontsize=8.5, color=INK2)
        ax.set_title(title, color=INK, loc="left", fontsize=11)
        lo, hi = min(vals + [0]), max(vals + [0])
        ax.set_xlim(lo - 0.25 * (hi - lo), hi + 0.25 * (hi - lo))
    axes[0].set_yticks(y, [r[0] for r in rows], fontsize=9)
    fig.suptitle("Each step vs the original DiffDeuR (30 validation slices, same seeds)", color=INK2, fontsize=10,
                 x=0.01, ha="left")
    plt.tight_layout()
    plt.savefig(f"{OUT}/steps_validation.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    T = load_test()
    tables(T)
    boxplots(T)
    tradeoff(T)
    journey()
    for src, dst in [(f"{R}/spectrum/spectrum.png", "spectrum_analysis_val.png"),
                     (f"{R}/spectrum/summary.txt", "spectrum_analysis_val.txt"),
                     (f"{R}/texture/tradeoff.png", "texture_sweep_val.png")]:
        if os.path.exists(src):
            shutil.copy(src, f"{OUT}/{dst}")
    print(f"Wrote {OUT}/results_test.md")
    print("Saved:", sorted(os.listdir(OUT)))
