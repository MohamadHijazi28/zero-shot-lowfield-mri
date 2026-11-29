import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

csv_path = "local_results/eval_main/per_slice.csv"

if not os.path.exists(csv_path):
    # search in local folder
    csv_path = "per_slice.csv"

df = pd.read_csv(csv_path)

method_mapping = {
    "lf": "Low-Field Input",
    "bm3d": "Bicubic + BM3D",
    "dps": "DPS",
    "diffdeur": "DiffDeuR (Ours)"
}
df["Method"] = df["method"].map(method_mapping)

order = ["Low-Field Input", "Bicubic + BM3D", "DPS", "DiffDeuR (Ours)"]

sns.set_theme(style="whitegrid", font_scale=1.1)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

palette = ["#8da0cb", "#fc8d62", "#66c2a5", "#e78ac3"]

# for PSNR
sns.boxplot(
    data=df, x="Method", y="psnr", order=order,
    ax=axes[0], palette=palette, width=0.5, showcaps=True
)
sns.stripplot(
    data=df, x="Method", y="psnr", order=order,
    ax=axes[0], color="black", alpha=0.3, jitter=0.15, size=5
)
axes[0].set_title("Reconstruction PSNR (dB)", fontsize=14, fontweight="bold", pad=12)
axes[0].set_xlabel("")
axes[0].set_ylabel("PSNR (dB)", fontsize=12)

# for SSIM
sns.boxplot(
    data=df, x="Method", y="ssim", order=order,
    ax=axes[1], palette=palette, width=0.5, showcaps=True
)
sns.stripplot(
    data=df, x="Method", y="ssim", order=order,
    ax=axes[1], color="black", alpha=0.3, jitter=0.15, size=5
)
axes[1].set_title("Structural Similarity Index (SSIM)", fontsize=14, fontweight="bold", pad=12)
axes[1].set_xlabel("")
axes[1].set_ylabel("SSIM", fontsize=12)

plt.tight_layout()
output_image_path = "local_results/metrics_boxplot.png"
plt.savefig(output_image_path, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"saved in this path : {output_image_path}")