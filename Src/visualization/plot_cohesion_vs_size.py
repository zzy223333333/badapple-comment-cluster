# 可视化：簇内凝聚度（intra）与簇规模的关系（极简版，两类簇用颜色区分）
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ATOMIC = os.path.join(BASE, "Experiments", "clustering", "02_interpretability", "atomic", "atomic_manifest.csv")
K5 = os.path.join(BASE, "Experiments", "clustering", "02_interpretability", "loose_topics", "k5", "loose_k5_summary.csv")
OUT = os.path.join(BASE, "Experiments", "visualization", "cohesion_vs_size.png")

at = pd.read_csv(ATOMIC, encoding="utf-8-sig")
k5 = pd.read_csv(K5, encoding="utf-8-sig")

fig, ax = plt.subplots(figsize=(8.6, 5.6), dpi=300)

# 原子簇（蓝色圆点）
ax.scatter(at["size"], at["intra"], s=64, color="#3B6E8F",
           edgecolor="white", linewidth=0.8, zorder=3, label="原子簇")

# 二次划分得到的 5 个簇（橙色方块）
ax.scatter(k5["size"], k5["intra"], s=86, marker="s", color="#C97B4A",
           edgecolor="white", linewidth=0.8, zorder=4, label="杂谈域重新划分的 5 个簇")

# 趋势线：仅用来呈现“规模越大、凝聚度越低”的整体走向
x = at["size"].values.astype(float)
y = at["intra"].values.astype(float)
k, b = np.polyfit(x, y, 1)
xs = np.linspace(x.min(), x.max(), 100)
ax.plot(xs, k * xs + b, color="#3B6E8F", linewidth=1.4, alpha=0.45, zorder=2)

ax.set_xlabel("簇规模（条数）", fontsize=11)
ax.set_ylabel("簇内凝聚度 intra", fontsize=11)
ax.set_xlim(0, at["size"].max() * 1.06)
ax.set_ylim(0.2, 0.82)
ax.grid(color="#EDEDED", linewidth=0.8)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.tick_params(colors="#555555")

ax.legend(loc="upper right", frameon=False, fontsize=9.5)
ax.set_title("簇内凝聚度与规模的关系", fontsize=15, fontweight="bold",
             loc="left", pad=14, color="#222222")

rho, p = spearmanr(at["size"], at["intra"])
ax.text(0.985, 0.03, f"Spearman ρ = {rho:.2f}  p = {p:.2f}（p > 0.05）",
        transform=ax.transAxes, fontsize=9.5, color="#555555", ha="right")

plt.tight_layout()
plt.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
print("saved:", OUT)
