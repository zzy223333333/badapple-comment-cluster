# 可视化：主题 × 年份 热力图（值 = 该年该主题的占比）
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TP = os.path.join(BASE, "Experiments", "clustering", "02_interpretability", "final_topics")
OUT = os.path.join(BASE, "Experiments", "visualization", "topic_year_heatmap.png")

summary = pd.read_csv(os.path.join(TP, "final_topics_summary.csv"), encoding="utf-8-sig")

# 逐主题读取，取 year 列，拼成长表
rows = []
for _, r in summary.iterrows():
    d = pd.read_csv(os.path.join(TP, r["文件"]), encoding="utf-8-sig")
    rows.append(pd.DataFrame({"主题": r["主题"], "year": d["year"]}))
df = pd.concat(rows, ignore_index=True)

years = sorted(df["year"].unique().astype(int).tolist())  # 只保留有样本的年份
topics = summary["主题"].tolist()

cnt = pd.crosstab(df["year"], df["主题"]).reindex(index=years, columns=topics).fillna(0)
n_by_year = cnt.sum(axis=1)
share = cnt.div(n_by_year, axis=0) * 100

data = share.values.T  # 行=主题，列=年份

fig, ax = plt.subplots(figsize=(12.6, 6.2), dpi=300)
cmap = plt.get_cmap("Blues").copy()

# 色阶上限压到 60%：否则个别 100% 的格子会把其余格子压成近白色
VMAX = 60
im = ax.imshow(data, aspect="auto", cmap=cmap, vmin=0, vmax=VMAX)

ax.set_xticks(range(len(years)))
ax.set_xticklabels(years, fontsize=8.6, color="#444444")
ax.set_yticks(range(len(topics)))
ax.set_yticklabels(topics, fontsize=9.2, color="#333333")
ax.tick_params(length=0)
for side in ax.spines.values():
    side.set_visible(False)

# 白色细线分隔单元格，避免浅色相邻格糊成一片
ax.set_xticks(np.arange(-0.5, len(years)), minor=True)
ax.set_yticks(np.arange(-0.5, len(topics)), minor=True)
ax.grid(which="minor", color="white", linewidth=1.2)
ax.tick_params(which="minor", length=0)

ax.set_title("主题分布随年份的变化", fontsize=15, fontweight="bold",
             loc="left", pad=14, color="#222222")

cbar = fig.colorbar(im, ax=ax, fraction=0.024, pad=0.015, extend="max")
cbar.set_label("当年占比（%）", fontsize=9.5)
cbar.ax.tick_params(labelsize=8.5, length=0)
cbar.outline.set_visible(False)

plt.tight_layout()
plt.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
print("saved:", OUT)
print("年份列:", years)
print("各年样本量:", n_by_year.to_dict())
