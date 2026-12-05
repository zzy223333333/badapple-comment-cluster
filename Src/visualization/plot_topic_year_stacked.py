# 可视化：各年份主题构成（100% 堆叠柱状图）
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TP = os.path.join(BASE, "Experiments", "clustering", "02_interpretability", "final_topics")
OUT = os.path.join(BASE, "Experiments", "visualization", "topic_year_stacked.png")

summary = pd.read_csv(os.path.join(TP, "final_topics_summary.csv"), encoding="utf-8-sig")

rows = []
for _, r in summary.iterrows():
    d = pd.read_csv(os.path.join(TP, r["文件"]), encoding="utf-8-sig")
    rows.append(pd.DataFrame({"主题": r["主题"], "year": d["year"]}))
df = pd.concat(rows, ignore_index=True)

years = sorted(df["year"].unique().astype(int).tolist())
topics = summary["主题"].tolist()

cnt = pd.crosstab(df["year"], df["主题"]).reindex(index=years, columns=topics).fillna(0)
n_by_year = cnt.sum(axis=1)
share = cnt.div(n_by_year, axis=0) * 100

# 14 类主题使用 turbo 色板（色相按主题总量降序均分）
COLORS = [matplotlib.colors.to_hex(c) for c in plt.cm.turbo(np.linspace(0.03, 0.97, len(topics)))]

fig, ax = plt.subplots(figsize=(12.8, 6.4), dpi=300)
bottom = np.zeros(len(years))
for i, t in enumerate(topics):
    vals = share[t].values
    ax.bar(range(len(years)), vals, bottom=bottom, width=0.78,
           color=COLORS[i % len(COLORS)], edgecolor="white", linewidth=0.6)
    bottom += vals

ax.set_xticks(range(len(years)))
ax.set_xticklabels(years, fontsize=8.6, color="#444444")
ax.set_ylim(0, 100)
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_yticklabels(["0", "25", "50", "75", "100"], fontsize=9, color="#444444")
ax.set_ylabel("主题占比（%）", fontsize=10.5)
ax.tick_params(length=0)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.grid(axis="y", color="#EDEDED", linewidth=0.8)
ax.set_axisbelow(True)

ax.set_title("各年份评论的主题构成", fontsize=15,
             fontweight="bold", loc="left", pad=14, color="#222222")

handles = [Patch(facecolor=COLORS[i % len(COLORS)], label=t) for i, t in enumerate(topics)]
ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5),
          frameon=False, fontsize=8.6, handlelength=1.1, handleheight=1.1,
          labelspacing=0.55)

plt.tight_layout()
plt.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
print("saved:", OUT)
print("各年样本量:", n_by_year.to_dict())
