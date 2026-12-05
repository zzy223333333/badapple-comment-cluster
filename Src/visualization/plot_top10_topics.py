# 可视化：TOP10 主题横向条形图（数据源：final_topics_summary.csv）
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(BASE, "Experiments", "clustering", "02_interpretability", "final_topics", "final_topics_summary.csv")
OUT = os.path.join(BASE, "Experiments", "visualization", "top10_topics.png")

# 中文字体
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

df = pd.read_csv(SRC, encoding="utf-8-sig")
total = int(df["条数"].sum())

top10 = df.head(10).copy()

# 渐变色：排名越靠前越红，越靠后越黄
_grad = matplotlib.colors.LinearSegmentedColormap.from_list("red_yellow", ["#C0392B", "#F2C14E"])

labels = top10["主题"].tolist()
values = top10["条数"].tolist()
colors = [_grad(i / (len(labels) - 1)) for i in range(len(labels))]

fig, ax = plt.subplots(figsize=(12, 6.2), dpi=300)
y = list(range(len(labels)))
ax.barh(y, values, color=colors, height=0.68, edgecolor="white", linewidth=0.8)

ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=11)
ax.invert_yaxis()  # 最大项在最上方
ax.set_xlim(0, max(values) * 1.06)
ax.set_xlabel("评论条数", fontsize=11)
ax.set_ylabel("")

# 背景与网格
ax.set_facecolor("white")
ax.grid(axis="x", color="#E6E6E6", linewidth=0.8)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.spines["left"].set_color("#999999")
ax.spines["bottom"].set_color("#999999")
ax.tick_params(axis="y", length=0)

ax.set_title("Bad Apple 评论主题 TOP10", fontsize=17, fontweight="bold",
             loc="left", pad=16, color="#222222")

plt.tight_layout()
plt.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
print("saved:", OUT)
print("合计:", total, "| TOP10:", int(sum(top10["条数"])))
