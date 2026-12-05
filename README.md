# Text_Clustering_Project

B 站「Bad Apple!!」影绘视频评论的主题聚类分析。目标是从 1233 条评论中找出可解释的讨论主题，并给出稳定的分簇结构与可视化结果。

## 数据

- 来源：B 站该视频的评论区，时间跨度 2009–2026 年
- 规模：清洗后 **1233 条**有效评论
- 年份分布极不均匀：2019 年 415 条、2021 年 477 条，两年占 72%；2009–2016 年合计仅 18 条

| 年份 | 2009 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 条数 | 2 | 1 | 2 | 9 | 2 | 20 | 42 | 415 | 146 | 477 | 62 | 43 | 8 | 3 | 1 |

> `Data/` 目录含评论原文与用户昵称，未纳入版本管理（见 `.gitignore`）。

## 环境

```
python 3.12
numpy / pandas / scipy / scikit-learn / jieba / matplotlib
transformers + torch（Qwen/Qwen3-Embedding-0.6B）
```

## 目录结构

```
Src/
├── cleaning/
│   ├── step1_text_pre_clean.py      # 正则清洗
│   └── step2_pre_clean_ritual.py    # 仪式词清洗
├── embedding/
│   └── step3_embedding.py           # Qwen3-Embedding-0.6B 向量化
├── clustering/
│   ├── prep_center.py               # 去中心化 + L2 归一化
│   ├── phase1_stability.py          # 一级：KMeans + 共识聚类
│   ├── for_phase2_intra_probe.py    # 探针：打印二分前后的 intra，用于定阈值
│   ├── phase2_bisect_atomic.py      # 二级：递归二分得到原子簇
│   └── phase3_cluster_loose_topics.py  # 杂块合并后的 K=5 域聚类
└── visualization/
    ├── plot_top10_topics.py         # TOP10 主题横向条形图
    ├── plot_cohesion_vs_size.py     # 簇内凝聚度 vs 规模
    ├── plot_topic_year_heatmap.py   # 主题 × 年份热力图
    └── plot_topic_year_stacked.py   # 年份主题构成 100% 堆叠图

Experiments/          # 各阶段产物（CSV / npy / PNG）
├── cleaning/         # 清洗留痕（删去的样本、复查清单）
├── embedding/        # 向量
├── clustering/
│   ├── 01_stability/
│   └── 02_interpretability/
│       ├── atomic/          # 23 个原子簇
│       ├── final_topics/    # 14 个最终主题
│       └── loose_topics/k5/ # 5 个杂谈域簇
└── visualization/    # 4 张图（PNG，300 dpi）
```

## 流程

### 1. 两级清洗

- **step1 正则清洗**：删签到/打卡类噪声、`[热词系列_x]`、纯数字与标点、刷屏内容；含「万/w/W」的数量表述保留。
- **step2 仪式词清洗**：清掉「签到×N」「打卡第 N 天」这类固定仪式模板，只保留实质内容 → `df_clean.pkl`（1233 条）。

### 2. 表示

- **向量化**：Qwen/Qwen3-Embedding-0.6B，1024 维。
- **去中心化**：减去全局均值向量后做 L2 归一化。**不做** PCA、白化、all-but-the-top，也不降维。
  - 原因：所有评论共享大量公共语境（问候、弹幕吐槽），减均值可削弱该共同方向；降维会破坏语义几何——实验中 UMAP 多种子 kNN 邻域 Jaccard 最高仅 0.699，未达 0.85，故放弃。
  - 也表示层未使用词频/TF-IDF：同一话题常由不同名词表达，且圈内有专门话术，稀疏词频无法覆盖语义。

### 3. 一级聚类（稳定性优先）

- KMeans 初始化 + **共识聚类**：bootstrap 抽样 R=20 次、每次 0.8 比例，累计共现矩阵后用 average-linkage 层次聚类定标签。
- 取 K=5，簇规模：**411 / 297 / 272 / 174 / 79**。
- 验收指标：簇级 Jaccard 保留率 ≥ 0.60。这一级只保证稳定，不追求语义漂亮。

### 4. 二级聚类（可解释性优先）

- 只让两个最大且最杂的簇（411、297）进入递归二分；272、174、79 本身可解释，直接作为原子簇。
- 停止条件（任一满足即停）：

| 参数 | 值 | 含义 |
|---|---|---|
| `MIN_BISECT` | 30 | 簇小于 30 条不再切 |
| `MIN` | 15 | 二分后出现小于 15 条的碎片则放弃该次拆分 |
| `T_PURE` | 0.40 | 簇内 intra 已达 0.40 视为同质，停止 |
| `STAB_TH` | 0.60 | 二分结果稳定性低于 0.60 则停止 |
| `depth` | 6 | 递归深度上限 |

- `intra` 定义：簇内成员到质心的平均余弦相似度（向量已归一化），越高越同质。
- 结果：**23 个原子簇**（15–272 条）。
- 说明：拆分判据最初用 silhouette，但其方向与目标相反（同质簇被判该拆、杂簇被判该停），改为 intra 阈值驱动。

### 5. 杂块再聚类

23 个原子簇中有 9 个 intra < 0.40 的「杂块」（63/57/51/46/39/37/31/17/16，共 357 条，272 条的校园块除外）。这些块内部无可分离子结构，继续二分只会产生碎片，于是合并后重做一次 K=5 全局聚类，得到 5 个话题域簇：97 / 85 / 85 / 56 / 34。

### 6. 合并为最终主题

按语义把 23 个原子簇与 5 个域簇合并成 **14 个主题**（合计 1233）：

| # | 主题 | 条数 | 占比 | 来源 |
|---|---|---|---|---|
| 01 | 东方向讨论 | 287 | 23.3% | atomic_01 + k5_c0 + atomic_19 |
| 02 | 校园/考试/生活 | 272 | 22.1% | atomic_00 |
| 03 | 视频传播、弹幕与观看体验 | 85 | 6.9% | k5_c1 |
| 04 | 闲聊生活 | 85 | 6.9% | k5_c2 |
| 05 | 考古与重温 | 81 | 6.6% | k5_c3 + atomic_22 + 21 + 17 |
| 06 | 点赞与评论互动 | 81 | 6.6% | atomic_02 |
| 07 | 播放量贺电与祝贺 | 79 | 6.4% | atomic_03 |
| 08 | 车车人的圈内情感与仪式 | 56 | 4.5% | k5_c4 |
| 09 | 节日祝福 | 52 | 4.2% | atomic_06 |
| 10 | 早晚安问候 | 47 | 3.8% | atomic_08 |
| 11 | 卡卡梗 | 34 | 2.8% | atomic_12 |
| 12 | Bad Apple | 30 | 2.4% | atomic_14 |
| 13 | B站与本家讨论 | 24 | 1.9% | atomic_15 |
| 14 | 华灯宴 | 20 | 1.6% | atomic_16 |

命名沿用圈内用法：`米娜桑/米娜` 为问候语；`ba` 在部分语境指 B 站而非 Bad Apple；`入站必刷` 不加斜杠；`本家` 指原投稿/原出处（相对抖音、N 站等外部传播）。

## 主要结论

- 主题结构为「两大 + 长尾」：东方向讨论与校园/考试/生活两类合计 559 条，占 45.4%；TOP10 覆盖 91.2%。
- 簇内凝聚度与规模无显著相关：Spearman ρ = −0.35，p = 0.11（n = 23）。真正决定 intra 的是话题类型——仪式化短句（华灯宴 0.760、卡卡梗 0.677、考古 0.643）高度同质，开放式闲聊（校园 0.307、情感仪式 0.261）偏低。
- 杂块重新聚类并未提升同质性：5 个域簇 intra 均值 0.287，低于原子簇均值 0.448，印证「357 条杂块本身缺乏可分子结构」的判断。
- 年份上呈结构迁移：2019 年东方向讨论占 31%、校园类 21%；2021 年东方向降到 16%、校园升到 26%；2022 年后长尾主题（早晚安、点赞互动、卡卡梗等）占比上升。2009–2016 年样本过少，占比不宜单独解读。

## 可视化

| 图 | 文件 | 说明 |
|---|---|---|
| TOP10 主题 | `Experiments/visualization/top10_topics.png` | 横向条形，红→黄渐变，无数字标注 |
| 凝聚度 vs 规模 | `Experiments/visualization/cohesion_vs_size.png` | 原子簇 + 域簇两类点，趋势线与相关系数 |
| 主题 × 年份热力图 | `Experiments/visualization/topic_year_heatmap.png` | 值为该年占比，色阶封顶 60% |
| 年份主题构成 | `Experiments/visualization/topic_year_stacked.png` | 每年 100% 堆叠，turbo 色板 |

图表脚本只读 `Experiments/` 下的 CSV，主题改名后重跑即可同步。

## 复现

1. 将原始评论放入 `Data/01_raw/`，按年份组织；
2. 依次运行 `Src/cleaning/step1_text_pre_clean.py` → `step2_pre_clean_ritual.py`；
3. 运行 `Src/embedding/step3_embedding.py` 生成向量；
4. 运行 `Src/clustering/prep_center.py` 做去中心化；
5. 运行 `phase1_stability.py` → `phase2_bisect_atomic.py` → `phase3_cluster_loose_topics.py`；
6. 运行 `Src/visualization/` 下各绘图脚本生成图片。

`for_phase2_intra_probe.py` 是阈值标定用的探针，仅在需要重新确定 `T_PURE` 时运行。
