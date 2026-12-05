# 阶段1.5：中心化前后相似度分布对比 + 区分度检查
# 只做这一步：验证"减去全局均值 + 重新 L2 归一化"是否真的把各向异性压掉、拉开结构
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.path.join(PROJECT_ROOT, "Data")
EXP = os.path.join(PROJECT_ROOT, "Experiments")
OUT = os.path.join(DATA, "04_embeddings")
EMB = os.path.join(OUT, "embeds_clean.npy")
os.makedirs(os.path.join(EXP, "clustering", "00_center"), exist_ok=True)

emb = np.load(EMB).astype(np.float32)
n = emb.shape[0]
print(f"向量: {emb.shape}")

norms = np.linalg.norm(emb, axis=1)
print(f"原始模长: mean={norms.mean():.4f} std={norms.std():.4f} min={norms.min():.4f} max={norms.max():.4f}")

# 1) 先保证单位范数
X = emb / np.maximum(norms[:, None], 1e-12)

# 2) 减去全局均值（只中心化，不降维、不白化）
mu = X.mean(axis=0)
Xc = X - mu

# 3) 中心化后不再是单位长，重新 L2 归一化
nc = np.linalg.norm(Xc, axis=1)
Xc = Xc / np.maximum(nc[:, None], 1e-12)
print(f"中心化后模长: mean={nc.mean():.4f} std={nc.std():.4f} min={nc.min():.4f} max={nc.max():.4f}")


def pair_sim_stats(X, name, sample=200000, seed=0):
    S = X @ X.T
    iu = np.triu_indices(X.shape[0], k=1)
    vals = S[iu]
    if len(vals) > sample:
        rng = np.random.default_rng(seed)
        vals = rng.choice(vals, sample, replace=False)
    q = np.percentile(vals, [1, 5, 25, 50, 75, 95, 99])
    print(
        f"[{name}] mean={vals.mean():.4f} std={vals.std():.4f} "
        f"p1={q[0]:.4f} p5={q[1]:.4f} p25={q[2]:.4f} p50={q[3]:.4f} "
        f"p75={q[4]:.4f} p95={q[5]:.4f} p99={q[6]:.4f}"
    )
    return vals


v_before = pair_sim_stats(X, "中心化前")
v_after = pair_sim_stats(Xc, "中心化后")


def nn_sim(X):
    S = X @ X.T
    np.fill_diagonal(S, -np.inf)
    nn = S.max(axis=1)
    return float(nn.mean()), float(nn.std())


nn_b, _ = nn_sim(X)
nn_a, _ = nn_sim(Xc)
rand_b = float(v_before.mean())
rand_a = float(v_after.mean())

print(f"最近邻相似度均值: 前={nn_b:.4f}  后={nn_a:.4f}")
print(f"区分度(最近邻/随机对): 前={nn_b / rand_b:.4f}  后={nn_a / rand_a:.4f}")

np.save(os.path.join(OUT, "embeds_centered.npy"), Xc)
print(f"已保存: {os.path.join(OUT, 'embeds_centered.npy')}")

plt.figure(figsize=(10, 5))
plt.hist(v_before, bins=100, alpha=0.6, label="before centering", color="#888888")
plt.hist(v_after, bins=100, alpha=0.6, label="after centering", color="#1f77b4")
plt.xlabel("pairwise cosine similarity")
plt.ylabel("count")
plt.title("Pairwise cosine similarity: before vs after centering")
plt.legend()
plt.tight_layout()
png = os.path.join(EXP, "clustering", "00_center", "center_check_similarity.png")
plt.savefig(png, dpi=120)
print(f"已保存: {png}")
