# 阶段2（一级）：1024 维 + 中心化向量上的共识聚类 + 稳定性 / 区分度评估
# 只做一级：扫描 K，输出稳定性(簇级保留率)与区分度，不做二级、不导出分簇文件
import os
import json

import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.path.join(PROJECT_ROOT, "Data")
EXP = os.path.join(PROJECT_ROOT, "Experiments")
OUT = os.path.join(EXP, "clustering", "01_stability")
X = np.load(os.path.join(DATA, "04_embeddings", "embeds_centered.npy")).astype(np.float32)
os.makedirs(OUT, exist_ok=True)
n = len(X)
print(f"输入向量: {X.shape}")

SEED = 42
KS = list(range(3, 13))
B_CONSENSUS = 20      # 共识聚类重采样次数
B_BOOT = 10           # 稳定性 bootstrap 次数
SUB = 0.8             # 每次采样比例


def consensus_labels(X, k, B=B_CONSENSUS, seed=SEED):
    """共现矩阵 -> 层次聚类，得到共识划分"""
    n = len(X)
    M = np.zeros((n, n), dtype=np.float32)
    cnt = np.zeros(n, dtype=np.float32)
    rng = np.random.default_rng(seed)
    for b in range(B):
        idx = rng.choice(n, size=int(SUB * n), replace=False)
        km = KMeans(n_clusters=k, random_state=seed + b, n_init=10)
        lab = km.fit_predict(X[idx])
        same = (lab[:, None] == lab[None, :]).astype(np.float32)
        M[np.ix_(idx, idx)] += same
        cnt[idx] += 1.0
    denom = np.outer(cnt, cnt)
    denom[denom == 0] = 1.0
    M = M / denom
    np.fill_diagonal(M, 1.0)
    D = 1.0 - M
    np.fill_diagonal(D, 0.0)
    agg = AgglomerativeClustering(n_clusters=k, metric="precomputed", linkage="average")
    return agg.fit_predict(D)


def cluster_retention(X, labels_ref, k, B=B_BOOT, seed=SEED):
    """簇级保留率：对每个参考簇，bootstrap 子集中被重新聚到同一簇的比例"""
    rng = np.random.default_rng(seed)
    n = len(X)
    per = []
    for b in range(B):
        idx = rng.choice(n, size=int(SUB * n), replace=False)
        km = KMeans(n_clusters=k, random_state=seed + 100 + b, n_init=10)
        lab = km.fit_predict(X[idx])
        for c in np.unique(labels_ref):
            mask = labels_ref[idx] == c
            if mask.sum() < 2:
                continue
            sub = lab[mask]
            _, counts = np.unique(sub, return_counts=True)
            per.append(counts.max() / len(sub))
    per = np.array(per)
    return float(per.mean()), float(per.min())


def separation(X, labels):
    """簇内一致性 / 簇间相似度 / 区分度比 / 余弦轮廓"""
    cents = []
    for c in np.unique(labels):
        v = X[labels == c].mean(axis=0)
        v = v / max(np.linalg.norm(v), 1e-12)
        cents.append(v)
    cents = np.array(cents)
    inter = cents @ cents.T
    iu = np.triu_indices(len(cents), 1)
    inter_mean = float(inter[iu].mean()) if len(iu[0]) else 0.0
    intra_mean = float(np.mean([float((X[labels == c] @ cents[i]).mean()) for i, c in enumerate(np.unique(labels))]))
    ratio = (1.0 - inter_mean) / max(1.0 - intra_mean, 1e-12)
    sil = float(silhouette_score(X, labels, metric="cosine", sample_size=min(n, 2000), random_state=SEED))
    return intra_mean, inter_mean, ratio, sil


rows = []
for k in KS:
    labels = consensus_labels(X, k)
    st_mean, st_min = cluster_retention(X, labels, k)
    intra, inter, ratio, sil = separation(X, labels)
    sizes = np.bincount(labels)
    min_share = float(sizes.min() / n)
    max_share = float(sizes.max() / n)
    passed = (st_mean >= 0.70) and (st_min >= 0.50)
    rows.append(
        dict(
            k=k,
            stable_mean=round(st_mean, 4),
            stable_min=round(st_min, 4),
            intra=round(intra, 4),
            inter=round(inter, 4),
            ratio=round(ratio, 4),
            sil_cos=round(sil, 4),
            min_share=round(min_share, 4),
            max_share=round(max_share, 4),
            pass_stability=passed,
            sizes=[int(s) for s in sizes],
        )
    )
    np.save(os.path.join(OUT, f"level1_labels_k{k}.npy"), labels)
    print(
        f"K={k:2d} | 稳定性 mean={st_mean:.3f} min={st_min:.3f} | 簇内={intra:.3f} 簇间={inter:.3f} "
        f"比={ratio:.3f} SIL={sil:.3f} | 最小簇占比={min_share:.3f} 最大={max_share:.3f} | 过门槛={passed}"
    )

# 输出 CSV（sizes 转成字符串）
import pandas as pd

df = pd.DataFrame(rows)
df["sizes"] = df["sizes"].apply(lambda x: ",".join(map(str, x)))
csv_path = os.path.join(OUT, "phase2_level1_K_scan.csv")
df.to_csv(csv_path, index=False, encoding="utf-8-sig")
print(f"\n已保存: {csv_path}")
print(df.to_string(index=False))
