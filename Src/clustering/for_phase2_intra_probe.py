# 探针：只打印各一级簇的簇内不纯度(intra)，以及二分后两块的 intra，用于定阈值
import os

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.path.join(PROJECT_ROOT, "Data")
EXP = os.path.join(PROJECT_ROOT, "Experiments")
X = np.load(os.path.join(DATA, "04_embeddings", "embeds_centered.npy")).astype(np.float32)
labels1 = np.load(os.path.join(EXP, "clustering", "01_stability", "level1_labels_k5.npy"))

SEED, B = 42, 20


def intra(Xsub):
    c = Xsub.mean(axis=0)
    n = np.linalg.norm(c)
    if n == 0:
        return 0.0
    c = c / n
    return float(np.mean(Xsub @ c))


def consensus_bisect(Xsub):
    n = len(Xsub)
    M = np.zeros((n, n), dtype=np.float32)
    cnt = np.zeros(n, dtype=np.float32)
    rng = np.random.default_rng(SEED)
    for b in range(B):
        sub = rng.choice(n, size=int(0.8 * n), replace=False) if n > 50 else np.arange(n)
        lab = KMeans(n_clusters=2, random_state=SEED + b, n_init=10).fit_predict(Xsub[sub])
        M[np.ix_(sub, sub)] += (lab[:, None] == lab[None, :]).astype(np.float32)
        cnt[sub] += 1.0
    den = np.outer(cnt, cnt)
    den[den == 0] = 1.0
    M = M / den
    np.fill_diagonal(M, 1.0)
    D = 1.0 - M
    np.fill_diagonal(D, 0.0)
    return AgglomerativeClustering(n_clusters=2, metric="precomputed", linkage="average").fit_predict(D)


print("一级簇  intra 分布（拆前 vs 二分后两块）")
print("-" * 78)
for c in sorted(set(labels1.tolist())):
    idx = np.where(labels1 == c)[0]
    Xsub = X[idx]
    i0 = intra(Xsub)
    cons = consensus_bisect(Xsub)
    a, b = Xsub[cons == 0], Xsub[cons == 1]
    print(f"簇{c}  n={len(idx):4d}  intra={i0:.3f}   |  二分: [{len(a):3d}, {len(b):3d}]  "
          f"intra0={intra(a):.3f}  intra1={intra(b):.3f}")
print("DONE")
