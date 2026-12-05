import os
from collections import Counter
from pathlib import Path

import jieba
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans

PROJECT = Path(__file__).resolve().parent.parent.parent
EXP = PROJECT / "Experiments"
ATOMIC = EXP / "clustering" / "02_interpretability" / "atomic"
OUT = EXP / "clustering" / "02_interpretability" / "loose_topics"

# 9 个 intra<0.4 且属"杂谈"的原子簇（不含 atomic_00 校园 272）
LOOSE_IDS = [4, 5, 7, 9, 10, 11, 13, 18, 20]
K_LIST = [5]
R = 20
FRAC = 0.8

STOP = set("""的 了 是 我 你 他 她 它 们 这 那 就 也 都 很 还 又 在 有 和 与 而 但 不 没
各位 开始 终于 好像 一样 这么 这里 为什么 其实 只是 起来 一直 带来 已经 到底 不要
一群 允许 比较 那边 最后 这些 至少 应该 一定 想着 可能 找到 发现 知道 觉得 感觉
什么 怎么 现在 今天 今天份 还是 可以 就是 这个 那个 自己 大家 真的 有点 之后 之前
因为 所以 但是 如果 虽然 然而 而且 并且 于是 然后 时候 东西 事情 问题 地方 样子
一下 一些 有点 一点 不过 随便 顺便 果然 本来 消失 现存 左右 前面 后面 上面 下面""".split())


def top_kw(idx, k=10):
    cnt = Counter()
    for t in df["评论内容"].iloc[idx]:
        if not isinstance(t, str):
            continue
        for w in jieba.lcut(t):
            w = w.strip()
            if len(w) >= 2 and w not in STOP and not w.isdigit():
                cnt[w] += 1
    return "  ".join(f"{w}({c})" for w, c in cnt.most_common(k))


def intra(Xs):
    if len(Xs) <= 1:
        return 0.0
    c = Xs.mean(axis=0)
    c /= (np.linalg.norm(c) + 1e-12)
    return float(np.mean(Xs @ c))


def consensus_kmeans(Xs, K, seed=42):
    n = len(Xs)
    co = np.zeros((n, n), dtype=np.float32)
    cnt = np.zeros((n, n), dtype=np.float32)
    rng = np.random.RandomState(seed)
    for r in range(R):
        idx = rng.choice(n, size=int(n * FRAC), replace=False)
        lab = KMeans(n_clusters=K, random_state=r, n_init=10).fit_predict(Xs[idx])
        order = np.argsort(-np.bincount(lab, minlength=K))
        remap = np.empty(K, dtype=int)
        remap[order] = np.arange(K)
        lab = remap[lab]
        for a in range(K):
            m = idx[lab == a]
            co[np.ix_(m, m)] += 1
        cnt[np.ix_(idx, idx)] += 1
    sim = np.divide(co, np.maximum(cnt, 1))
    D = 1.0 - sim
    np.fill_diagonal(D, 0.0)
    agg = AgglomerativeClustering(n_clusters=K, metric="precomputed", linkage="average")
    return agg.fit_predict(D)


df = pd.read_pickle(PROJECT / "Data" / "03_ritual_cleaned" / "df_clean.pkl")
X = np.load(PROJECT / "Data" / "04_embeddings" / "embeds_centered.npy")
atomic_labels = np.load(ATOMIC / "atomic_labels.npy")

mask = np.isin(atomic_labels, LOOSE_IDS)
loose_idx = np.where(mask)[0]
print("杂谈样本合计:", len(loose_idx))
Xs = X[loose_idx]

for K in K_LIST:
    print(f"\n===== K={K} =====")
    lab = consensus_kmeans(Xs, K)
    outdir = OUT / f"k{K}"
    os.makedirs(outdir, exist_ok=True)
    rows = []
    for c in range(K):
        sel = np.where(lab == c)[0]
        if len(sel) == 0:
            continue
        gi = loose_idx[sel]
        kw = top_kw(gi)
        i = intra(Xs[sel])
        print(f"  簇{c}: {len(sel)} 条 intra={i:.3f} | {kw}")
        sub = df.iloc[gi].copy()
        sub.insert(0, "loose_sub", c)
        sub.to_csv(os.path.join(outdir, f"loose_k{K}_c{c}_n{len(sel)}.csv"), index=False, encoding="utf-8-sig")
        rows.append({"k": K, "cluster": c, "size": len(sel), "intra": round(i, 3), "top_keywords": kw})
    pd.DataFrame(rows).to_csv(os.path.join(outdir, f"loose_k{K}_summary.csv"), index=False, encoding="utf-8-sig")

print("\nDONE")
