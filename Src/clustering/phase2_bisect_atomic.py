# 递归共识二分：用"簇内不纯度(intra)"驱动，把一级大杂簇拆成"原子簇"
import os
import re
from collections import Counter

import jieba
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.path.join(PROJECT_ROOT, "Data")
EXP = os.path.join(PROJECT_ROOT, "Experiments")
X = np.load(os.path.join(DATA, "04_embeddings", "embeds_centered.npy")).astype(np.float32)
labels1 = np.load(os.path.join(EXP, "clustering", "01_stability", "level1_labels_k5.npy"))
df = pd.read_csv(os.path.join(DATA, "03_ritual_cleaned", "df_clean.csv"), encoding="utf-8-sig")

TEXT = "评论内容"
SEED = 42
B = 20
MIN = 15
MIN_BISECT = 30
T_PURE = 0.40      # 簇内平均相似度 >= 该值视为已同质，不再拆
STAB_TH = 0.60     # 二分共识稳定性下限

STOP = set("的 了 是 我 你 他 她 它 我们 你们 他们 在 有 和 就 都 也 这 那 啊 吧 吗 呀 哦 嗯 呢 哈 一个 什么 怎么 还是 可以 这个 那个 没有 自己 但是 如果 因为 所以 然后 现在 时候 感觉 真的 就是 不是 还有 一下 这样 那样 每个 一些 大家 知道 觉得 看到 听到 喜欢 支持 视频 评论 弹幕 今天 明天 昨天".split())


def tokens(s):
    out = []
    for w in jieba.lcut(str(s)):
        w = w.strip()
        if len(w) < 2 or w in STOP or not re.search(r"[\u4e00-\u9fffA-Za-z]", w):
            continue
        out.append(w)
    return out


def top_kw(idx, n=8):
    c = Counter()
    for i in idx:
        c.update(set(tokens(df[TEXT].iloc[i])))
    return "  ".join(f"{w}({v})" for w, v in c.most_common(n))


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
    parts = []
    for b in range(B):
        if n > 50:
            sub = rng.choice(n, size=int(0.8 * n), replace=False)
        else:
            sub = np.arange(n)
        lab = KMeans(n_clusters=2, random_state=SEED + b, n_init=10).fit_predict(Xsub[sub])
        parts.append((sub, lab))
        M[np.ix_(sub, sub)] += (lab[:, None] == lab[None, :]).astype(np.float32)
        cnt[sub] += 1.0
    den = np.outer(cnt, cnt)
    den[den == 0] = 1.0
    M = M / den
    np.fill_diagonal(M, 1.0)
    D = 1.0 - M
    np.fill_diagonal(D, 0.0)
    cons = AgglomerativeClustering(n_clusters=2, metric="precomputed", linkage="average").fit_predict(D)
    return cons, parts


def jac(a, b):
    u = len(a | b)
    return len(a & b) / u if u else 0.0


def stability(cons, parts):
    scores = []
    for sub, lab in parts:
        c = cons[sub]
        a0, a1 = set(np.where(lab == 0)[0]), set(np.where(lab == 1)[0])
        c0, c1 = set(np.where(c == 0)[0]), set(np.where(c == 1)[0])
        s0 = (jac(a0, c0) + jac(a1, c1)) / 2
        s1 = (jac(a1, c0) + jac(a0, c1)) / 2
        scores.append(max(s0, s1))
    return float(np.mean(scores))


def build(idx, depth, path):
    idx = np.asarray(idx)
    pad = "  " * depth
    if len(idx) < MIN_BISECT or depth >= 6:
        print(f"{pad}[{path}] n={len(idx)} intra={intra(X[idx]):.3f} -> 原子簇(太小/层数到顶)")
        return [idx]
    Xsub = X[idx]
    i0 = intra(Xsub)
    if i0 >= T_PURE:
        print(f"{pad}[{path}] n={len(idx)} intra={i0:.3f} -> 原子簇(已同质)")
        return [idx]
    cons, parts = consensus_bisect(Xsub)
    sizes = [int((cons == k).sum()) for k in (0, 1)]
    if min(sizes) < MIN:
        print(f"{pad}[{path}] n={len(idx)} intra={i0:.3f} split={sizes} -> 碎片，停(原子簇)")
        return [idx]
    stab = stability(cons, parts)
    if stab < STAB_TH:
        print(f"{pad}[{path}] n={len(idx)} intra={i0:.3f} split={sizes} stab={stab:.3f} -> 不稳定，停(原子簇)")
        return [idx]
    a, b = Xsub[cons == 0], Xsub[cons == 1]
    print(f"{pad}[{path}] n={len(idx)} intra={i0:.3f} split={sizes} "
          f"(intra {intra(a):.3f}/{intra(b):.3f}) stab={stab:.3f} -> 拆")
    return build(idx[cons == 0], depth + 1, path + "0") + build(idx[cons == 1], depth + 1, path + "1")


atomic = []
BISECT_LEVEL1 = {0, 1}   # 只有一级簇 0、1 进入递归二分；其余直接作为原子簇
for c in sorted(set(labels1.tolist())):
    idx = np.where(labels1 == c)[0]
    if c in BISECT_LEVEL1:
        print(f"\n===== 一级簇 {c}（{len(idx)} 条）进入二分 =====")
        atomic += build(idx, 0, f"L{c}")
    else:
        print(f"\n===== 一级簇 {c}（{len(idx)} 条）直接作为原子簇，不二分 =====")
        atomic.append(idx)

print(f"\n===== 原子簇共 {len(atomic)} 个 =====")
outdir = os.path.join(EXP, "clustering", "02_interpretability", "atomic")
os.makedirs(outdir, exist_ok=True)
rows = []
atomic_labels = np.full(len(df), -1, dtype=int)
for i, a in enumerate(sorted(atomic, key=len, reverse=True)):
    a = np.sort(a)
    atomic_labels[a] = i
    df.iloc[a].to_csv(os.path.join(outdir, f"atomic_{i:02d}_n{len(a)}.csv"), index=False, encoding="utf-8-sig")
    kw = top_kw(a)
    print(f"  atomic_{i:02d}: {len(a)} 条 intra={intra(X[a]):.3f} | {kw}")
    rows.append({"atomic_id": f"atomic_{i:02d}", "size": len(a),
                 "intra": round(intra(X[a]), 3), "top_keywords": kw})

np.save(os.path.join(outdir, "atomic_labels.npy"), atomic_labels)
pd.DataFrame(rows).to_csv(os.path.join(outdir, "atomic_manifest.csv"), index=False, encoding="utf-8-sig")
print("DONE")
