import os
import re
import time
import pandas as pd
import numpy as np
import torch
from modelscope import snapshot_download, AutoTokenizer, AutoModel

# ===================== 配置区 =====================
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
root_dir = os.path.join(PROJECT_ROOT, "Data", "03_ritual_cleaned", "by_year")
model_id = "Qwen/Qwen3-Embedding-0.6B"
text_col = "评论内容"
year_col = "发布时间"
batch_size = 8
max_len = 512
save_emb_path = os.path.join(PROJECT_ROOT, "Data", "04_embeddings", "embeds_clean.npy")
save_df_path = os.path.join(PROJECT_ROOT, "Data", "04_embeddings", "df_embed.pkl")
print_interval = 20
device = "cpu"
# ==================================================

def read_csv_any(path):
    for enc in ["utf-8", "utf-8-sig", "gb18030"]:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            continue
    return None

def year_from_name(name):
    m = re.search(r"(19|20)\d{2}", name)
    return int(m.group()) if m else None

print("===== 检查/下载 Qwen3-Embedding-0.6B =====")
model_local_path = snapshot_download(model_id=model_id, revision=None, local_files_only=False)
print(f"✅ 模型目录：{model_local_path}\n")

print("===== 加载 tokenizer 和模型 =====")
t0 = time.time()
tokenizer = AutoTokenizer.from_pretrained(model_local_path)
model = AutoModel.from_pretrained(model_local_path).to(device)
model.eval()
print(f"✅ 加载完成，耗时 {time.time()-t0:.2f}s\n")

def get_embedding(text_list, tokenizer, model):
    inputs = tokenizer(text_list, padding=True, truncation=True,
                       max_length=max_len, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    mask = inputs["attention_mask"]
    last_hidden = outputs.last_hidden_state
    idx = mask.sum(dim=1) - 1
    b = torch.arange(last_hidden.shape[0], device=last_hidden.device)
    emb = last_hidden[b, idx]
    emb = torch.nn.functional.normalize(emb, p=2, dim=1)
    # 修复：bfloat16 CPU转numpy报错，强制转float32
    return emb.to(torch.float32).cpu().numpy()

# ---------- 读取数据 ----------
if not os.path.exists(root_dir):
    print(f"❌ 根目录不存在：{root_dir}")
    exit()

all_df_list = []

# 1)根目录直接csv
for f in sorted(os.listdir(root_dir)):
    p = os.path.join(root_dir, f)
    if os.path.isfile(p) and f.lower().endswith(".csv"):
        y = year_from_name(f)
        df = read_csv_any(p)
        if df is None or y is None:
            print(f"跳过 {f}")
            continue
        df["year"] = y
        all_df_list.append(df)
        print(f"[根目录] {f} | year={y} | {len(df)}条")

# 2)子文件夹内csv
for d in sorted(os.listdir(root_dir)):
    dp = os.path.join(root_dir, d)
    if not os.path.isdir(dp):
        continue
    y = year_from_name(d)
    csv_files = [f for f in os.listdir(dp) if f.lower().endswith(".csv")]
    if not csv_files:
        print(f"【{d}】内无csv，跳过")
        continue
    for f in csv_files:
        df = read_csv_any(os.path.join(dp, f))
        if df is None or y is None:
            continue
        df["year"] = y
        all_df_list.append(df)
        print(f"[子目录] {d}/{f} | year={y} | {len(df)}条")

if not all_df_list:
    print("❌ 未读到任何csv，请检查 root_dir")
    exit()

df_raw = pd.concat(all_df_list, ignore_index=True)

if "year" not in df_raw or df_raw["year"].isna().any():
    df_raw["year"] = pd.to_datetime(df_raw[year_col], errors="coerce").dt.year

df_raw[text_col] = df_raw[text_col].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
df_raw = df_raw[df_raw[text_col].str.len() > 0].reset_index(drop=True)

texts = df_raw[text_col].tolist()
total_num = len(texts)
print(f"\n===== 汇总完成：{total_num} 条，年份覆盖 {sorted(df_raw['year'].dropna().unique().tolist())} =====")

# ---------- 分批向量化 ----------
emb_list = []
total_batch = (total_num + batch_size - 1) // batch_size
start_all = time.time()

for batch_idx, i in enumerate(range(0, total_num, batch_size)):
    emb_list.append(get_embedding(texts[i:i+batch_size], tokenizer, model))
    if (batch_idx + 1) % print_interval == 0 or (batch_idx + 1) == total_batch:
        finished = min(i + batch_size, total_num)
        cost = time.time() - start_all
        avg = cost / (batch_idx + 1)
        remain = avg * (total_batch - batch_idx - 1)
        print(f"[批次 {batch_idx+1}/{total_batch}] 已处理 {finished}/{total_num} | "
              f"累计 {cost:.1f}s | 预估剩余 {remain:.1f}s")

embeds_raw = np.vstack(emb_list)
print("\n✅ 向量 shape：", embeds_raw.shape)

np.save(save_emb_path, embeds_raw)
df_raw.to_pickle(save_df_path)
print(f"💾 向量：{save_emb_path}\n💾 数据表：{save_df_path}")
