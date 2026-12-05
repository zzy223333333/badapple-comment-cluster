import re
import os
import pandas as pd


# 删除词表（纯中英文；符号/阿拉伯数字/圈数字已在预处理阶段删掉）
del_words = re.compile(
    r'(?:为梓树君续签|帮梓树君续签'          # 续签完整短语，优先
    r'|今日份的|今日份|今日|今天|周末|日常|睡前|晚安|睡了|来了|中午|飘到'
    r'|签到|打卡|补签|daka|入坑|报道|续签'
    r'|热词系列'                            # [热词系列_打卡] 去符号后 = 热词系列打卡
    r'|第?[一二三四五六七八九十百千万零两]*[天次]'   # 中文数字天数："第三十二天"/"一百零二天"                             
    r')'
)

# 识别层：打卡核心信号（"第"可有可无，但必须带中文数字，避免裸"天/次"误伤）
core_hit = re.compile(
    r'(?:签到|打卡|补签|daka|入坑|报道|续签|为梓树君续签|帮梓树君续签'
    r'|热词系列'
    r'|第?[一二三四五六七八九十百千万零两]+[天次]'
    r')'
)

def filter_checkin_text(text) -> bool:
    if not isinstance(text, str):
        return True
    # 最开始：只保留英文和中文
    text = re.sub(r'[^\u4e00-\u9fffA-Za-z]', '', text.strip())

    # 不是打卡语境 -> 保留
    if not core_hit.search(text):
        return True

    # 删打卡词，剩余中英文 >6 字才保留
    rest = del_words.sub("", text)
    return len(rest.strip()) > 6

def match_rule1(text):
    if not isinstance(text, str):
        return False
    if re.search(r'[wW万]', text):
        return False
    return not filter_checkin_text(text)

# ========== rule2：删数字/符号后，剩余中英文 <=6 字就删 ==========
def match_rule2(text: str):
    if not isinstance(text, str):
        return False
    text = text.strip()
    # 带 "w"/"W"/"万" 的（播放量相关表达），是有意义的，不删
    if re.search(r'[wW万]', text):
        return False
    # 只保留中文和英文（数字、圈数字、各类符号全删）
    rest = re.sub(r'[^\u4e00-\u9fffA-Za-z]', '', text)
    return len(rest) <=6

# 规则3灌水短句集合(精筛）
spam_words = {"每天一遍，身强体健","首页肃立，欧亚斯密。","提前首页肃立","日常传教顺带打卡"}
def match_rule3(text: str):
    if not isinstance(text, str):
        return False
    text = text.strip()
    return text in spam_words


# ===================== 路径配置 =====================
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
INPUT_FOLDER = os.path.join(BASE_DIR, "Data", "01_raw", "清洗后的分类评论")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "Data", "02_regex_cleaned")
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

col_name = "评论内容"

all_rule1 = []
all_subA_exact = []
all_subA_regex = []
all_rule2 = []
all_rule3 = []
all_remain = []

csv_list = [f for f in os.listdir(INPUT_FOLDER) if f.lower().endswith(".csv")]
print(f"一共找到 {len(csv_list)} 个年份CSV，全部合并清洗\n")

for fname in csv_list:
    fp_in = os.path.join(INPUT_FOLDER, fname)
    df = pd.read_csv(fp_in, encoding="utf-8-sig")

    df["rule1_checkin"] = df[col_name].apply(match_rule1)
    df["rule2_number_punc"] = df[col_name].apply(match_rule2)
    df["rule3_spam"] = df[col_name].apply(match_rule3)

    df_r1 = df[df["rule1_checkin"]].copy()
    rest1 = df[~df["rule1_checkin"]].copy()

    df_r2 = rest1[rest1["rule2_number_punc"]].copy()
    rest2 = rest1[~rest1["rule2_number_punc"]].copy()

    df_r3 = rest2[rest2["rule3_spam"]].copy()
    rest3 = rest2[~rest2["rule3_spam"]].copy()

    # remain：rule1/2/3 都过滤后剩下的有效文本
    df_remain = rest3.copy()

    all_rule1.append(df_r1)
    all_rule2.append(df_r2)
    all_rule3.append(df_r3)
    all_remain.append(df_remain)

    print(f"==== {fname} ====")
    print(f"  打卡噪声(rule1): {len(df_r1)} | 灌水噪声(rule2): {len(df_r2)} | 数字标点噪声(rule3): {len(df_r3)} ")


# ========== 合并 & 导出 ==========
df_total_r1 = pd.concat(all_rule1, ignore_index=True)
df_total_r2 = pd.concat(all_rule2, ignore_index=True)
df_total_r3 = pd.concat(all_rule3, ignore_index=True)
df_total_remain = pd.concat(all_remain, ignore_index=True)

# 导出时去掉三列规则标记
drop_cols = ["rule1_checkin", "rule2_number_punc", "rule3_spam"]

df_total_r1.drop(columns=drop_cols).to_csv(os.path.join(OUTPUT_FOLDER, "rule1_checkin_noise.csv"), index=False, encoding="utf-8-sig")
df_total_r2.drop(columns=drop_cols).to_csv(os.path.join(OUTPUT_FOLDER, "rule2_number_punc.csv"), index=False, encoding="utf-8-sig")
df_total_r3.drop(columns=drop_cols).to_csv(os.path.join(OUTPUT_FOLDER, "rule3_spam_noise.csv"), index=False, encoding="utf-8-sig")
df_total_remain.drop(columns=drop_cols).to_csv(os.path.join(OUTPUT_FOLDER, "remain_review.csv"), index=False, encoding="utf-8-sig")
print("\n✅ 清洗完成！")
print(f"总打卡噪声：{len(df_total_r1)}")
print(f"总数字标点噪声rule2：{len(df_total_r2)}")
print(f"总灌水噪声：{len(df_total_r3)}")
print(f"保留有效文本：{len(df_total_remain)}")
print(f"输出目录：{OUTPUT_FOLDER}")
# ========== 对剩余待复核样本 随机抽样3组，每组500条 ==========


sample_size = 300
group_num = 3
total_need = sample_size * group_num

df_remain_all = df_total_remain.copy()
# 重置索引，方便随机采样
df_remain_all = df_remain_all.reset_index(drop=True)

if len(df_remain_all) < total_need:
    print(f"警告：待复核总量只有 {len(df_remain_all)}，小于需要的 {total_need}，无法无重叠抽3组各300！")
else:
    # 整体打乱顺序
    df_shuffle = df_remain_all.sample(frac=1, random_state=42).reset_index(drop=True)
    df_sample1 = df_shuffle.iloc[0:300].copy()
    df_sample2 = df_shuffle.iloc[300:600].copy()
    df_sample3 = df_shuffle.iloc[600:900].copy()

    df_sample1.to_csv(os.path.join(OUTPUT_FOLDER, "remain_sample_group1.csv"), index=False, encoding="utf-8-sig")
    df_sample2.to_csv(os.path.join(OUTPUT_FOLDER, "remain_sample_group2.csv"), index=False, encoding="utf-8-sig")
    df_sample3.to_csv(os.path.join(OUTPUT_FOLDER, "remain_sample_group3.csv"), index=False, encoding="utf-8-sig")

    print("\n==== 抽样完成 ====")
    print(f"group1: {len(df_sample1)} 条 -> remain_sample_group1.csv")
    print(f"group2: {len(df_sample2)} 条 -> remain_sample_group2.csv")
    print(f"group3: {len(df_sample3)} 条 -> remain_sample_group3.csv")
# ===================== 路径配置 =====================
# remain_review.csv（本步骤上一段已生成）
input_csv = os.path.join(OUTPUT_FOLDER, "remain_review.csv")
root_out = os.path.join(BASE_DIR, "Data", "02_regex_cleaned", "by_year")
os.makedirs(root_out, exist_ok=True)

df = pd.read_csv(input_csv, encoding="utf-8-sig")

# 提取年份
def get_year(s):
    try:
        return str(s).split("-")[0]
    except:
        return None

df["year"] = df["发布时间"].apply(get_year)
df = df[df["year"].notna()]

# 每一年各存一个 csv，直接放在同一个大文件夹里
for y, sub_df in df.groupby("year"):
    out_file = os.path.join(root_out, f"{y}_data.csv")
    sub_df.drop(columns=["year"]).to_csv(out_file, index=False, encoding="utf-8-sig")
    print(f"{y} 已保存，行数：{len(sub_df)}")

print("完成，输出根目录：", os.path.abspath(root_out))

