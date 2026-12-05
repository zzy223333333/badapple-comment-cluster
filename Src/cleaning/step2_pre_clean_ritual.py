import os
import re
import sys

import pandas as pd
import zhconv

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.path.join(PROJECT_ROOT, "Data")
EXP = os.path.join(PROJECT_ROOT, "Experiments")
ROOT = PROJECT_ROOT
os.makedirs(os.path.join(DATA, "03_ritual_cleaned"), exist_ok=True)
os.makedirs(os.path.join(EXP, "cleaning", "step2_ritual"), exist_ok=True)

# ===== 仪式型噪声：统一用空格替换（防止前后文本粘连） =====
# 0) 连续/累计 N 天（含"连续签到N天"，放最前避免"续签"抢先吃掉"签"字）
# 1) 续签类：含"为/帮梓树君续签"完整短语（长词优先）
# 2) 带下划线标签 [xxx_yyy]（半角+全角）不限长度整段删；无下划线半角短标签 ≤8字删
# 3) 打卡签到类核心词（含"仪式词+数字"整体删，如 签到202 / 打卡34 / 补签5 / 补签8号；另含"令和"计数前缀）
# 4) 节日祝福：新年快乐 / 除夕快乐 / 国庆快乐
# 5) 天数计数：第97天 / 第三十二天（用 {2,} 避开"第二天/第十天"这类正常时间表达）
# 6) 计数前缀：*76 / ×99 / x13
ritual = re.compile(
    r'(?:连续\s*(?:签到|续签|打卡|打个卡|补签|签)?\s*第?\s*(?:(?:[\[【][^\]】]*_[^\]】]*[\]】]|[\[][^\[\]]{1,8}[\]])\s*)?[:：]?\s*\d+\s*天'   # 连续N天（跨越"第/标签"，放最前）
    r'|累计\s*\d+\s*天'                                          # 累计N天
    r'|第\s*[？?]\s*天'                                          # 第？天
    r'|为梓树君续签|帮梓树君续签'                                  # 续签完整短语，长词优先
    r'|[\[【][^\]】]*_[^\]】]*[\]】]'                              # 带下划线的标签（半角+全角），不限长度整段删
    r'|[\[][^\[\]]{1,8}[\]]'                                     # 无下划线的半角短标签（≤8字）
    r'|(?:签到|续签|打卡|打个卡|补签|daka|入坑|报道)\s*[*×xX√]?\s*[\d①-⑳㉑-㊿]+\s*[号日]?'  # 仪式词+数字（可含"号/日"日期），整体删
    r'|续签|签到|打卡|打个卡|补签|daka|入坑|报道|令和'
    r'|热词系列'
    r'|新年快乐|除夕快乐|国庆快乐|元旦快乐|中秋节快乐'                                   # 节日祝福
    r'|第\s*(?:\d+|[一二三四五六七八九十百千万零两]{2,})\s*[天次]'      # 天数计数
    r'|[*×xX]\s*[\d①-⑳㉑-㊿]+'                                    # 计数前缀：符号+数字（含圈数字）
    r')[!！。，,、?？;；:：~～…—]*'                                  # 仪式词后紧跟的标点一并删除
)

# ===== 传教模板骨架：从起始标记删到末尾（保留前面的真实评论） =====
# 三种变体：———————入教指南 / ====东方project入坑指南 / ███入-坑-指-南
# 另含等号版的前置话术：「希望更多通过的路人们注意…」（全量仅出现在模板中）
skeleton = re.compile(
    r'(?:[—=█]{3,}\s*)?'
    r'(?:入教指南|东方[Pp]roject\s*(?:入坑)?\s*指南|入-坑-指-南|希望更多通过的路人们注意)'
    r'[\s\S]*$'
)

# 圈数字序列：孤立⑨是琪露诺昵称，特例保留；其余（含序列里的⑨）删除
_CIRCLE = re.compile(r'[①-⑳㉑-㊿]+')
_SINGLE_9 = re.compile(r'(?<![\u2460-\u24FF])⑨(?![\u2460-\u24FF])')

# 最终净化：只保留中文、英文字母、数字、常见标点、空格和孤立⑨（删颜文字/ASCII画等）
_KEEP = re.compile(
    r'[^\u4e00-\u9fffA-Za-z0-9⑨\s'
    r'，。！？；：、…—～·（）《》〈〉「」『』“”‘’'
    r'.,!?;:()\[\]{}<>"\'\-_/\\+*&%#@|~^'
    r']'
)

# ASCII 画检测：⌒ヽ丿乀ﾚﾊﾍﾄ乂ﾉ 这类笔画字符密集（>=5）即为整幅颜文字画，整条删除
# （普通小颜文字如 (⌒▽⌒) 只命中2个，不受影响）
_ART = re.compile(r'[⌒ヽ丿乀ﾚﾊﾍﾄ乂ﾉ]')

# 空括号/纯标点括号：颜文字删完后剩下的 ( )( * ) 之类，整对删除
_EMPTY_PAREN = re.compile(r'[（(\[【][^（）()\[\]【】\u4e00-\u9fffA-Za-z0-9⑨]*[）)\]】]')


def clean_ritual(text):
    text = zhconv.convert(text, "zh-cn")    # 繁转简（统一"簽到"→"签到"等）
    text = skeleton.sub(" ", text)          # 删传教模板骨架（保留前面的真实评论）
    text = ritual.sub(" ", text)            # 主仪式词 + 带符号计数前缀
    text = _SINGLE_9.sub("\u0001", text)    # 孤立⑨ → 占位保护
    text = _CIRCLE.sub(" ", text)           # 删圈数字序列
    text = text.replace("\u0001", "⑨")      # 恢复孤立⑨
    text = _KEEP.sub(" ", text)             # 只保留中文/英文/数字/标点/空格/⑨（删颜文字、ASCII画等）
    text = _EMPTY_PAREN.sub(" ", text)      # 删空括号/纯标点括号
    return re.sub(r"\s+", " ", text).strip()

DELETE_THRESHOLD = 5  # 洗后中英文字数 ≤ 此值，直接删除
SHORT_THRESHOLD = 6 # 极短判定：中英文字数 ≤ 此值（导出待复核）


def cn_len(s):
    return len(re.sub(r'[^\u4e00-\u9fffA-Za-z]', '', s))


df = pd.read_pickle(os.path.join(DATA, "03_ritual_cleaned", "df_raw.pkl"))
col = "评论内容"

before = df[col].astype(str)
after = before.map(clean_ritual)

n_total = len(df)
n_changed = int((before != after).sum())

# 各子规则命中次数（同一文本可能命中多类，故各数相加可 > 发生替换数）
hit_names = [
    ("连续/累计N天", r"连续\s*(?:签到|续签|打卡|打个卡|补签|签)?\s*第?\s*(?:(?:[\[【][^\]】]*_[^\]】]*[\]】]|[\[][^\[\]]{1,8}[\]])\s*)?[:：]?\s*\d+\s*天|累计\s*\d+\s*天"),
    ("签到", r"签到|签个到|续签"),
    ("打卡", r"打卡|打个卡|连续打卡"),
    ("热词系列", r"热词系列"),
    ("带下划线标签", r"[\[【][^\]】]*_[^\]】]*[\]】]"),
    ("无下划线半角标签", r"[\[][^\[\]]{1,8}[\]]"),
    ("节日祝福", r"新年快乐|新春快乐|春节快乐|除夕快乐|国庆快乐"),
    ("天数计数", r"第\s*(?:\d+|[一二三四五六七八九十百千万零两]{2,})\s*[天次]"),
    ("计数前缀", r"[*×xX]\s*[\d①-⑳㉑-㊿]+"),
    ("圈数字序列", r"[①-⑳㉑-㊿]+"),
    ("孤立⑨(特例保留)", r"(?<![\u2460-\u24FF])⑨(?![\u2460-\u24FF])"),
    ("令和", r"令和"),
    ("传教模板骨架", r"(?:[—=█]{3,}\s*)?(?:入教指南|东方[Pp]roject\s*(?:入坑)?\s*指南|入-坑-指-南|希望更多通过的路人们注意)"),
]
counters = {name: int(before.str.contains(pat, regex=True, na=False).sum())
            for name, pat in hit_names}

# 洗后中英文字数 ≤5 直接删除 + 极短文本（6字，导出待复核）
cn = after.map(cn_len)
art_mask = before.map(lambda t: len(_ART.findall(t)) >= 5)   # ASCII 画整条删
# 含 "数字+w/W/万/亿" 的（播放量等表达）不删：3w、1.2万、六百万、一亿
keep_w = before.str.contains(r'(?:\d\s*[wW万]|[一二三四五六七八九十百千万零两亿]+[万亿])', regex=True, na=False)
delete_mask = ((cn <= DELETE_THRESHOLD) | art_mask) & (~keep_w)
short_mask = (cn <= SHORT_THRESHOLD) & (~delete_mask) & (~keep_w)

print(f"总条数: {n_total}")
print(f"发生替换: {n_changed} ({n_changed / n_total:.1%})")
print(f"替换后中英文字数<={DELETE_THRESHOLD}(直接删除): {int(delete_mask.sum())}")
print(f"其中 ASCII 画整条删除: {int(art_mask.sum())}")
print(f"替换后极短(中英文<={SHORT_THRESHOLD}字, 导出待复核): {int(short_mask.sum())}")
print("\n===== 各类命中次数 =====")
for name, c in counters.items():
    print(f"  {name}: {c}")

print("\n===== 替换前后样例（前10条发生变化） =====")
shown = 0
for i in range(n_total):
    if before[i] != after[i]:
        print(f"[{i}] 前: {before[i]!r}")
        print(f"    后: {after[i]!r}")
        shown += 1
        if shown >= 10:
            break

# 极短清单导出（不含空文本），供人工扫一遍
short_df = df.loc[short_mask.values].copy()
short_df["clean_text"] = after[short_mask.values].tolist()
short_df.to_csv(
    os.path.join(EXP, "cleaning", "step2_ritual", "ritual_short_suspect.csv"),
    index=False, encoding="utf-8-sig",
)

# 保存清洗结果：剔除空文本；极短文本暂保留（待人工定夺后另行处理）
keep = ~delete_mask.values
df_out = df.loc[keep].copy()
df_out[col] = after[keep]
df_out.insert(df_out.columns.get_loc(col) + 1, "原始评论内容", before[keep].tolist())
df_out.to_pickle(os.path.join(DATA, "03_ritual_cleaned", "df_clean.pkl"))
df_out.to_csv(os.path.join(DATA, "03_ritual_cleaned", "df_clean.csv"), index=False, encoding="utf-8-sig")

# 被删除的评论清单（≤DELETE_THRESHOLD 字 + ASCII画 整条删除的）
deleted_df = df.loc[delete_mask.values].copy()
deleted_df["清洗后文本"] = after[delete_mask.values].tolist()
deleted_df["剩余字数"] = cn[delete_mask.values].tolist()
deleted_df = deleted_df.sort_values("剩余字数").reset_index(drop=True)
deleted_df.to_csv(os.path.join(EXP, "cleaning", "step2_ritual", "ritual_deleted.csv"), index=False, encoding="utf-8-sig")

print(f"\n已保存: df_clean.pkl / df_clean.csv（已剔除 {int(delete_mask.sum())} 条≤{DELETE_THRESHOLD}字文本）")
print(f"删除清单: cluster_exp/ritual_deleted.csv（{int(delete_mask.sum())} 条）")
print(f"极短清单: cluster_exp/ritual_short_suspect.csv（{int(short_mask.sum())} 条，未删，待复核）")

# ========== 分年份导出清洗后文本 ==========
YEAR_OUT = os.path.join(DATA, "03_ritual_cleaned", "by_year")
os.makedirs(YEAR_OUT, exist_ok=True)

for y, sub in df_out.groupby("year"):
    if pd.isna(y):
        continue
    out_file = os.path.join(YEAR_OUT, f"{int(y)}_data.csv")
    # 导出给 embedding 用的数据，去掉原始对比列
    sub.drop(columns=["year", "原始评论内容"]).to_csv(out_file, index=False, encoding="utf-8-sig")
    print(f"{int(y)} 已保存，行数：{len(sub)}")

print(f"\n分年份导出完成：{YEAR_OUT}")
