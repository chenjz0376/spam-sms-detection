"""探索性数据分析（EDA）：类别分布、长度分布、关键词、词云。"""
import json
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from wordcloud import WordCloud

from config import FIG_DIR, PROCESSED_DIR
from data import tokenize

plt.rcParams["font.family"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 160
plt.rcParams["savefig.bbox"] = "tight"
C_HAM, C_SPAM = "#4C78A8", "#E45756"

df = pd.read_csv(PROCESSED_DIR / "all.csv")
tr = pd.read_csv(PROCESSED_DIR / "train.csv")
va = pd.read_csv(PROCESSED_DIR / "val.csv")
te = pd.read_csv(PROCESSED_DIR / "test.csv")
stats = json.loads((PROCESSED_DIR / "stats.json").read_text(encoding="utf-8"))

# ------------------------------------------------ 图1：数据集划分与类别分布
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
ax = axes[0]
splits = ["训练集", "验证集", "测试集"]
ham_n = [(d.label == "ham").sum() for d in (tr, va, te)]
spam_n = [(d.label == "spam").sum() for d in (tr, va, te)]
x = np.arange(3)
ax.bar(x, ham_n, 0.55, label="正常短信 (ham)", color=C_HAM)
ax.bar(x, spam_n, 0.55, bottom=ham_n, label="垃圾短信 (spam)", color=C_SPAM)
for i, (h, s) in enumerate(zip(ham_n, spam_n)):
    ax.text(i, h / 2, str(h), ha="center", va="center", color="white", fontsize=9)
    ax.text(i, h + s / 2, str(s), ha="center", va="center", color="white", fontsize=9)
    ax.text(i, h + s + 60, f"{s/(h+s):.1%}", ha="center", fontsize=8, color="#444")
ax.set_xticks(x, splits)
ax.set_ylabel("样本数")
ax.set_title("(a) 数据集划分与类别分布", fontsize=10)
ax.legend(frameon=False, fontsize=8)
ax.set_ylim(0, max(ham_n) * 1.2)
ax.spines[["top", "right"]].set_visible(False)

ax = axes[1]
all_ham, all_spam = (df.label == "ham").sum(), (df.label == "spam").sum()
ax.pie([all_ham, all_spam], labels=[f"ham\n{all_ham}", f"spam\n{all_spam}"],
       colors=[C_HAM, C_SPAM], autopct="%1.1f%%", startangle=90,
       wedgeprops=dict(width=0.45, edgecolor="w"), textprops=dict(fontsize=9))
ax.set_title("(b) 全量数据类别比例（类别不平衡）", fontsize=10)
fig.savefig(FIG_DIR / "fig01_dataset_split.png")
plt.close(fig)

# ------------------------------------------------ 图2：短信长度分布
fig, ax = plt.subplots(figsize=(7, 3.2))
bins = np.arange(0, 80, 2)
ax.hist(df.loc[df.label == "ham", "n_tokens"], bins=bins, alpha=0.75, label="ham", color=C_HAM, density=True)
ax.hist(df.loc[df.label == "spam", "n_tokens"], bins=bins, alpha=0.75, label="spam", color=C_SPAM, density=True)
ax.axvline(64, color="#333", ls="--", lw=1)
ax.text(65, ax.get_ylim()[1] * 0.9, "max_len=64", fontsize=8)
ax.set_xlabel("短信 token 数")
ax.set_ylabel("概率密度")
ax.set_title("两类短信的长度分布", fontsize=10)
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(FIG_DIR / "fig02_length_dist.png")
plt.close(fig)

# ------------------------------------------------ 图3：高区分度关键词（对数几率比）
def token_counts(sub):
    c = Counter()
    for s in sub["clean"]:
        c.update(tokenize(s))
    return c

ham_c, spam_c = token_counts(df[df.label == "ham"]), token_counts(df[df.label == "spam"])
vocab = set(ham_c) | set(spam_c)
N_h, N_s = sum(ham_c.values()), sum(spam_c.values())
records = []
for w in vocab:
    if ham_c[w] + spam_c[w] < 8:      # 低频词不稳定，过滤
        continue
    p_h = (ham_c[w] + 1) / (N_h + len(vocab))
    p_s = (spam_c[w] + 1) / (N_s + len(vocab))
    records.append((w, np.log(p_s / p_h), spam_c[w], ham_c[w]))
score = pd.DataFrame(records, columns=["word", "log_odds", "n_spam", "n_ham"])
score.sort_values("log_odds", ascending=False).head(18).to_csv(PROCESSED_DIR / "top_spam_words.csv", index=False, encoding="utf-8-sig")

top_spam = score.sort_values("log_odds", ascending=False).head(15).iloc[::-1]
top_ham = score.sort_values("log_odds").head(15)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, d, color, title in [(axes[0], top_spam, C_SPAM, "(a) 垃圾短信高权重词"),
                            (axes[1], top_ham, C_HAM, "(b) 正常短信高权重词")]:
    ax.barh(d["word"], d["log_odds"].abs() if title.startswith("(a)") else -d["log_odds"], color=color)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("对数几率比 |log(p_spam/p_ham)|" if title.startswith("(a)") else "-log(p_spam/p_ham)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
fig.savefig(FIG_DIR / "fig03_top_words.png")
plt.close(fig)

# ------------------------------------------------ 图4：词云
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, sub, color, title in [(axes[0], df[df.label == "spam"], "Reds", "(a) spam 词云"),
                              (axes[1], df[df.label == "ham"], "Blues", "(b) ham 词云")]:
    text = " ".join(sub["clean"])
    wc = WordCloud(width=800, height=380, background_color="white",
                   colormap=color, max_words=120, random_state=42).generate(text)
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(title, fontsize=10)
fig.savefig(FIG_DIR / "fig04_wordcloud.png")
plt.close(fig)

summary = {
    "ham_len_mean": round(float(df.loc[df.label == "ham", "n_tokens"].mean()), 1),
    "spam_len_mean": round(float(df.loc[df.label == "spam", "n_tokens"].mean()), 1),
    "ham_len_p95": int(np.percentile(df.loc[df.label == "ham", "n_tokens"], 95)),
    "spam_len_p95": int(np.percentile(df.loc[df.label == "spam", "n_tokens"], 95)),
    "top_spam": top_spam["word"].tolist()[::-1][:12],
    "top_ham": top_ham["word"].tolist()[::-1][:12],
}
print(json.dumps(summary, indent=2, ensure_ascii=False))
