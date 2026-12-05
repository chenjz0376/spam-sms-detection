"""鲁棒性测试：对垃圾短信做字符级扰动，观察召回率下降幅度。

模拟黑产规避关键词过滤的常见手段：leet 替换、插入噪声符号、随机大小写。
"""
import json
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from config import FIG_DIR, RES_DIR, PROCESSED_DIR
from predict import load, predict as infer

plt.rcParams["font.family"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

random.seed(42)
TRAIN = pd.read_csv(PROCESSED_DIR / "train.csv")
TEST = pd.read_csv(PROCESSED_DIR / "test.csv")
spam = TEST[TEST.label == "spam"]["text"].tolist()
ham = TEST[TEST.label == "ham"]["text"].tolist()

LEET = {"a": "4", "e": "3", "i": "1", "o": "0", "s": "5", "t": "7"}
NOISE = list("|*^~#@")


def leet(t):
    return "".join(LEET.get(c.lower(), c) if c.isalpha() else c for c in t)


def insert_noise(t):
    out = list(t)
    for _ in range(3):
        out.insert(random.randrange(len(out)), random.choice(NOISE))
    return "".join(out)


def rand_case(t):
    return "".join(c.upper() if random.random() < 0.5 else c.lower() for c in t)


CONDS = [("原始", lambda t: t), ("leet 替换", leet), ("插入噪声符", insert_noise), ("随机大小写", rand_case)]

# ---- TextCNN
model, vocab, cfg = load("textcnn_base")


def rec_tc(texts):
    p, _ = infer(texts, model, vocab, cfg.max_len, 0.5)
    return float((p >= 0.5).mean())


# ---- 字符级 TF-IDF + LR
pipe = LogisticRegression(C=10, max_iter=2000)
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True, lowercase=False)
Xtr = vec.fit_transform(TRAIN["clean"])
pipe.fit(Xtr, (TRAIN.label == "spam").astype(int))
Xval = vec.transform(TRAIN["clean"])


def rec_char(texts):
    from data import clean_text
    X = vec.transform([clean_text(t) for t in texts])
    return float((pipe.predict_proba(X)[:, 1] >= 0.5).mean())


res = {"textcnn": {}, "char_tfidf_lr": {}, "ham_fpr": {}}
for name, fn in CONDS:
    res["textcnn"][name] = round(rec_tc([fn(t) for t in spam]), 4)
    res["char_tfidf_lr"][name] = round(rec_char([fn(t) for t in spam]), 4)

(RES_DIR / "robustness.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

names = [c[0] for c in CONDS]
fig, ax = plt.subplots(figsize=(6.6, 3.1))
x = np.arange(len(names))
ax.bar(x - 0.19, [res["textcnn"][n] for n in names], 0.36, label="TextCNN", color="#4C78A8")
ax.bar(x + 0.19, [res["char_tfidf_lr"][n] for n in names], 0.36, label="字符 TF-IDF + LR", color="#F58518")
for i, n in enumerate(names):
    ax.text(i - 0.19, res["textcnn"][n] + 0.01, f"{res['textcnn'][n]:.2f}", ha="center", fontsize=7.5)
    ax.text(i + 0.19, res["char_tfidf_lr"][n] + 0.01, f"{res['char_tfidf_lr'][n]:.2f}", ha="center", fontsize=7.5)
ax.set_xticks(x, names)
ax.set_ylim(0, 1.05)
ax.set_ylabel("垃圾短信召回率")
ax.set_title("字符级扰动下的召回率（测试集 65 条 spam）", fontsize=9.5)
ax.legend(frameon=False, fontsize=8)
ax.grid(axis="y", alpha=0.25, ls=":")
fig.savefig(FIG_DIR / "fig16_robustness.png")
plt.close(fig)
print(json.dumps(res, indent=2, ensure_ascii=False))
