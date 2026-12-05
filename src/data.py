"""数据加载、清洗、划分与向量化。

数据集：UCI SMS Spam Collection v.1（5574 条英文短信，ham/spam 二分类）。
"""
import json
import re
from collections import Counter

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from config import RAW_FILE, PROCESSED_DIR, LABEL2ID, ID2LABEL, SEED

# ---------------------------------------------------------------- 正则规则
RE_URL = re.compile(r"(https?://\S+|www\.\S+)", re.I)
RE_EMAIL = re.compile(r"\S+@\S+\.\S+")
RE_PHONE = re.compile(r"\b\d[\d\-\s]{6,}\d\b")          # 7 位以上连续数字（电话/短号）
RE_MONEY = re.compile(r"[£$€¥]\s?\d+(?:[.,]\d+)?")
RE_NUM = re.compile(r"\b\d+\b")
RE_PUNCT = re.compile(r"[^a-z0-9<>\s!?.,']")
RE_SPACE = re.compile(r"\s+")
TOKEN_RE = re.compile(r"<[a-z]+>|[a-z]+(?:'[a-z]+)?|[!?.,]")


def clean_text(text: str) -> str:
    """归一化：小写 + 敏感实体占位符 + 去噪字符。占位符保留“存在性”信息但不记忆具体号码。"""
    t = text.lower()
    t = RE_URL.sub(" <url> ", t)
    t = RE_EMAIL.sub(" <email> ", t)
    t = RE_MONEY.sub(" <money> ", t)
    t = RE_PHONE.sub(" <phone> ", t)
    t = RE_NUM.sub(" <num> ", t)
    t = RE_PUNCT.sub(" ", t)
    t = RE_SPACE.sub(" ", t).strip()
    return t


def tokenize(text: str):
    return TOKEN_RE.findall(text)


# ---------------------------------------------------------------- 加载与划分
def load_raw() -> pd.DataFrame:
    rows = []
    with open(RAW_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            label, _, text = line.partition("\t")
            rows.append((label.strip(), text.strip()))
    df = pd.DataFrame(rows, columns=["label", "text"])
    return df


def build_dataset(save: bool = True):
    """清洗 → 去重 → 分层划分 8:1:1，返回三个 DataFrame。"""
    df = load_raw()
    n_raw = len(df)
    df["clean"] = df["text"].map(clean_text)
    df["n_tokens"] = df["clean"].map(lambda s: len(tokenize(s)))
    df["n_chars"] = df["text"].str.len()

    # 去重：完全相同的短信（含标签）只保留一条，避免训练/测试泄漏
    df = df[df["clean"].str.len() > 0].drop_duplicates(subset=["label", "text"]).reset_index(drop=True)
    n_dedup = len(df)

    rng = np.random.RandomState(SEED)
    idx = rng.permutation(len(df))
    train_idx, val_idx, test_idx = [], [], []
    # 分层抽样：每个类别内部按 8:1:1 切分
    from math import floor
    for label in df["label"].unique():
        cls_idx = idx[df["label"].values[idx] == label]
        n = len(cls_idx)
        n_tr, n_va = int(floor(0.8 * n)), int(floor(0.1 * n))
        train_idx += cls_idx[:n_tr].tolist()
        val_idx += cls_idx[n_tr:n_tr + n_va].tolist()
        test_idx += cls_idx[n_tr + n_va:].tolist()

    train = df.iloc[sorted(train_idx)].reset_index(drop=True)
    val = df.iloc[sorted(val_idx)].reset_index(drop=True)
    test = df.iloc[sorted(test_idx)].reset_index(drop=True)

    stats = {
        "n_raw": n_raw,
        "n_after_clean": n_dedup,
        "n_duplicated_removed": n_raw - n_dedup,
        "n_train": len(train), "n_val": len(val), "n_test": len(test),
        "spam_ratio_all": round(float((df["label"] == "spam").mean()), 4),
        "spam_ratio_train": round(float((train["label"] == "spam").mean()), 4),
        "len_mean": round(float(df["n_tokens"].mean()), 2),
        "len_p95": int(np.percentile(df["n_tokens"], 95)),
        "len_max": int(df["n_tokens"].max()),
        "vocab_size_raw": len(set(t for s in df["clean"] for t in tokenize(s))),
    }

    if save:
        df.to_csv(PROCESSED_DIR / "all.csv", index=False, encoding="utf-8-sig")
        train.to_csv(PROCESSED_DIR / "train.csv", index=False, encoding="utf-8-sig")
        val.to_csv(PROCESSED_DIR / "val.csv", index=False, encoding="utf-8-sig")
        test.to_csv(PROCESSED_DIR / "test.csv", index=False, encoding="utf-8-sig")
        (PROCESSED_DIR / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return train, val, test, stats, df


# ---------------------------------------------------------------- 词表
class Vocab:
    PAD, UNK = "<pad>", "<unk>"

    def __init__(self, itos):
        self.itos = itos
        self.stoi = {w: i for i, w in enumerate(itos)}

    @classmethod
    def build(cls, texts, min_freq=2):
        cnt = Counter(t for s in texts for t in tokenize(s))
        words = [w for w, c in cnt.most_common() if c >= min_freq]
        return cls([cls.PAD, cls.UNK] + words)

    def encode(self, text, max_len):
        ids = [self.stoi.get(t, 1) for t in tokenize(text)][:max_len]
        return ids + [0] * (max_len - len(ids))

    def __len__(self):
        return len(self.itos)

    def save(self, path):
        path.write_text("\n".join(self.itos), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls(path.read_text(encoding="utf-8").splitlines())


class SMSDataset(Dataset):
    def __init__(self, df, vocab: Vocab, max_len: int):
        self.X = [vocab.encode(t, max_len) for t in df["clean"]]
        self.y = [LABEL2ID[l] for l in df["label"]]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return torch.tensor(self.X[i], dtype=torch.long), torch.tensor(self.y[i], dtype=torch.long)


def get_dataloaders(train, val, test, vocab, max_len, batch_size, num_workers=0):
    from torch.utils.data import DataLoader
    ds = {k: SMSDataset(v, vocab, max_len) for k, v in
          [("train", train), ("val", val), ("test", test)]}
    loaders = {
        "train": DataLoader(ds["train"], batch_size=batch_size, shuffle=True, num_workers=num_workers),
        "val": DataLoader(ds["val"], batch_size=256, shuffle=False, num_workers=num_workers),
        "test": DataLoader(ds["test"], batch_size=256, shuffle=False, num_workers=num_workers),
    }
    return loaders


if __name__ == "__main__":
    tr, va, te, st, all_df = build_dataset()
    print(json.dumps(st, indent=2, ensure_ascii=False))
    for name, d in [("train", tr), ("val", va), ("test", te)]:
        print(name, len(d), (d["label"] == "spam").sum())
    print(all_df["clean"].iloc[2])
