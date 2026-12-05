"""5 折交叉验证：在小样本场景下给出比单次划分更稳健的性能估计（均值 ± 标准差）。"""
import argparse
import json

import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader

from config import Config, RES_DIR, set_seed
from data import Vocab, SMSDataset, build_dataset
from models import build_model
from utils import compute_metrics, dump_json


def cv_baseline(make_pipe, texts, labels, n_splits=5):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores = []
    for tr, te in skf.split(texts, labels):
        pipe = make_pipe()
        pipe.fit([texts[i] for i in tr], [labels[i] for i in tr])
        prob = pipe.predict_proba([texts[i] for i in te])[:, 1]
        scores.append(compute_metrics([1 if labels[i] == "spam" else 0 for i in te], prob, 0.5))
    return scores


def cv_textcnn(texts, labels, n_splits=5, epochs=15):
    torch.set_num_threads(10)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores = []
    y_all = np.array([1 if l == "spam" else 0 for l in labels])
    for fold, (tr, te) in enumerate(skf.split(texts, labels)):
        set_seed(42 + fold)
        cfg = Config(epochs=epochs)
        vocab = Vocab.build([texts[i] for i in tr], min_freq=2)
        ds_tr = SMSDataset.__new__(SMSDataset)
        ds_tr.X = [vocab.encode(texts[i], cfg.max_len) for i in tr]
        ds_tr.y = [int(y_all[i]) for i in tr]
        ds_te = SMSDataset.__new__(SMSDataset)
        ds_te.X = [vocab.encode(texts[i], cfg.max_len) for i in te]
        ds_te.y = [int(y_all[i]) for i in te]
        ltr = DataLoader(ds_tr, batch_size=64, shuffle=True)
        lte = DataLoader(ds_te, batch_size=256)
        model = build_model("textcnn", len(vocab), cfg)
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        crit = nn.CrossEntropyLoss()
        for _ in range(epochs):
            model.train()
            for x, y in ltr:
                opt.zero_grad()
                crit(model(x), y).backward()
                opt.step()
        model.eval()
        probs = []
        with torch.no_grad():
            for x, y in lte:
                probs.append(torch.softmax(model(x), 1)[:, 1].numpy())
        scores.append(compute_metrics(y_all[te], np.concatenate(probs), 0.5))
    return scores


def summarize(scores):
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    return {k: {"mean": round(float(np.mean([s[k] for s in scores])), 4),
                "std": round(float(np.std([s[k] for s in scores])), 4)} for k in keys}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", default="all", choices=["all", "baseline", "textcnn"])
    args = ap.parse_args()
    train, val, test, _, df = build_dataset(save=False)
    texts, labels = df["clean"].tolist(), df["label"].tolist()

    out = {}
    if args.what in ("all", "baseline"):
        out["tfidf+NB"] = summarize(cv_baseline(
            lambda: Pipeline([("v", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=False)),
                              ("c", MultinomialNB(alpha=0.1))]), texts, labels))
        out["tfidf+SVM"] = summarize(cv_baseline(
            lambda: Pipeline([("v", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=False)),
                              ("c", LogisticRegression(C=10, max_iter=2000))]), texts, labels))
    if args.what in ("all", "textcnn"):
        out["textcnn"] = summarize(cv_textcnn(texts, labels, epochs=15))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    dump_json(out, RES_DIR / f"cv_{args.what}.json")
