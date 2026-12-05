"""结果分析：错误样本抽取、实体触发统计、阈值敏感性曲线。"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FIG_DIR, RES_DIR, PROCESSED_DIR
from utils import compute_metrics, confusion

plt.rcParams["font.family"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

TEST = pd.read_csv(PROCESSED_DIR / "test.csv")
y_test = np.load(RES_DIR / "y_test.npy")


def entity_figure():
    """两类短信中“占位符实体”的出现比例——说明归一化后保留的结构信号。"""
    ents = ["<url>", "<phone>", "<num>", "<money>"]
    names = ["URL", "电话号码", "数字", "金额符号"]
    df = pd.read_csv(PROCESSED_DIR / "all.csv")
    ham = [(df[df.label == "ham"]["clean"].str.contains(e, regex=False)).mean() for e in ents]
    spam = [(df[df.label == "spam"]["clean"].str.contains(e, regex=False)).mean() for e in ents]
    x = np.arange(len(ents))
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    ax.bar(x - 0.18, ham, 0.35, label="正常短信", color="#4C78A8")
    ax.bar(x + 0.18, spam, 0.35, label="垃圾短信", color="#E45756")
    for i, (h, s) in enumerate(zip(ham, spam)):
        ax.text(i - 0.18, h + 0.01, f"{h:.1%}", ha="center", fontsize=7.5)
        ax.text(i + 0.18, s + 0.01, f"{s:.1%}", ha="center", fontsize=7.5)
    ax.set_xticks(x, names)
    ax.set_ylabel("含该实体的短信比例")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25, ls=":")
    ax.set_title("归一化后实体占位符在两类短信中的分布", fontsize=9.5)
    fig.savefig(FIG_DIR / "fig13_entity.png")
    plt.close(fig)
    return {n: {"ham": round(float(h), 3), "spam": round(float(s), 3)} for n, h, s in zip(names, ham, spam)}


def threshold_figure():
    """阈值 - 指标曲线（最佳模型 + 集成）。"""
    tags = [("textcnn_base", "TextCNN"), ("bilstm_base", "BiLSTM"), ("ensemble", "Ensemble")]
    grid = np.linspace(0.05, 0.95, 91)
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    for (tag, name), c in zip(tags, ["#4C78A8", "#F58518", "#E45756"]):
        p = np.load(RES_DIR / f"prob_test_{tag}.npy")
        f1 = [compute_metrics(y_test, p, t)["f1"] for t in grid]
        pr = [compute_metrics(y_test, p, t)["precision"] for t in grid]
        rc = [compute_metrics(y_test, p, t)["recall"] for t in grid]
        ax.plot(grid, f1, lw=1.8, color=c, label=f"{name} F1")
        ax.plot(grid, pr, lw=0.9, ls="--", color=c, alpha=0.6)
        ax.plot(grid, rc, lw=0.9, ls=":", color=c, alpha=0.6)
    ax.axvline(0.5, color="#333", lw=0.8, ls="--")
    ax.set_xlabel("判定阈值 t")
    ax.set_ylabel("得分")
    ax.set_title("阈值对各指标的影响（实线 F1，虚线 Precision，点线 Recall）", fontsize=8.8)
    ax.legend(frameon=False, fontsize=7)
    ax.grid(alpha=0.25, ls=":")
    fig.savefig(FIG_DIR / "fig14_threshold.png")
    plt.close(fig)


def errors(tag="textcnn_base"):
    p = np.load(RES_DIR / f"prob_test_{tag}.npy")
    m = compute_metrics(y_test, p)
    thr = m["threshold"]
    pred = (p >= thr).astype(int)
    df = TEST.copy()
    df["prob"] = p
    df["pred"] = pred
    err = df[df["pred"] != y_test].copy()
    # 漏报（spam→ham）按概率从高到低排，误报（ham→spam）按概率从低到高排
    fn = err[(err.label == "spam")].sort_values("prob", ascending=False)
    fp = err[(err.label == "ham")].sort_values("prob")
    fn.to_csv(RES_DIR / f"errors_fn_{tag}.csv", index=False, encoding="utf-8-sig")
    fp.to_csv(RES_DIR / f"errors_fp_{tag}.csv", index=False, encoding="utf-8-sig")
    return {"n_fn": len(fn), "n_fp": len(fp), "fn": fn.head(6).to_dict("records"),
            "fp": fp.head(6).to_dict("records")}


if __name__ == "__main__":
    out = {"entity": entity_figure(), "errors_textcnn": errors("textcnn_base")}
    if (RES_DIR / "prob_test_ensemble.npy").exists():
        threshold_figure()
    else:
        threshold_figure.__doc__ = "缺少集成概率，跳过阈值曲线"
    print(json.dumps(out, indent=2, ensure_ascii=False)[:3000])
