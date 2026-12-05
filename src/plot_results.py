"""汇总实验结果，绘制训练曲线、模型对比、PR/ROC 与混淆矩阵。"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

from config import FIG_DIR, RES_DIR
from utils import compute_metrics, confusion

plt.rcParams["font.family"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

DISP = {
    "tfidf+NB": "TF-IDF + NB", "tfidf+LR": "TF-IDF + LR", "tfidf+SVM": "TF-IDF + SVM",
    "char-tfidf+LR": "Char-TF-IDF + LR",
    "textcnn_base": "TextCNN", "bilstm_base": "BiLSTM-Attn", "transformer_base": "Transformer",
    "bertmini": "BERT-mini", "ensemble": "Ensemble (投票)",
    "textcnn_cw": "TextCNN + 类别权重", "textcnn_ls": "TextCNN + 标签平滑",
    "textcnn_emb64": "TextCNN (emb=64)", "textcnn_emb256": "TextCNN (emb=256)",
    "textcnn_len32": "TextCNN (max_len=32)", "textcnn_len128": "TextCNN (max_len=128)",
    "textcnn_do3": "TextCNN (dropout=0.3)", "textcnn_s123": "TextCNN (seed=123)",
    "textcnn_s2024": "TextCNN (seed=2024)",
}
ORDER = ["tfidf+NB", "tfidf+LR", "tfidf+SVM", "char-tfidf+LR",
         "textcnn_base", "bilstm_base", "transformer_base", "bertmini", "ensemble"]
MAIN_ORDER = [k for k in ORDER if (RES_DIR / f"prob_test_{k}.npy").exists()]


def load_runs():
    runs, baselines = {}, json.loads((RES_DIR / "baselines.json").read_text(encoding="utf-8"))
    for p in RES_DIR.glob("run_*.json"):
        d = json.loads(p.read_text(encoding="utf-8"))
        runs[d["result"]["tag"]] = d
    return runs, {b["name"]: b for b in baselines}


def table_rows(runs, bases):
    rows = []
    for k in MAIN_ORDER:
        if k == "ensemble":
            continue
        if k in bases:
            m = bases[k]["test@0.5"]
        elif k in runs:
            m = runs[k]["result"]["test@0.5"]
        else:
            continue
        rows.append((k, m))
    if (RES_DIR / "ensemble.json").exists():
        e = json.loads((RES_DIR / "ensemble.json").read_text(encoding="utf-8"))
        rows.append(("ensemble", e["test@0.5"]))
    return rows


def fig_curves(runs):
    keys = [k for k in ["textcnn_base", "bilstm_base", "transformer_base", "bertmini"] if k in runs]
    colors = ["#4C78A8", "#F58518", "#54A24B", "#B279A2"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    for k, c in zip(keys, colors):
        h = runs[k]["history"]
        ep = [r["epoch"] for r in h]
        axes[0].plot(ep, [r["train_loss"] for r in h], "o-", ms=3, lw=1.4, color=c, label=DISP.get(k, k))
        axes[1].plot(ep, [r["val_loss"] for r in h], "o-", ms=3, lw=1.4, color=c, label=DISP.get(k, k))
        axes[2].plot(ep, [r["val_f1"] for r in h], "o-", ms=3, lw=1.4, color=c, label=DISP.get(k, k))
    for ax, t, yl in zip(axes, ["(a) 训练损失", "(b) 验证损失", "(c) 验证集 spam-F1"], ["交叉熵损失", "交叉熵损失", "F1"]):
        ax.set_title(t, fontsize=9.5)
        ax.set_xlabel("epoch")
        ax.set_ylabel(yl, fontsize=9)
        ax.grid(alpha=0.25, ls=":")
    axes[2].legend(frameon=False, fontsize=7.5)
    # 给纵轴留出上边距，避免曲线贴边（如 BiLSTM 第 1 轮验证损失 0.191）
    for i in (0, 1):
        lo, hi = axes[i].get_ylim()
        axes[i].set_ylim(0, hi * 1.08)
    lo, hi = axes[2].get_ylim()
    axes[2].set_ylim(max(0.6, lo - 0.03), min(1.0, hi + 0.015))
    fig.savefig(FIG_DIR / "fig08_train_curves.png")
    plt.close(fig)


def fig_compare(rows):
    metrics = [("accuracy", "准确率"), ("precision", "精确率"), ("recall", "召回率"),
               ("f1", "F1"), ("roc_auc", "AUC")]
    names = [DISP.get(k, k) for k, _ in rows]
    x = np.arange(len(names))
    w = 0.16
    fig, ax = plt.subplots(figsize=(11, 3.6))
    cmap = plt.get_cmap("Blues")
    for i, (key, lab) in enumerate(metrics):
        vals = [m[key] for _, m in rows]
        ax.bar(x + (i - 2) * w, vals, w, label=lab, color=cmap(0.35 + i * 0.14), edgecolor="white", lw=0.4)
    ax.set_xticks(x, names, rotation=18, ha="right", fontsize=8)
    ax.set_ylim(0.75, 1.005)
    ax.set_ylabel("得分")
    ax.axhline(1.0, color="#999999", lw=0.7, ls="--")
    ax.legend(ncol=5, frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.grid(axis="y", alpha=0.25, ls=":")
    ax.set_title("各模型在测试集上的指标对比（阈值 0.5）", fontsize=10, pad=24)
    fig.savefig(FIG_DIR / "fig09_compare.png")
    plt.close(fig)


def fig_roc_pr(y_test):
    keys = [k for k in MAIN_ORDER]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    cmap = plt.get_cmap("tab10")
    for i, k in enumerate(keys):
        p = np.load(RES_DIR / f"prob_test_{k}.npy")
        fpr, tpr, _ = roc_curve(y_test, p)
        pr, rc, _ = precision_recall_curve(y_test, p)
        m = compute_metrics(y_test, p)
        axes[0].plot(fpr, tpr, lw=1.5, color=cmap(i), label=f"{DISP.get(k,k)} (AUC={m['roc_auc']:.3f})")
        axes[1].plot(rc, pr, lw=1.5, color=cmap(i), label=f"{DISP.get(k,k)} (AP={m['pr_auc']:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set_xlabel("假阳率 FPR"); axes[0].set_ylabel("真阳率 TPR")
    axes[0].set_title("(a) ROC 曲线", fontsize=9.5)
    axes[1].set_xlabel("召回率 Recall"); axes[1].set_ylabel("精确率 Precision")
    axes[1].set_title("(b) Precision-Recall 曲线", fontsize=9.5)
    for ax in axes:
        ax.legend(frameon=False, fontsize=6.8, loc="lower left" if ax is axes[0] else "lower left")
        ax.grid(alpha=0.25, ls=":")
    fig.savefig(FIG_DIR / "fig10_roc_pr.png")
    plt.close(fig)


def fig_confusion(y_test):
    keys = [k for k in ["textcnn_base", "bilstm_base", "transformer_base", "bertmini", "ensemble"] if
            (RES_DIR / f"prob_test_{k}.npy").exists()]
    n = len(keys)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.3 * cols, 2.9 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, k in zip(axes, keys):
        p = np.load(RES_DIR / f"prob_test_{k}.npy")
        cm = confusion(y_test, p, 0.5)
        im = ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=12,
                        color="white" if cm[i, j] > cm.max() / 2 else "#333333")
        ax.set_xticks([0, 1], ["ham", "spam"], fontsize=8)
        ax.set_yticks([0, 1], ["ham", "spam"], fontsize=8)
        ax.set_xlabel("预测标签", fontsize=8)
        ax.set_ylabel("真实标签", fontsize=8)
        m = compute_metrics(y_test, p)
        ax.set_title(f"{DISP.get(k,k)}\nAcc={m['accuracy']:.3f}  F1={m['f1']:.3f}", fontsize=8.5)
        ax.spines[:].set_visible(False)
    for ax in axes[len(keys):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig11_confusion.png")
    plt.close(fig)


def fig_prob_dist(y_test):
    keys = [k for k in ["textcnn_base", "bilstm_base", "transformer_base", "bertmini"] if
            (RES_DIR / f"prob_test_{k}.npy").exists()]
    fig, axes = plt.subplots(1, len(keys), figsize=(3.1 * len(keys), 2.7), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, k in zip(axes, keys):
        p = np.load(RES_DIR / f"prob_test_{k}.npy")
        ax.hist(p[y_test == 0], bins=30, alpha=0.7, color="#4C78A8", label="真实 ham")
        ax.hist(p[y_test == 1], bins=30, alpha=0.7, color="#E45756", label="真实 spam")
        ax.set_yscale("log")
        ax.axvline(0.5, color="#333", ls="--", lw=0.9)
        ax.set_title(DISP.get(k, k), fontsize=9)
        ax.set_xlabel("P(spam)")
        ax.grid(alpha=0.2, ls=":")
    axes[0].set_ylabel("样本数(对数)")
    axes[0].legend(frameon=False, fontsize=7)
    fig.savefig(FIG_DIR / "fig12_prob_dist.png")
    plt.close(fig)


def fig_ablation(runs):
    variants = ["textcnn_base", "textcnn_cw", "textcnn_ls", "textcnn_emb64", "textcnn_emb256",
                "textcnn_len32", "textcnn_len128", "textcnn_do3"]
    variants = [v for v in variants if v in runs]
    labels = [DISP.get(v, v).replace("TextCNN", "基线" if v == "textcnn_base" else "TextCNN") for v in variants]
    f1 = [runs[v]["result"]["test@0.5"]["f1"] for v in variants]
    pr = [runs[v]["result"]["test@0.5"]["precision"] for v in variants]
    rc = [runs[v]["result"]["test@0.5"]["recall"] for v in variants]
    base = runs["textcnn_base"]["result"]["test@0.5"]["f1"]

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.6), gridspec_kw={"width_ratios": [1.55, 1]})
    ax = axes[0]
    colors = ["#4C78A8" if v == "textcnn_base" else "#9ECAE1" for v in variants]
    bars = ax.bar(range(len(variants)), f1, 0.6, color=colors, edgecolor="white")
    for i, (b, v) in enumerate(zip(bars, f1)):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.4f}", ha="center", fontsize=7.5)
    ax.axhline(base, color="#E45756", ls="--", lw=1.0)
    ax.set_xticks(range(len(variants)), labels, rotation=22, ha="right", fontsize=7.6)
    ax.set_ylim(min(f1) - 0.03, max(f1) + 0.02)
    ax.set_ylabel("测试集 F1")
    ax.set_title("(a) 各消融变体的 F1（红虚线为基线）", fontsize=9.5)
    ax.grid(axis="y", alpha=0.25, ls=":")

    ax = axes[1]
    ax.scatter(pr, rc, s=46, c="#4C78A8", zorder=3)
    for p_, r_, lab in zip(pr, rc, labels):
        ax.annotate(lab.replace("TextCNN", "").strip() or "基线", (p_, r_), fontsize=6.3,
                    xytext=(-6, 7), textcoords="offset points", ha="right")
    ax.margins(x=0.18, y=0.16)
    ax.set_xlabel("精确率"); ax.set_ylabel("召回率")
    ax.set_title("(b) 精确率-召回率平面", fontsize=9.5)
    ax.grid(alpha=0.25, ls=":")
    fig.savefig(FIG_DIR / "fig15_ablation.png")
    plt.close(fig)


if __name__ == "__main__":
    runs, bases = load_runs()
    y_test = np.load(RES_DIR / "y_test.npy")
    rows = table_rows(runs, bases)
    fig_curves(runs)
    fig_compare(rows)
    fig_roc_pr(y_test)
    fig_confusion(y_test)
    fig_prob_dist(y_test)
    if all(v in runs for v in ["textcnn_base", "textcnn_cw"]):
        fig_ablation(runs)
    out = [{"name": k, **{kk: round(vv, 4) for kk, vv in m.items()}} for k, m in rows]
    (RES_DIR / "summary_table.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    for r in out:
        print(r)
