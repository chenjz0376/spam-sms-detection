"""绘制模型结构示意图（纯 matplotlib 矢量绘制，便于插入 Word 并保持清晰）。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from config import FIG_DIR

plt.rcParams["font.family"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.bbox"] = "tight"

C1, C2, C3 = "#4C78A8", "#F58518", "#54A24B"
GREY, DARK = "#EDEFF2", "#333333"


def box(ax, x, y, w, h, text, fc="#ffffff", ec="#666666", fs=9, bold=False, tc="#222222", r=0.02):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.005,rounding_size={r}",
                       fc=fc, ec=ec, lw=1.2, zorder=2)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=tc, zorder=3, fontweight="bold" if bold else "normal", linespacing=1.4)
    return p


def arrow(ax, p1, p2, color="#666666", style="-|>", lw=1.3, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=12, lw=lw,
                                 color=color, linestyle=ls, zorder=5,
                                 connectionstyle=f"arc3,rad={rad}"))


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(8.4, 3.3))
    ax.set_xlim(0, 8.4); ax.set_ylim(0, 3.3); ax.axis("off")

    stages = [
        ("原始短信", "(号码 / URL / 金额)", GREY, "#7A8A99"),
        ("文本归一化", "小写·实体占位符·去噪", "#DCE9F5", "#7A8A99"),
        ("分词与词表映射", "ID 序列（len ≤ 64）", "#DCE9F5", "#7A8A99"),
        ("嵌入层 + 编码器", "TextCNN / BiLSTM /\nTransformer", "#FDE6D2", "#8A6D3B"),
        ("全连接 + Softmax", "P(spam | 短信)", "#FDE6D2", "#8A6D3B"),
        ("阈值判定", "ham / spam", "#DDF0DC", "#5C8A5C"),
    ]
    w, h = 2.3, 0.92
    xs = [0.38, 0.38 + w + 0.3, 0.38 + 2 * (w + 0.3)]
    positions = [(xs[0], 2.0), (xs[1], 2.0), (xs[2], 2.0),
                 (xs[2], 0.65), (xs[1], 0.65), (xs[0], 0.65)]
    for (txt, sub, fc, ec), (x, y) in zip(stages, positions):
        box(ax, x, y, w, h, "", fc=fc, ec=ec)
        ax.text(x + w / 2, y + h * 0.66, txt, ha="center", va="center", fontsize=8.6,
                fontweight="bold", color="#222222", zorder=4)
        ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center", fontsize=7.4,
                color="#444444", zorder=4, linespacing=1.2)
    # 箭头：第一行向右，然后折返第二行向左
    for i in range(2):
        arrow(ax, (xs[i] + w, 2.46), (xs[i] + w + 0.3, 2.46))
    arrow(ax, (xs[2] + w / 2, 2.0), (xs[2] + w / 2, 1.6))
    for i in range(2, 4):
        arrow(ax, (xs[2] - (i - 2) * (w + 0.3) + 0.0, 1.11), (xs[1] - (i - 2) * (w + 0.3), 1.11))
    ax.text(0.38, 3.02, "训练 / 推理数据流", fontsize=10, fontweight="bold", color=DARK)
    ax.text(0.38, 0.22, "推理阶段复用训练集词表与最优权重；判定阈值在验证集上确定，test 集不参与任何调参。",
            fontsize=7.2, color="#666666")
    fig.savefig(FIG_DIR / "fig05_pipeline.png", dpi=240)
    plt.close(fig)


def fig_textcnn():
    fig, ax = plt.subplots(figsize=(12, 5.6))
    ax.set_xlim(0, 12); ax.set_ylim(0, 5.6); ax.axis("off")

    tokens = ["free", "entry", "in", "<num>", "wkly", "comp", "win", "fa", "cup", "final", "<phone>"]
    # ---- 词向量矩阵
    mx, my, cw, ch = 0.35, 3.55, 0.62, 0.155
    ax.add_patch(Rectangle((mx, my), cw, ch * len(tokens), fc="#EEF3F8", ec="#7A8A99", lw=1.1, zorder=2))
    for i, t in enumerate(tokens):
        y = my + ch * (len(tokens) - 1 - i)
        if t.startswith("<"):
            ax.add_patch(Rectangle((mx, y), cw, ch, fc="#FBDDDD", ec="#E45756", lw=0.5, zorder=3))
        ax.text(mx + cw / 2, y + ch / 2, t, ha="center", va="center", fontsize=7.2, zorder=4)
    ax.text(mx + cw / 2, my + ch * len(tokens) + 0.16, "词向量矩阵", ha="center", fontsize=8.5, fontweight="bold")
    ax.text(mx + cw / 2, my - 0.18, "64 × 128", ha="center", fontsize=7.5, color="#666666")

    # ---- 卷积核
    blocks = [(2, C1, 4.55), (3, C2, 3.55), (4, C3, 2.35)]
    conv_x = 2.35
    for k, color, by in blocks:
        hh = ch * k
        r = Rectangle((conv_x, by), cw, hh, fc=color, ec=color, alpha=0.75, lw=1.0, zorder=3)
        ax.add_patch(r)
        ax.text(conv_x + cw / 2, by + hh / 2, f"{k}×128", ha="center", va="center",
                fontsize=7.5, color="white", fontweight="bold", zorder=4)
        ax.text(conv_x + cw + 0.06, by + hh / 2, f"核宽 {k}", fontsize=7.5, color="#444444", va="center")
        arrow(ax, (mx + cw + 0.02, by + hh / 2), (conv_x - 0.02, by + hh / 2), color=color, rad=-0.15)

    # ---- 特征图 & 池化
    fm_x = 4.15
    for (k, color, by), n_ch in zip(blocks, [1, 1, 1]):
        ax.add_patch(Rectangle((fm_x, by + ch), 0.28, ch * (k + 0.2), fc=color, ec=color, alpha=0.9, zorder=3))
        ax.text(fm_x + 0.14, by + ch + ch * (k + 0.2) / 2, "", fontsize=7)
        arrow(ax, (conv_x + cw + 0.02, by + ch * k / 2), (fm_x - 0.02, by + ch * k / 2), color=color)
        ax.text(fm_x + 0.14, by - 0.22, "ReLU", ha="center", fontsize=6.8, color="#555555")

    ax.text(fm_x + 0.14, 5.42, "卷积+ReLU", ha="center", fontsize=8, fontweight="bold")

    # ---- 1-max pooling
    pool_x = 5.15
    for (k, color, by), val in zip(blocks, [0.86, 0.92, 0.78]):
        cy = by + ch * k / 2
        ax.add_patch(plt.Circle((pool_x, cy), 0.2, fc="white", ec=color, lw=1.5, zorder=4))
        ax.text(pool_x, cy, "max", ha="center", va="center", fontsize=6.6, color=color, fontweight="bold", zorder=5)
        arrow(ax, (fm_x + 0.30, cy), (pool_x - 0.22, cy), color=color)
        arrow(ax, (pool_x + 0.22, cy), (6.15, 4.55 if k == 2 else (3.95 if k == 3 else 3.35)), color=color, rad=0.05)
    ax.text(pool_x, 5.42, "1-max 池化", ha="center", fontsize=8, fontweight="bold")

    # ---- 拼接向量
    vec_x, vec_y = 6.15, 3.0
    for i, color in enumerate([C1, C2, C3]):
        ax.add_patch(Rectangle((vec_x, vec_y + i * 0.28), 0.75, 0.26, fc=color, alpha=0.8, ec="white", lw=0.8, zorder=3))
    ax.text(vec_x + 0.37, vec_y + 0.98, "拼接 300 维", ha="center", fontsize=8, fontweight="bold")
    ax.text(vec_x + 0.37, vec_y - 0.2, "3 × 100", ha="center", fontsize=7.2, color="#666666")

    # ---- dropout + FC + softmax
    box(ax, 7.55, 3.3, 1.15, 0.85, "Dropout\np = 0.5", fc=GREY, ec="#8A8A8A", fs=8)
    arrow(ax, (vec_x + 0.78, vec_y + 0.5), (7.53, 3.72))
    box(ax, 9.15, 3.3, 1.0, 0.85, "全连接\n300→2", fc="#FDE6D2", ec="#C98B4B", fs=8)
    arrow(ax, (8.72, 3.72), (9.13, 3.72))
    box(ax, 10.55, 3.3, 0.95, 0.85, "Softmax", fc="#DDF0DC", ec="#5C8A5C", fs=8)
    arrow(ax, (10.17, 3.72), (10.53, 3.72))

    # ---- 输出
    box(ax, 10.35, 1.75, 1.35, 0.62, "ham  0.03", fc="white", ec=C1, fs=7.6)
    box(ax, 10.35, 2.5, 1.35, 0.62, "spam 0.97", fc="white", ec="#E45756", fs=7.6)
    arrow(ax, (11.02, 3.28), (11.02, 3.14), color="#999999")

    ax.text(0.35, 0.55,
            "TextCNN 通过多种宽度的卷积核捕获“free entry”“win”“claim prize”等 n-gram 诈骗话术片段，\n"
            "最大池化保留每个特征通道的最强响应，对短信长度变化天然鲁棒。",
            fontsize=8.5, color="#444444", linespacing=1.6)
    fig.savefig(FIG_DIR / "fig06_textcnn.png", dpi=220)
    plt.close(fig)


def fig_models_compare():
    """三个模型的编码器结构对比（简图）。"""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    titles = ["(a) TextCNN：局部 n-gram 特征", "(b) BiLSTM + Attention：序列上下文",
              "(c) Transformer：全局自注意力"]
    for ax, t in zip(axes, titles):
        ax.set_xlim(0, 4); ax.set_ylim(0, 4); ax.axis("off")
        ax.set_title(t, fontsize=9.5)
    # CNN
    ax = axes[0]
    box(ax, 1.2, 3.0, 1.6, 0.55, "词向量 64×128", fc=GREY, fs=8)
    for i, (k, c) in enumerate([(2, C1), (3, C2), (4, C3)]):
        box(ax, 0.35 + i * 1.15, 2.0, 0.95, 0.5, f"Conv {k}", fc="white", ec=c, fs=8)
        arrow(ax, (2.0, 2.98), (0.82 + i * 1.15, 2.52), color=c, rad=0.0)
        box(ax, 0.35 + i * 1.15, 1.2, 0.95, 0.45, "max-pool", fc="white", ec=c, fs=7.5)
        arrow(ax, (0.82 + i * 1.15, 1.98), (0.82 + i * 1.15, 1.67), color=c)
    box(ax, 0.9, 0.35, 2.2, 0.5, "拼接 → FC → Softmax", fc="#FDE6D2", fs=8)
    for i in range(3):
        arrow(ax, (0.82 + i * 1.15, 1.18), (1.4 + i * 0.55, 0.87), color="#999999")
    # LSTM
    ax = axes[1]
    box(ax, 1.3, 3.0, 1.4, 0.55, "词向量 64×128", fc=GREY, fs=8)
    for i in range(4):
        box(ax, 0.35 + i * 0.9, 1.95, 0.62, 0.5, "LSTM", fc="white", ec="#4C78A8", fs=7)
        if i:
            arrow(ax, (0.35 + i * 0.9 - 0.06, 2.2), (0.35 + i * 0.9, 2.2), color="#4C78A8", style="<|-|>")
    arrow(ax, (2.0, 2.98), (2.0, 2.47), color="#4C78A8")
    ax.annotate("", xy=(0.35, 2.6), xytext=(3.55, 2.6),
                arrowprops=dict(arrowstyle="<|-|>", color="#E45756", lw=1.1, ls="--"))
    ax.text(2.0, 2.68, "双向", fontsize=7, color="#E45756", ha="center")
    box(ax, 0.55, 1.15, 2.9, 0.45, "Attention 加权池化 + Max 池化", fc="white", ec="#F58518", fs=7.5)
    arrow(ax, (2.0, 1.93), (2.0, 1.62), color="#F58518")
    box(ax, 0.9, 0.35, 2.2, 0.5, "FC → Softmax", fc="#FDE6D2", fs=8)
    arrow(ax, (2.0, 1.13), (2.0, 0.87))
    # Transformer
    ax = axes[2]
    box(ax, 1.15, 3.0, 1.7, 0.55, "词向量 + 位置编码", fc=GREY, fs=7.8)
    box(ax, 0.7, 2.0, 2.6, 0.55, "多头自注意力 (4 heads)", fc="white", ec="#54A24B", fs=8)
    arrow(ax, (2.0, 2.98), (2.0, 2.57), color="#54A24B")
    box(ax, 0.7, 1.25, 2.6, 0.5, "前馈网络 + 残差 + LayerNorm", fc="white", ec="#54A24B", fs=7.6)
    arrow(ax, (2.0, 1.98), (2.0, 1.77), color="#54A24B")
    ax.text(3.5, 2.28, "×2 层", fontsize=7, color="#54A24B")
    box(ax, 0.9, 0.4, 2.2, 0.5, "掩码均值池化 → FC", fc="#FDE6D2", fs=7.8)
    arrow(ax, (2.0, 1.23), (2.0, 0.92), color="#54A24B")
    fig.savefig(FIG_DIR / "fig07_models.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    fig_pipeline()
    fig_textcnn()
    fig_models_compare()
    print("done")
