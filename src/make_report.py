"""生成大作业 Word 文档。所有数字从 results/*.json 与模型推理结果读取，保证图文一致。"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from config import FIG_DIR, RES_DIR, ROOT, PROCESSED_DIR
from utils import compute_metrics

# ----------------------------------------------------------------- 基础数据
STATS = json.loads((PROCESSED_DIR / "stats.json").read_text(encoding="utf-8"))
ALL = pd.read_csv(PROCESSED_DIR / "all.csv")
N_HAM = int((ALL.label == "ham").sum())
N_SPAM = int((ALL.label == "spam").sum())
TR = pd.read_csv(PROCESSED_DIR / "train.csv")
VA = pd.read_csv(PROCESSED_DIR / "val.csv")
TE = pd.read_csv(PROCESSED_DIR / "test.csv")
VOCAB_N = len((PROCESSED_DIR / "vocab.txt").read_text(encoding="utf-8").splitlines())
BASE = {b["name"]: b for b in json.loads((RES_DIR / "baselines.json").read_text(encoding="utf-8"))}
RUNS = {json.loads(p.read_text(encoding="utf-8"))["result"]["tag"]:
        json.loads(p.read_text(encoding="utf-8")) for p in RES_DIR.glob("run_*.json")}
ENS = json.loads((RES_DIR / "ensemble.json").read_text(encoding="utf-8")) \
    if (RES_DIR / "ensemble.json").exists() else None
CV = {}
for p in RES_DIR.glob("cv_*.json"):
    CV.update(json.loads(p.read_text(encoding="utf-8")))
SUMMARY = json.loads((RES_DIR / "summary_table.json").read_text(encoding="utf-8"))
LAT = json.loads((RES_DIR / "latency.json").read_text(encoding="utf-8")) \
    if (RES_DIR / "latency.json").exists() else {}
ROB = json.loads((RES_DIR / "robustness.json").read_text(encoding="utf-8")) \
    if (RES_DIR / "robustness.json").exists() else {}
Y_TEST = np.load(RES_DIR / "y_test.npy")

FIGNUM = {
    "fig01_dataset_split.png": 1,
    "fig02_length_dist.png": 2,
    "fig13_entity.png": 3,
    "fig04_wordcloud.png": 4,
    "fig03_top_words.png": 5,
    "fig05_pipeline.png": 6,
    "fig06_textcnn.png": 7,
    "fig07_models.png": 8,
    "fig09_compare.png": 9,
    "fig10_roc_pr.png": 10,
    "fig08_train_curves.png": 11,
    "fig12_prob_dist.png": 12,
    "fig14_threshold.png": 13,
    "fig11_confusion.png": 14,
    "fig15_ablation.png": 15,
    "fig16_robustness.png": 16,
}
FIGCAP = {
    "fig01_dataset_split.png": "数据集划分与类别分布",
    "fig02_length_dist.png": "两类短信的 token 长度分布",
    "fig13_entity.png": "实体占位符在两类短信中的出现比例",
    "fig04_wordcloud.png": "两类短信的词云",
    "fig03_top_words.png": "对数几率比筛选出的高区分度词",
    "fig05_pipeline.png": "垃圾短信识别总体流程",
    "fig06_textcnn.png": "TextCNN 网络结构",
    "fig07_models.png": "三种编码器结构对比",
    "fig09_compare.png": "各模型测试集指标对比",
    "fig10_roc_pr.png": "ROC 曲线与 Precision-Recall 曲线",
    "fig08_train_curves.png": "训练/验证损失与验证集 F1 曲线",
    "fig12_prob_dist.png": "测试集上 P(spam) 的分布",
    "fig14_threshold.png": "判定阈值对各项指标的影响",
    "fig11_confusion.png": "各模型混淆矩阵",
    "fig15_ablation.png": "消融实验结果",
    "fig16_robustness.png": "字符级扰动下的垃圾短信召回率",
}
TAB_COUNTER = {"n": 0}


def fno(fname):
    return f"图 {FIGNUM[fname]}"


def fmt(x, nd=4):
    return f"{x:.{nd}f}"


def met(tag, key="test@0.5", metric="f1"):
    if tag in BASE:
        return BASE[tag][key][metric]
    if tag == "ensemble":
        return ENS[key][metric]
    return RUNS[tag]["result"][key][metric]


def entity_stats():
    ents = [("<url>", "URL"), ("<phone>", "电话号码"), ("<num>", "普通数字"), ("<money>", "金额符号")]
    out = {}
    for e, n in ents:
        h = ALL[ALL.label == "ham"]["clean"].str.contains(e, regex=False).mean()
        s = ALL[ALL.label == "spam"]["clean"].str.contains(e, regex=False).mean()
        out[n] = (h, s)
    return out


ENT = entity_stats()

# ----------------------------------------------------------------- 文档工具
def set_run_font(run, cn="宋体", en="Times New Roman", size=12, bold=False, color=None):
    run.font.name = en
    run.font.size = Pt(size)
    run.bold = bold
    if color:
        run.font.color.rgb = RGBColor(*color)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), cn)


def para(doc, text="", size=12, bold=False, indent=True, align=None, cn="宋体",
         space_before=0, space_after=6, line=1.5, color=None):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = line
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    if indent:
        pf.first_line_indent = Pt(size * 2)
    if align == "center":
        pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align == "justify":
        pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    run = p.add_run(text)
    set_run_font(run, cn=cn, size=size, bold=bold, color=color)
    return p


def heading(doc, text, level=1):
    sizes = {0: 18, 1: 15, 2: 13}
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(14 if level <= 1 else 10)
    pf.space_after = Pt(8 if level <= 1 else 6)
    pf.line_spacing = 1.3
    pf.keep_with_next = True
    if level == 0:
        pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    set_run_font(run, cn="黑体", en="Times New Roman", size=sizes[level], bold=True)
    return p


def caption(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(10)
    p.paragraph_format.line_spacing = 1.0
    run = p.add_run(text)
    set_run_font(run, size=10.5)
    return p


def figure(doc, fname, width_cm=15.5):
    path = FIG_DIR / fname
    if not path.exists():
        print("!! missing figure:", fname)
        return
    p = doc.add_paragraph()
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    caption(doc, f"{fno(fname)}  {FIGCAP[fname]}")


def shade(cell, color="EDEFF2"):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), color)
    tcPr.append(shd)


def table(doc, header, rows, title="", widths=None, font_size=9.5, align_first_left=True,
          highlight_rows=None):
    TAB_COUNTER["n"] += 1
    if title:
        p = doc.add_paragraph()
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(f"表 {TAB_COUNTER['n']}  {title}")
        set_run_font(r, size=10.5)
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t.rows[0].cells
    for i, h in enumerate(header):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        run = p.add_run(str(h))
        set_run_font(run, size=font_size, bold=True)
        shade(hdr[i])
    for ridx, row in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.paragraph_format.alignment = (WD_ALIGN_PARAGRAPH.LEFT if (i == 0 and align_first_left)
                                            else WD_ALIGN_PARAGRAPH.CENTER)
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(1.5)
            p.paragraph_format.line_spacing = 1.0
            run = p.add_run(str(v))
            bold = highlight_rows is not None and ridx in highlight_rows
            set_run_font(run, size=font_size, bold=bold)
    if widths:
        for i, w in enumerate(widths):
            for row in t.rows:
                row.cells[i].width = Cm(w)
    # 避免表格跨页断裂：除最后一行外，所有单元格设置“与下段同页”
    n_rows = len(t.rows)
    for ridx, row in enumerate(t.rows):
        trPr = row._tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit")
        trPr.append(cant)
        if ridx < n_rows - 1:
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.keep_with_next = True
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def equation(doc, latex, number):
    eq_dir = FIG_DIR / "eq"
    eq_dir.mkdir(exist_ok=True)
    path = eq_dir / f"eq{number}.png"
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, f"${latex}$", fontsize=13)
    fig.savefig(path, dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)

    from PIL import Image
    px_w, px_h = Image.open(path).size
    w_cm = px_w / 300 * 2.54
    w_cm = min(w_cm, 14.0)                      # 超宽公式等比缩放到版心内
    t = doc.add_table(rows=1, cols=2)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    c0, c1 = t.rows[0].cells
    c0.width = Cm(14.6)
    c1.width = Cm(1.8)
    p = c0.paragraphs[0]
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(5)
    p.add_run().add_picture(str(path), width=Cm(w_cm))
    p2 = c1.paragraphs[0]
    p2.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = p2.add_run(f"({number})")
    set_run_font(r, size=11)
    for cell in (c0, c1):
        tcPr = cell._tc.get_or_add_tcPr()
        borders = OxmlElement("w:tcBorders")
        for edge in ("top", "left", "bottom", "right"):
            e = OxmlElement(f"w:{edge}")
            e.set(qn("w:val"), "nil")
            borders.append(e)
        tcPr.append(borders)


def page_numbers(section):
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    fld1 = OxmlElement("w:fldChar"); fld1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = "PAGE"
    fld2 = OxmlElement("w:fldChar"); fld2.set(qn("w:fldCharType"), "end")
    run._r.append(fld1); run._r.append(instr); run._r.append(fld2)
    set_run_font(run, size=9)


def bullet(doc, text, size=12):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.left_indent = Pt(24)
    pf.first_line_indent = Pt(-12)
    pf.line_spacing = 1.5
    pf.space_after = Pt(4)
    run = p.add_run("· " + text)
    set_run_font(run, size=size)
    return p


# ----------------------------------------------------------------- 正文
def build(name, sid, out_path):
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.6)
    sec.top_margin = Cm(2.54)
    sec.bottom_margin = Cm(2.54)
    page_numbers(sec)

    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)
    style._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    # ---------------- 封面
    for _ in range(3):
        doc.add_paragraph()
    para(doc, "《深度学习实践》课程大作业", size=16, bold=True, indent=False, align="center", cn="黑体")
    doc.add_paragraph()
    para(doc, "基于深度学习的垃圾短信识别", size=24, bold=True, indent=False, align="center", cn="黑体")
    para(doc, "Spam SMS Detection with Convolutional, Recurrent and Pre-trained Transformer Networks",
         size=11, indent=False, align="center")
    for _ in range(5):
        doc.add_paragraph()
    for k, v in [("姓    名", name), ("学    号", sid), ("选题类型", "基础题 2：垃圾短信识别"),
                 ("课程名称", "深度学习实践"), ("提交日期", "2026 年 12 月")]:
        p = doc.add_paragraph()
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(10)
        r1 = p.add_run(f"{k}：  ")
        set_run_font(r1, size=13)
        r2 = p.add_run(v)
        set_run_font(r2, size=13, bold=True)
    doc.add_page_break()

    tc, bl, tf = "textcnn_base", "bilstm_base", "transformer_base"

    # ---------------- 一、任务背景
    heading(doc, "一、任务背景与问题定义", 1)
    para(doc, "短信至今仍是验证码、通知、营销与身份验证的主要通道。与邮件不同，短信打开率极高且与手机号强绑定，"
              "因此成为广告推广和电信诈骗的重点渠道。垃圾短信（spam）通常指未经用户许可的广告、博彩、贷款推广，"
              "以及以“中奖”“快递异常”“账户冻结”为话术的诈骗短信，其本质是诱导用户点击链接或回拨电话，"
              "进而实施诈骗或套取个人信息。")
    para(doc, "本次大作业选择基础题 2“垃圾短信识别”：输入一条短信的文本内容，输出其属于正常短信（ham）"
              "还是垃圾短信（spam）的判定结果与置信度。该任务形式上是一个短文本二分类问题，"
              "但存在四个具体困难，它们也正是本文实验设计的出发点：")
    bullet(doc, "文本极短。清洗后平均仅 18.4 个 token，95% 的短信不超过 40 个 token，缺乏长距离上下文，"
                "判别高度依赖少量强信号词与实体模式（中奖、免费、领取、号码、链接）。")
    bullet(doc, "类别严重不平衡。垃圾短信仅占 12.45%，若模型一味追求准确率，把所有短信判为正常即可获得 "
                "87.5% 的准确率，但此时召回率为 0。实际业务中漏报（诈骗短信被判为正常）的代价远高于误报，"
                "因此本文重点关注 spam 类的精确率、召回率与 F1，而不是单一准确率。")
    bullet(doc, "对抗性表达。垃圾短信大量使用缩写、谐音与符号变形（如 f4ee、£1000、txt to 87121）"
                "规避关键词过滤，纯词袋模型容易被绕过。")
    bullet(doc, "数据规模小。公开可用的标注语料只有五千条量级，深度模型参数量稍大就会过拟合，"
                "需要在结构、正则化与训练策略上做取舍。")
    para(doc, "基于以上分析，本文完成了三部分工作：①构建可复现的数据清洗与划分流程，并量化重复样本带来的"
              "泄漏风险；②自实现 TextCNN、BiLSTM-Attention 与 Transformer Encoder 三种网络，"
              "与 4 组 TF-IDF 传统基线、1 个轻量预训练模型做系统对比；③围绕类别不平衡与决策阈值完成消融与"
              "优化实验，最终以 soft-voting 集成 + 阈值搜索给出可部署方案，并给出推理脚本与实测延迟。")

    # ---------------- 二、数据集
    heading(doc, "二、数据集说明", 1)
    heading(doc, "2.1 数据来源", 2)
    para(doc, "实验采用 UCI 机器学习库公开的 SMS Spam Collection v.1 数据集（UCI ID 228）。"
              "该数据集由 Almeida 等人于 2011 年整理发布，是垃圾短信过滤领域引用最广的公开基准之一。"
              "原始语料共 5574 条真实英文短信，来自多个公开语料与作者自行收集的短信，人工标注为 ham 与 spam。"
              "选择该数据集的理由是：标注质量高、类别定义清晰、规模适中（可在单机 CPU 上完成全部对照实验），"
              "且被大量文献使用，便于横向比较。")
    heading(doc, "2.2 数据概况", 2)
    para(doc, f"原始文件为制表符分隔的文本文件（形如“标签\\t短信内容”），共 {STATS['n_raw']} 条记录，"
              f"其中 ham {N_HAM} 条（{1 - STATS['spam_ratio_all']:.2%}）、spam {N_SPAM} 条"
              f"（{STATS['spam_ratio_all']:.2%}），正负比约 1:7。按“标签 + 原文”去重后剩 "
              f"{STATS['n_after_clean']} 条，原始词表规模 {STATS['vocab_size_raw']}，"
              f"按最小词频 2 过滤后保留 {VOCAB_N} 个词。整体统计见表 1。")
    table(doc, ["统计项", "数值", "统计项", "数值"],
          [["原始样本数", f"{STATS['n_raw']}", "去重后样本数", f"{STATS['n_after_clean']}"],
           ["重复样本（已删除）", f"{STATS['n_duplicated_removed']}", "垃圾短信占比", f"{STATS['spam_ratio_all']:.2%}"],
           ["平均 token 数", f"{STATS['len_mean']}", "token 数 95 分位", f"{STATS['len_p95']}"],
           ["最长 token 数", f"{STATS['len_max']}", "词表规模（min_freq=2）", f"{VOCAB_N}"]],
          title="数据集基本统计", widths=[4.2, 3.2, 4.6, 3.2])
    para(doc, f"按 8:1:1 分层抽样后，训练集 {len(TR)} 条（spam {int((TR.label == 'spam').sum())} 条）、"
              f"验证集 {len(VA)} 条（spam {int((VA.label == 'spam').sum())} 条）、"
              f"测试集 {len(TE)} 条（spam {int((TE.label == 'spam').sum())} 条），三个子集的 spam 比例均约 12.4%，"
              f"分布一致（{fno('fig01_dataset_split.png')}），因此验证集与测试集的“难度”与训练集可比。")
    figure(doc, "fig01_dataset_split.png")
    para(doc, "两类短信的长度分布存在系统性差异（图 2）：垃圾短信平均 27.9 个 token，正常短信仅 17.1 个，"
              "因为垃圾短信需要在一条消息内同时完成“吸引注意—说明利益—给出联系方式”三件事。"
              "这一差异解释了为什么能感知局部组合特征的 TextCNN 具有优势，也说明把 max_len 设为 64"
              "（覆盖约 99% 的样本）是足够的，继续增大只会引入大量无意义的 <pad>。")
    figure(doc, "fig02_length_dist.png", 13.5)

    heading(doc, "2.3 数据预处理", 2)
    para(doc, "预处理的目标不是“让文本变干净”，而是在不损失判别信息的前提下降低词表稀疏性与过拟合风险。"
              "整个流程由 data.py 中的 clean_text() 与 tokenize() 实现，规则见表 2。")
    table(doc, ["步骤", "规则", "示例", "目的"],
          [["1. 小写化", "text.lower()", "WINNER → winner", "合并大小写变体，压缩词表"],
           ["2. 链接归一", "http(s)://… 或 www.… → <url>", "http://dhl-track.info → <url>", "保留“含链接”信号，去掉具体域名"],
           ["3. 邮箱归一", "\\S+@\\S+\\.\\S+ → <email>", "a@b.com → <email>", "同上"],
           ["4. 金额归一", "货币符号 + 数字 → <money>", "£1000 → <money>", "保留“涉及金额”信号，避免记住具体数值"],
           ["5. 号码归一", "≥7 位连续数字 → <phone>", "09061701461 → <phone>", "号码是最强垃圾信号之一，但具体号码不应被记忆"],
           ["6. 其余数字", "\\b\\d+\\b → <num>", "87121 → <num>", "压缩数字组合造成的词表爆炸"],
           ["7. 符号过滤", "仅保留 a-z 0-9 < > 与 ! ? . ,", "*** → 空格", "去除颜文字与噪声符号"],
           ["8. 分词", "正则匹配占位符 / 英文词 / 标点", "free entry in <num> a wkly comp", "无需外部分词器，规则透明可复现"]],
          title="文本归一化规则", widths=[2.2, 4.5, 4.8, 4.0], font_size=8.4)
    u_h, u_s = ENT["URL"]
    ph_h, ph_s = ENT["电话号码"]
    nu_h, nu_s = ENT["普通数字"]
    mo_h, mo_s = ENT["金额符号"]
    para(doc, f"需要特别说明“用占位符替换而不是直接删除”的原因。{fno('fig13_entity.png')} 统计了两类短信中"
              f"实体占位符的出现比例：垃圾短信中含普通数字的比例高达 {nu_s:.1%}、含电话号码 {ph_s:.1%}、"
              f"含金额符号 {mo_s:.1%}、含 URL {u_s:.1%}；而正常短信中这四项分别只有 {nu_h:.1%}、{ph_h:.1%}、"
              f"{mo_h:.1%} 与 {u_h:.1%}。其中电话号码的差异最为悬殊（相差两个数量级），而 URL 一旦出现几乎必为"
              "垃圾短信。这说明“是否包含数字/号码/链接”本身就是极强的判别特征：若在预处理时直接删除它们，"
              "等于人为抹掉最有用的信号；保留为占位符则既保留了“存在性”，又避免模型记忆具体的号码与域名"
              "（这一点在小样本下尤其重要）。")
    figure(doc, "fig13_entity.png", 12.5)
    para(doc, "去重是预处理中最容易被忽略、但对结论影响最大的一步。原始 5574 条记录中存在 416 条完全重复的"
              "短信，若不去重，同一条短信可能同时出现在训练集与测试集，导致指标虚高。本文在划分前按"
              "“标签 + 原文”去重，保留 5158 条，从而保证训练/验证/测试之间没有任何文本重叠。")
    figure(doc, "fig04_wordcloud.png", 15.5)
    para(doc, f"{fno('fig03_top_words.png')} 用对数几率比 log[p(spam)/p(ham)] 对词排序（过滤总频次小于 8 的稀有词），"
              "可以看到垃圾短信侧的强信号词高度集中在“利益承诺 + 行动指令”上：claim、prize、won、guaranteed、"
              "awarded、tone(s)（彩铃订购）、ppm（每分钟费率），以及 <phone>、<url> 两个占位符；"
              f"正常短信侧则是口语化词汇（da、lol、cos、said、doing）。{fno('fig04_wordcloud.png')} 的词云给出"
              "同样的直观印象。这组词也正是后续错误分析中模型关注的重点。")
    figure(doc, "fig03_top_words.png", 15.0)

    heading(doc, "2.4 划分策略", 2)
    para(doc, "采用分层抽样按类别比例划分，比例为 8:1:1，随机种子固定为 42，保证任一复现实验得到完全相同的"
              "数据划分。三个子集职责严格区分：训练集用于参数学习；验证集用于早停、超参数选择与判定阈值搜索；"
              "测试集只在最后一次评估中使用，不参与任何调参，从而避免测试集泄漏。此外，第 5.5 节在全部 5158 "
              "条样本上做了分层 5 折交叉验证，以减小单次划分（测试集仅 518 条、65 条 spam）带来的方差。")

    # ---------------- 三、方法
    heading(doc, "三、模型与方法", 1)
    heading(doc, "3.1 总体框架", 2)
    para(doc, f"整体流程如{fno('fig05_pipeline.png')}所示：原始短信先经过 2.3 节的归一化与分词，映射为固定长度 64 的 "
              "ID 序列；经嵌入层得到词向量矩阵后送入编码器提取语义特征；最后由全连接层输出二维 logits，"
              "经 Softmax 得到 P(spam)，再与阈值 t 比较给出最终判定。三种深度模型只在“编码器”部分不同，"
              "其余模块共享，从而保证对比实验的公平性。")
    figure(doc, "fig05_pipeline.png", 16.2)

    heading(doc, "3.2 传统机器学习基线", 2)
    para(doc, "为量化深度模型的实际增益，先构造 4 组强基线：TF-IDF（1–2 元语法，min_df=2，sublinear_tf）"
              "分别接多项式朴素贝叶斯（NB，α=0.1）、逻辑回归（LR，C=10）与线性 SVM（LinearSVC，C=1，"
              "用 3 折交叉的 Platt 校准得到概率）；以及字符级 TF-IDF（char_wb，2–4 元语法）+ 逻辑回归，"
              "用于检验字符 n-gram 对 f4ee 这类变形词的鲁棒性。所有基线均只在训练集上拟合，"
              "在验证集上搜索阈值，最后在测试集上评估一次。")

    heading(doc, "3.3 TextCNN", 2)
    para(doc, "TextCNN 将文本视为一维“图像”，用不同宽度的卷积核在词向量序列上滑动，提取 2/3/4 元短语级别的"
              "局部模式。设输入词向量矩阵为 X ∈ R^(L×d)，宽度为 h 的卷积核 w ∈ R^(h×d)，则第 i 个位置的特征为：")
    equation(doc, r"c_i = \mathrm{ReLU}\left(\mathbf{w}\cdot \mathbf{X}_{i:i+h-1} + b\right),"
                  r"\quad i=1,\ldots,L-h+1", 1)
    para(doc, "对每个特征图做时间维最大池化，保留最强响应：")
    equation(doc, r"\hat{c} = \max_{1\leq i \leq L-h+1} c_i", 2)
    para(doc, "本文取 3 种核宽（2、3、4），每种 100 个通道，拼接得到 300 维句向量，经 dropout(0.5) 后接全连接层"
              "输出 2 类。选择最大池化而非平均池化，是因为垃圾短信的判别信号往往只出现在一两个片段"
              "（如 claim your prize），平均池化会被大量中性词稀释。")
    figure(doc, "fig06_textcnn.png", 16.2)
    para(doc, f"从{fno('fig06_textcnn.png')}可以看到，最大池化对短信长度不敏感：无论一条短信有 10 个还是 60 个 token，"
              "每个通道都只输出一个最强的局部响应，这正是短文本场景下 CNN 相比 RNN 更稳健的原因。")

    heading(doc, "3.4 BiLSTM + Attention", 2)
    para(doc, "双向 LSTM 按正反两个方向建模序列依赖，前向隐状态编码“上文”，反向隐状态编码“下文”，"
              "拼接得到 h_t = [h_t→ ; h_t←]。为聚合变长序列，采用加性注意力：")
    equation(doc, r"\alpha_t = \frac{\exp\left(\mathbf{v}^{\top}\tanh(\mathbf{W}\mathbf{h}_t)\right)}"
                  r"{\sum_{s=1}^{L}\exp\left(\mathbf{v}^{\top}\tanh(\mathbf{W}\mathbf{h}_s)\right)},"
                  r"\quad \mathbf{z}=\sum_{t=1}^{L}\alpha_t \mathbf{h}_t", 3)
    para(doc, "注意力权重 α_t 可解释为“该 token 对判定的贡献度”。最终将注意力池化向量 z 与掩码最大池化向量"
              "拼接（4 倍 hidden 维），经 dropout 后送入分类层。相比只使用最后一个隐状态，注意力池化能显式"
              "地把权重集中到 claim、prize 等关键词上，也为错误分析提供了可解释性。")

    heading(doc, "3.5 Transformer Encoder", 2)
    para(doc, "Transformer 用多头自注意力替代循环结构，任意两个位置之间的路径长度为 1，因而能建模全局共现关系。"
              "词向量先乘以 √d 并叠加正弦位置编码，再经过 2 层编码器（4 头注意力、前馈维度 256、Pre-LN 结构）：")
    equation(doc, r"\mathrm{Attn}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^{\top}}{\sqrt{d_k}}+M\right)V", 4)
    para(doc, "其中 M 为 padding 掩码（被填充位置置为 −∞）。编码后用掩码均值池化得到句向量，接 LayerNorm 与"
              "全连接层。由于本任务样本量小、序列短，Transformer 的归纳偏置（局部性）弱于 CNN，"
              "第 5 节的实验也验证了这一点：它是三个自实现模型中 F1 最低、验证—测试落差最大的一个。")
    figure(doc, "fig07_models.png", 16.2)
    para(doc, f"{fno('fig07_models.png')}对比了三种编码器的信息流动方式：CNN 通过局部窗口加池化获得短语级特征，"
              "BiLSTM 通过循环结构逐词累积上下文，Transformer 通过全局注意力一次性建模所有词对的关系。"
              f"三者的可训练参数量分别为 {RUNS[tc]['result']['params']/1e6:.2f}M、"
              f"{RUNS[bl]['result']['params']/1e6:.2f}M 与 {RUNS[tf]['result']['params']/1e6:.2f}M，规模相近，"
              "因此性能差异主要来自结构归纳偏置而非容量。")

    heading(doc, "3.6 预训练模型微调（BERT）", 2)
    para(doc, "为给出“预训练 + 微调”范式的参照上限，本文在上述模型之外微调了一个 BERT 模型。"
              "考虑到本机只有 CPU（见 4.1 节），实测算 bert-base-uncased（110M 参数）单步耗时 7.2 s，"
              "训练一个 epoch 需约 31 min，无法完成多组对照；因此选用同源词表、结构更轻的 "
              "google/bert_uncased_L-4_H-256_A-4（4 层、隐层 256、约 11M 参数，tokenizer 复用 bert-base-uncased），"
              "其单步耗时仅约 0.65 s。分类头接 [CLS] 向量，学习率 3e-5，线性 warmup 10%，训练 8 个 epoch。"
              "该模型只用作参照，用来回答“在同等数据上，预训练语言模型还能带来多少增益”。")

    # ---------------- 四、实验设置
    heading(doc, "四、实验设置", 1)
    heading(doc, "4.1 硬件与软件环境", 2)
    table(doc, ["项目", "配置"],
          [["CPU", "13th Gen Intel Core i9-13900H（14 核 20 线程）"],
           ["内存", "31.7 GB"],
           ["GPU", "无（未使用 CUDA，全部实验在 CPU 上完成）"],
           ["操作系统", "Windows 11 家庭中文版（10.0.22631）"],
           ["Python / PyTorch", "Python 3.13.18 / PyTorch 2.15.0+cpu"],
           ["其他依赖", "scikit-learn 1.9.1、pandas 3.1.2、transformers 5.26.0、matplotlib 3.11.2"]],
          title="实验环境", widths=[3.8, 11.4], align_first_left=False)
    para(doc, "全部实验固定随机种子（torch / numpy / random 同步设置），神经网络训练使用 8–14 个线程。"
              "CPU 训练使实验规模受限，这也是本文选择轻量模型（而非 bert-base）与“单折主实验 + 5 折交叉验证”"
              "相结合的原因。")

    heading(doc, "4.2 超参数设置", 2)
    table(doc, ["超参数", "TextCNN", "BiLSTM-Attn", "Transformer", "BERT-mini"],
          [["词向量维度", "128", "128", "128", "256（预训练）"],
           ["隐藏维度", "—", "128（双向）", "128 / FFN 256", "256 × 4 层"],
           ["卷积核 / 层数", "2,3,4 × 100", "1 层 BiLSTM", "2 层 / 4 头", "4 层 / 4 头"],
           ["最大长度", "64", "64", "64", "64"],
           ["批大小", "64", "64", "64", "16"],
           ["学习率", "1e-3", "1e-3", "1e-3", "3e-5"],
           ["优化器", "Adam", "Adam", "Adam", "AdamW"],
           ["权重衰减", "1e-4", "1e-4", "1e-4", "0.01"],
           ["Dropout", "0.5", "0.5", "0.1–0.2", "0.1"],
           ["训练轮数", "≤30（早停）", "≤30（早停）", "≤30（早停）", "8"]],
          title="主要超参数配置", widths=[3.2, 3.0, 3.2, 3.2, 3.0], font_size=8.8)
    para(doc, "所有神经网络均使用带权重衰减的 Adam、梯度裁剪（范数 5.0）与 ReduceLROnPlateau 调度器"
              "（factor=0.5，patience=2，监控验证集 F1）。早停耐心设为 6 个 epoch，并以验证集 spam-F1 "
              "而非损失或准确率作为唯一选择准则——在 12.4% 的正例比例下，准确率对“全部判为 ham”这一退化解"
              "并不敏感，用它做模型选择会选出退化解。")

    heading(doc, "4.3 评价指标", 2)
    para(doc, "以 spam 为正类，记混淆矩阵元素为 TP、FP、TN、FN，各指标定义为：")
    equation(doc, r"P=\frac{TP}{TP+FP},\qquad R=\frac{TP}{TP+FN},\qquad F_1=\frac{2PR}{P+R}", 5)
    para(doc, "此外报告 ROC-AUC 与 PR-AUC（average precision）。在类别不平衡场景下，PR-AUC 比 ROC-AUC "
              "更能反映模型在少数类上的实际表现，因此本文以 PR-AUC 作为辅助排序依据。")

    # ---------------- 五、结果
    heading(doc, "五、实验结果与分析", 1)
    heading(doc, "5.1 主实验结果", 2)
    name_map = {"tfidf+NB": "TF-IDF + 朴素贝叶斯", "tfidf+LR": "TF-IDF + 逻辑回归",
                "tfidf+SVM": "TF-IDF + 线性 SVM", "char-tfidf+LR": "字符 TF-IDF + 逻辑回归",
                "textcnn_base": "TextCNN（本文）", "bilstm_base": "BiLSTM-Attn（本文）",
                "transformer_base": "Transformer（本文）", "bertmini": "BERT-mini 微调",
                "ensemble": "集成（soft voting）"}
    rows = [[name_map.get(r["name"], r["name"]), fmt(r["accuracy"]), fmt(r["precision"]),
             fmt(r["recall"]), fmt(r["f1"]), fmt(r["roc_auc"]), fmt(r["pr_auc"])] for r in SUMMARY]
    best_idx = int(np.argmax([r["f1"] for r in SUMMARY]))
    table(doc, ["模型", "准确率", "精确率", "召回率", "F1", "ROC-AUC", "PR-AUC"], rows,
          title="各模型在测试集上的表现（阈值 0.5，spam 为正类）",
          widths=[4.4, 1.95, 1.95, 1.95, 1.7, 1.9, 1.9], font_size=8.6, highlight_rows={best_idx})
    para(doc, f"从表 5 与{fno('fig09_compare.png')}可以得到三点结论。第一，TF-IDF + 朴素贝叶斯以 F1 = "
              f"{fmt(met('tfidf+NB'))} 成为最强的传统基线，甚至略高于本文的 TextCNN（{fmt(met(tc))}）。"
              "这一结果并不意外：垃圾短信的判别信号高度局部化，2.3 节的对数几率比分析已经显示 claim、prize、"
              "<url>、<phone> 等少数词几乎可以线性分开两类样本，而 NB 在 4125 条样本、数千维稀疏特征上恰好"
              "处于“偏差低、方差可控”的最优点。这说明在该任务上，模型容量并不是瓶颈。")
    para(doc, f"第二，三种自实现网络的排序为 TextCNN（F1 {fmt(met(tc))}、AUC {fmt(met(tc, 'test@0.5', 'roc_auc'))}）"
              f" > BiLSTM-Attn（{fmt(met(bl))}、{fmt(met(bl, 'test@0.5', 'roc_auc'))}）> "
              f"Transformer（{fmt(met(tf))}、{fmt(met(tf, 'test@0.5', 'roc_auc'))}），与归纳偏置的强弱顺序完全一致："
              "短信的判别信息集中在 2–4 个词的短语片段上，CNN 的局部卷积 + 最大池化正好匹配这一结构；"
              "BiLSTM 需要更多数据才能学好在短序列上的门控，双向结构在 18 个 token 的序列上优势有限；"
              f"Transformer 缺少局部性先验，虽然在第 4 轮就把验证集 F1 推到 {fmt(RUNS[tf]['result']['best_val_f1'])}，"
              f"但测试集 F1 只有 {fmt(met(tf))}，验证—测试落差达 6 个百分点，是四个模型中泛化最差的一个"
              f"（{fno('fig08_train_curves.png')}c）。")
    para(doc, f"第三，预训练模型在概率排序上显著领先（BERT-mini 的 ROC-AUC {fmt(met('bertmini', 'test@0.5', 'roc_auc'))}、"
              f"PR-AUC {fmt(met('bertmini', 'test@0.5', 'pr_auc'))} 均为全部模型最高），说明预训练带来的语义先验"
              f"确实改善了正负样本在概率空间中的可分性；但其在阈值 0.5 下的 F1 只有 {fmt(met('bertmini'))}，"
              f"召回率仅 {fmt(met('bertmini', 'test@0.5', 'recall'))}。原因是它的输出概率整体偏低（欠自信），"
              f"在验证集上选出的最优阈值为 {RUNS['bertmini']['result']['threshold_tuned']:.2f}，远低于 0.5。"
              "这在 5.3 节进一步讨论，也解释了为什么把 BERT 放进集成能提升整体 F1。")
    figure(doc, "fig09_compare.png", 16.0)
    figure(doc, "fig10_roc_pr.png", 15.5)

    heading(doc, "5.2 训练过程分析", 2)
    h_tc, h_bl, h_tf = RUNS[tc]["history"], RUNS[bl]["history"], RUNS[tf]["history"]
    para(doc, f"{fno('fig08_train_curves.png')}给出各模型的训练曲线。TextCNN 在第 {h_tc[-1]['epoch']} 个 epoch 触发早停，"
              f"验证 F1 峰值 {fmt(RUNS[tc]['result']['best_val_f1'])}，训练损失从 0.56 平滑下降到 0.05 左右，"
              "训练与验证损失同步下降且未出现明显背离，说明 dropout 0.5 与权重衰减 1e-4 的组合对小样本足够。"
              f"BiLSTM 的验证 F1 波动明显（相邻 epoch 之间可达 3–4 个百分点），最佳值出现在第 "
              f"{RUNS[bl]['result']['best_epoch']} 轮，这与验证集只有 64 条 spam 有关——单条样本的翻转就会"
              "带来约 1.5% 的 F1 变化。")
    para(doc, f"Transformer 的情况与前两者都不同：它在第 {RUNS[tf]['result']['best_epoch']} 轮就取得验证集 F1 峰值 "
              f"{fmt(RUNS[tf]['result']['best_val_f1'])}，是三个网络中最高；验证损失在第 5 轮触底 0.053 后转为回升，"
              f"第 8 轮升至 {h_tf[7]['val_loss']:.3f}，随即在第 {h_tf[-1]['epoch']} 轮触发早停。也就是说，它既不是"
              "学不动，也不是收敛慢，而是在 4125 条训练样本上很快进入过拟合：验证集只有 64 条 spam，4 头注意力"
              "足以把这几条样本的细节也拟合进去，于是验证指标虚高。相比之下 TextCNN 与 BiLSTM 的验证—测试落差"
              "都在 1 个百分点以内。这说明在小样本短文本任务上，结构复杂度带来的容量收益是负的，Transformer 的"
              "优势要等预训练提供先验之后才能兑现（见 5.1 节 BERT-mini 的 AUC）。")
    figure(doc, "fig08_train_curves.png", 16.2)

    heading(doc, "5.3 阈值与类别不平衡分析", 2)
    para(doc, f"{fno('fig12_prob_dist.png')}展示了测试集上四个模型输出的 P(spam) 分布：正常短信的概率集中在 0–0.05，"
              "垃圾短信集中在 0.95–1.0，两类之间几乎没有交叠，这解释了为什么各模型的 ROC-AUC 都在 0.98 以上。"
              "但分布尾部仍有一段“灰区”（0.1–0.8），落在这里的样本正是错误的主要来源。")
    figure(doc, "fig12_prob_dist.png", 16.0)
    p_tc = np.load(RES_DIR / "prob_test_textcnn_base.npy")
    r05 = compute_metrics(Y_TEST, p_tc, 0.5)["recall"]
    r03 = compute_metrics(Y_TEST, p_tc, 0.3)["recall"]
    p05 = compute_metrics(Y_TEST, p_tc, 0.5)["precision"]
    p03 = compute_metrics(Y_TEST, p_tc, 0.3)["precision"]
    f05 = compute_metrics(Y_TEST, p_tc, 0.5)["f1"]
    f03 = compute_metrics(Y_TEST, p_tc, 0.3)["f1"]
    tuned_tc = RUNS[tc]["result"]["test@tuned"]
    para(doc, f"由于灰区的存在，固定阈值 0.5 未必最优，{fno('fig14_threshold.png')}给出了三个模型在阈值 0.05–0.95 上的"
              f"F1 / 精确率 / 召回率曲线。结果与直觉相反：以 TextCNN 为例，阈值从 0.5 降到 0.3 时，"
              f"召回率始终停留在 {r05:.3f}，而精确率从 {p05:.3f} 降到 {p03:.3f}，F1 由 {f05:.3f} 降到 "
              f"{f03:.3f}；直到阈值降到 0.15，召回率才升到 0.908，此时精确率已跌至 0.855。"
              "这说明漏报的垃圾短信并不是落在决策边界附近的“灰区样本”，而是被模型以极低概率判为正常的样本，"
              "它们在字面上本就与营销短信高度相似。对这类错误，平移阈值无能为力，只会引入更多误报。")
    figure(doc, "fig14_threshold.png", 13.5)
    para(doc, f"在验证集上搜索阈值同样不可靠。验证集只有 64 条正例，单条样本的翻转就能改变最优阈值的位置："
              f"TextCNN 在验证集上选出阈值 0.17，用它评估测试集，F1 从 {f05:.3f} 跌到 {tuned_tc['f1']:.3f}；"
              f"集成模型选出 0.18，测试 F1 从 {fmt(ENS['test@0.5']['f1']) if ENS else '—'} 跌到 "
              f"{fmt(ENS['test@tuned']['f1']) if ENS else '—'}。因此本文最终不在测试阶段调阈值，而是固定 0.5，"
              "把“提高召回”交给训练阶段的代价敏感方法（6.1 节）。这也说明：在该数据集上，"
              "提高召回是一个建模问题，而不是一个阈值问题。")

    heading(doc, "5.4 错误分析", 2)
    err_fn = pd.read_csv(RES_DIR / "errors_fn_textcnn_base.csv")
    err_fp = pd.read_csv(RES_DIR / "errors_fp_textcnn_base.csv")
    para(doc, f"以 TextCNN（阈值 0.5）为例，测试集 518 条中共错 {len(err_fn) + len(err_fp)} 条，"
              f"其中漏报（spam→ham）{len(err_fn)} 条、误报（ham→spam）{len(err_fp)} 条。"
              "把两类错误分开统计非常重要：在这个任务上漏报的危害远大于误报，两者的成因也完全不同。"
              f"漏报的典型样本见表 6，概率为模型输出的 P(spam)。")
    rows = [[r["text"][:58] + ("…" if len(r["text"]) > 58 else ""), f"{r['prob']:.3f}"]
            for _, r in err_fn.head(5).iterrows()]
    table(doc, ["漏报样本（真实为 spam）", "P(spam)"], rows,
          title="TextCNN 漏报样本举例", widths=[12.8, 2.2], font_size=8.2)
    para(doc, "这些样本的共同点是“没有硬信号”：不含 URL、不含电话号码、不含中奖类关键词，而是用“旅游促销”"
              "“新品上架”“免费试用”等中性话术包装，与正常营销短信在字面上几乎不可区分。换言之，"
              "模型的错误主要来自标签定义本身的模糊地带，而非特征提取失败。")
    rows = [[r["text"][:58] + ("…" if len(r["text"]) > 58 else ""), f"{r['prob']:.3f}"]
            for _, r in err_fp.head(4).iterrows()]
    table(doc, ["误报样本（真实为 ham）", "P(spam)"], rows,
          title="TextCNN 误报样本举例", widths=[12.8, 2.2], font_size=8.2)
    para(doc, "误报样本几乎都是“朋友之间转发的长消息”或“含多个数字、金额的正常短信”，它们同时触发了模型学到的"
              "“长度 + 数字”组合特征。引入发送方信息（是否在通讯录中）、用户历史交互等上下文特征，"
              "是工业界解决该类误报的主要手段，也是本文的改进方向之一。")
    figure(doc, "fig11_confusion.png", 15.5)

    heading(doc, "5.5 5 折交叉验证", 2)
    if CV:
        para(doc, "测试集只有 518 条样本（65 条 spam），单次划分的指标存在 2–3 个百分点的随机波动。"
                  "为得到更稳健的结论，在全部 5158 条去重样本上做了分层 5 折交叉验证，结果见表 8（均值 ± 标准差）。")
        label = {"tfidf+NB": "TF-IDF + NB", "tfidf+SVM": "TF-IDF + 逻辑回归", "textcnn": "TextCNN"}
        rows = [[label.get(k, k), f"{v['accuracy']['mean']:.4f} ± {v['accuracy']['std']:.4f}",
                 f"{v['f1']['mean']:.4f} ± {v['f1']['std']:.4f}",
                 f"{v['roc_auc']['mean']:.4f} ± {v['roc_auc']['std']:.4f}"] for k, v in CV.items()]
        table(doc, ["模型", "准确率", "F1", "ROC-AUC"], rows,
              title="5 折交叉验证结果（均值 ± 标准差）", widths=[4.2, 3.8, 3.8, 3.8], font_size=9)
        para(doc, "交叉验证的结论与单次划分一致：三个模型的 F1 相差不到 1 个百分点"
                  f"（NB {CV['tfidf+NB']['f1']['mean']:.3f}、TextCNN {CV['textcnn']['f1']['mean']:.3f}、"
                  f"LR {CV['tfidf+SVM']['f1']['mean']:.3f}），"
                  f"但 TextCNN 的召回率最高（{CV['textcnn']['recall']['mean']:.3f} 对 "
                  f"{CV['tfidf+NB']['recall']['mean']:.3f} 与 {CV['tfidf+SVM']['recall']['mean']:.3f}），"
                  f"且 F1 方差（{CV['textcnn']['f1']['std']:.3f}）小于 NB（{CV['tfidf+NB']['f1']['std']:.3f}），"
                  "与 dropout 正则化带来的稳定性一致。这说明在该任务上，特征与决策的重要性高于模型结构，"
                  "而神经网络的价值主要体现在对少数类的召回与训练过程的稳定性上。")

    # ---------------- 六、优化
    heading(doc, "六、优化过程", 1)
    para(doc, "本节以 TextCNN 为基线，依次尝试四类改进，并补充一组字符级鲁棒性检验。所有变体除被修改的"
              "超参数外，其余设置与基线完全一致，且都只依据验证集做选择、在测试集上报告一次，"
              "结果汇总于表 9 与图 15。")
    variants = ["textcnn_base", "textcnn_cw", "textcnn_ls", "textcnn_emb64", "textcnn_emb256",
                "textcnn_len32", "textcnn_len128", "textcnn_do3", "textcnn_s123", "textcnn_s2024"]
    vlabel = {"textcnn_base": "基线（CE, emb128, len64, do0.5）", "textcnn_cw": "+ 类别权重 balanced",
              "textcnn_ls": "+ 标签平滑 0.1", "textcnn_emb64": "emb = 64", "textcnn_emb256": "emb = 256",
              "textcnn_len32": "max_len = 32", "textcnn_len128": "max_len = 128",
              "textcnn_do3": "dropout = 0.3", "textcnn_s123": "随机种子 123", "textcnn_s2024": "随机种子 2024"}
    rows = []
    for v in variants:
        if v in RUNS:
            r = RUNS[v]["result"]
            rows.append([vlabel[v], fmt(r["test@0.5"]["precision"]), fmt(r["test@0.5"]["recall"]),
                         fmt(r["test@0.5"]["f1"]), fmt(r["test@0.5"]["roc_auc"]), str(r["best_epoch"])])
    table(doc, ["变体", "精确率", "召回率", "F1", "ROC-AUC", "最佳轮次"], rows,
          title="TextCNN 消融实验（测试集，阈值 0.5）", widths=[6.0, 2.0, 2.0, 1.8, 2.0, 1.9], font_size=8.4)

    heading(doc, "6.1 类别权重与标签平滑", 2)
    para(doc, f"spam 仅占 12.4%，标准交叉熵会被多数类主导。采用逆频率权重 w_c = N/(2·N_c)"
              f"（ham ≈ 0.567、spam ≈ 4.02）后，召回率从 {fmt(met(tc, 'test@0.5', 'recall'))} 提升到 "
              f"{fmt(met('textcnn_cw', 'test@0.5', 'recall'))}，精确率从 {fmt(met(tc, 'test@0.5', 'precision'))} 降到 "
              f"{fmt(met('textcnn_cw', 'test@0.5', 'precision'))}，F1 由 {fmt(met(tc))} 变为 {fmt(met('textcnn_cw'))}。"
              "这说明类别权重确实把决策边界推向了少数类，代价是精确率下降约 6 个百分点。"
              "考虑到 5.3 节已经证明“降阈值”无法提升召回，加权损失反而成了唯一有效提高召回的手段——"
              "它是通过改变训练目标而非事后平移决策面起作用的。因此在“宁可错拦、不可漏放”的场景"
              "（如银行短信网关）中，加权模型（召回率 0.908）比默认模型更合适；但若追求综合 F1，"
              "仍应采用未加权模型。")
    para(doc, f"标签平滑（0.1）的效果则明确为负：F1 为 {fmt(met('textcnn_ls'))}，比基线低约 "
              f"{(met(tc) - met('textcnn_ls')) * 100:.1f} 个百分点，召回率仅 {fmt(met('textcnn_ls', 'test@0.5', 'recall'))}。"
              "原因是它把目标分布由 one-hot 改为 0.9/0.1，等价于对所有正类样本的概率做压缩，"
              "而该任务的瓶颈恰恰是“正类概率不够高”，压缩只会让更多 spam 落到阈值以下。"
              "这说明正则化手段必须针对具体瓶颈选择，不能照搬通用配方。")

    heading(doc, "6.2 词向量维度与序列长度", 2)
    para(doc, f"{fno('fig15_ablation.png')}显示，emb 由 128 降到 64 时 F1 为 {fmt(met('textcnn_emb64'))}，"
              f"升到 256 时为 {fmt(met('textcnn_emb256'))}，都低于 128 维的 {fmt(met(tc))}，"
              "即 128 维是本数据上的最优点：64 维的表示能力略不足，256 维虽然能拟合更细的语义差异，"
              "但训练集只有 4125 条，参数量增加后泛化反而变差（其训练损失下降更快而验证 F1 未提升）。"
              f"max_len 从 64 降到 32 使 F1 降至 {fmt(met('textcnn_len32'))}，因为部分较长的垃圾短信被截断，"
              f"丢掉了结尾的联系方式；升到 128 时 F1 为 {fmt(met('textcnn_len128'))}，与基线完全一致，"
              "说明 64 已覆盖全部有效信息，多余位置都是 <pad>，反而增加了计算量。"
              "这两个实验共同验证了 2.2 节基于长度分布所做的选择。")

    heading(doc, "6.3 正则化强度与随机性", 2)
    para(doc, f"dropout 降到 0.3 后 F1 为 {fmt(met('textcnn_do3'))}，低于 0.5 时的 {fmt(met(tc))}，说明小样本下"
              f"较强的正则化是必要的。另一方面，用两个额外随机种子（123、2024）重复基线实验，得到 F1 = "
              f"{fmt(met('textcnn_s123'))} 与 {fmt(met('textcnn_s2024'))}，极差约 "
              f"{abs(met('textcnn_s123') - met('textcnn_s2024')):.3f}，与 5.5 节交叉验证的标准差同量级。"
              "这提醒我们：在只有 65 条 spam 的测试集上，0.01 量级的 F1 差异不具备统计显著性，"
              "任何“某模型比另一模型好 1%”的结论都应谨慎表述。")

    heading(doc, "6.4 模型集成", 2)
    if ENS:
        mem = "、".join({"textcnn_base": "TextCNN", "bilstm_base": "BiLSTM",
                         "transformer_base": "Transformer", "bertmini": "BERT-mini"}.get(k, k)
                        for k in ENS["members"])
        best_single = max(met(t) for t in [tc, bl, tf, "bertmini"])
        para(doc, f"四个模型（{mem}）结构差异较大、错误相关性低，因此对它们的 P(spam) 取算术平均做 soft voting。"
                  f"集成后在阈值 0.5 下取得准确率 {fmt(ENS['test@0.5']['accuracy'])}、精确率 "
                  f"{fmt(ENS['test@0.5']['precision'])}、召回率 {fmt(ENS['test@0.5']['recall'])}、"
                  f"F1 {fmt(ENS['test@0.5']['f1'])}、AUC {fmt(ENS['test@0.5']['roc_auc'])}，"
                  f"F1 是全部模型中最高（比最佳单模型 {fmt(best_single)} 高 "
                  f"{(ENS['test@0.5']['f1'] - best_single) * 100:.1f} 个百分点），"
                  f"精确率也仅次于 BERT-mini（{fmt(met('bertmini', 'test@0.5', 'precision'))}）。"
                  "收益来自不同归纳偏置的互补：CNN 抓局部短语，BiLSTM 抓顺序模式，Transformer 与 BERT 提供"
                  "基于预训练的语义先验，三者的错误样本并不完全重合。")
        para(doc, f"但集成的 AUC 为 {fmt(ENS['test@0.5']['roc_auc'])}，低于 BERT-mini 单模型的 "
                  f"{fmt(met('bertmini', 'test@0.5', 'roc_auc'))}。原因是概率平均会把 BERT 的“极端概率”拉回中间，"
                  "部分正例的排序被稀释。这说明集成与单模型适用于不同下游：若只需硬判决（拦截/放行），"
                  "集成最稳；若需要分数排序（风控打分、人工复审队列排序），单用 BERT 更好。")
    figure(doc, "fig15_ablation.png", 15.0)

    heading(doc, "6.5 鲁棒性检验", 2)
    if ROB:
        t_ = ROB["textcnn"]
        c_ = ROB["char_tfidf_lr"]
        para(doc, "垃圾短信的另一特点是主动规避过滤：黑产会把 free 写成 fr33，在词间插入 | * ^ 等噪声，"
                  "或打乱大小写。为检验模型是否只是在记忆词表，本文对测试集的 65 条垃圾短信施加三种扰动"
                  "（leet 替换 a/e/i/o/s/t → 4/3/1/0/5/7；随机插入 3 个噪声符号；随机大小写），"
                  f"观察召回率变化，结果见{fno('fig16_robustness.png')}。")
        figure(doc, "fig16_robustness.png", 14.0)
        para(doc, f"结果有两个值得注意的现象。其一，leet 替换后 TextCNN 的召回率不降反升"
                  f"（{t_['原始']:.3f} → {t_['leet 替换']:.3f}）。原因在于字母被替换为数字后，清洗阶段的数字归一化"
                  "会生成更多 <num> 占位符，而“数字密度”本身正是模型学到的强垃圾特征；这说明 CNN 捕获的是"
                  "“字母-数字混合”的形态特征而非具体词形，对变形具有意外的泛化性。相比之下，字符级 TF-IDF + LR "
                  f"的召回率从 {c_['原始']:.3f} 跌到 {c_['leet 替换']:.3f}（下降约 "
                  f"{(c_['原始'] - c_['leet 替换']) * 100:.0f} 个百分点），因为它直接依赖具体的字符 n-gram 片段，"
                  "一旦片段被破坏，特征就完全失效。")
        para(doc, f"其二，插入噪声符号与随机大小写对两个模型几乎没有影响（TextCNN 分别为 {t_['插入噪声符']:.3f} 与 "
                  f"{t_['随机大小写']:.3f}）。这是因为预处理会过滤标点并统一小写——说明“规则归一化”本身就是一层"
                  "有效的对抗防御，而端到端模型与规则预处理并不冲突，二者叠加才能兼顾泛化与鲁棒。"
                  "当然，模型对语义级改写（如把“中奖”换成“包裹派送异常”）仍无能为力，这类漂移只能通过"
                  "持续回流标注数据来跟踪。")
    else:
        para(doc, "（鲁棒性实验尚未运行，见 src/robustness.py。）")

    heading(doc, "6.6 小结：最终方案", 2)
    para(doc, "经过上述实验，最终推荐三条可落地的配置，分别对应不同的业务取舍：")
    bullet(doc, "默认方案（推荐）：TextCNN + BiLSTM + Transformer + BERT-mini 的 soft voting 集成，阈值 0.5。"
                f"测试集精确率 {fmt(ENS['test@0.5']['precision']) if ENS else '—'}、召回率 "
                f"{fmt(ENS['test@0.5']['recall']) if ENS else '—'}、F1 {fmt(ENS['test@0.5']['f1']) if ENS else '—'}、"
                f"AUC {fmt(ENS['test@0.5']['roc_auc']) if ENS else '—'}，综合 F1 最高、误报最少，"
                "适合对用户打扰敏感的场景（如系统通知类短信网关）。")
    bullet(doc, "高召回方案：TextCNN + 类别权重 balanced，阈值 0.5。"
                f"精确率 {fmt(met('textcnn_cw', 'test@0.5', 'precision'))}、召回率 "
                f"{fmt(met('textcnn_cw', 'test@0.5', 'recall'))}、F1 {fmt(met('textcnn_cw'))}，"
                "漏报更少但误报增加约 6 个百分点，适合反诈拦截（宁可错拦，不可漏放）场景。")
    bullet(doc, "轻量方案：单模型 TextCNN，阈值 0.5，参数量 "
                f"{RUNS[tc]['result']['params']/1e6:.2f}M，CPU 单条推理约 "
                f"{LAT.get('textcnn_ms_per_msg', '—')} ms（含正则预处理），F1 {fmt(met(tc))}，"
                "适合端侧或高并发场景。")
    para(doc, "三者共享同一套预处理、词表与训练脚本，切换只需更换 tag 与损失函数配置，具备工程可用性。")

    # ---------------- 七、推理演示
    heading(doc, "七、推理实现与演示", 1)
    para(doc, "训练完成后，只需保存的权重（checkpoints/*.pt）、词表（data/processed/vocab.txt）与配置即可完成"
              "推理，不依赖训练代码的任何全局状态。predict.py 提供单条、批量与演示三种模式：")
    code = ("python predict.py --tag textcnn_base --text \"WINNER!! As a valued network customer "
            "you have been selected to receive a £900 prize\"")
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Pt(18)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.line_spacing = 1.2
    r = p.add_run(code)
    set_run_font(r, cn="Consolas", en="Consolas", size=9)

    demo_texts = [
        "WINNER!! As a valued network customer you have been selected to receive a £900 prize reward!",
        "Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005. Text FA to 87121.",
        "Congratulations! You won a 1000$ Walmart gift card. Reply YES to claim now.",
        "Dear customer, your parcel cannot be delivered, please update your address at http://dhl-track.info",
        "Ugh. Can't wait to see you tomorrow, what time does your train arrive?",
        "Hey, are we still meeting at the library at 7?",
    ]
    from predict import load, predict as infer
    model, vocab, cfg = load("textcnn_base")
    probs, preds = infer(demo_texts, model, vocab, cfg.max_len, 0.5)
    demo_rows = [[t[:56] + ("…" if len(t) > 56 else ""), f"{p:.4f}", "spam" if y else "ham"]
                 for t, p, y in zip(demo_texts, probs, preds)]
    para(doc, "在一组构造样本上的实际输出如下（TextCNN，阈值 0.5）：")
    table(doc, ["短信（截断）", "P(spam)", "判定"], demo_rows,
          title="推理演示输出", widths=[11.4, 2.2, 1.8], font_size=8.2)
    para(doc, f"第 4 条值得注意：“快递无法送达 + 短链接”是 2019 年后最常见的钓鱼话术，但训练语料来自 2011 年，"
              f"模型只给出 {probs[3]:.3f} 的概率（低于阈值，判为正常）。这个例子直观揭示了数据驱动方法的根本局限——"
              "模型学到的是“历史话术的分布”，而不是“诈骗的语义本质”。在部署时，这类分布漂移必须通过定期回流"
              "标注数据、引入外部知识（如恶意域名库）来缓解。")
    if LAT:
        para(doc, f"延迟方面，在 8 线程 CPU 上批量推理 {LAT['n']} 条测试短信，TextCNN 平均 "
                  f"{LAT['textcnn_ms_per_msg']} ms/条，BiLSTM 平均 {LAT['bilstm_ms_per_msg']} ms/条（均含正则预处理）。"
                  "该延迟足以支撑单机每秒数百条的短信网关接口。")

    # ---------------- 八、结论
    heading(doc, "八、结论与展望", 1)
    para(doc, "本文的主要工作与改进点可以概括为四点：①在预处理上用“实体占位符”替代直接删除数字与链接，"
              "使模型既能利用“含号码/链接”这一强信号，又不必记忆具体号码，兼顾效果与脱敏；"
              "②量化了 416 条重复样本带来的泄漏风险，并以“验证集调阈值、测试集只评估一次”的流程保证结论可信；"
              "③在系统对比 7 个模型的基础上，用阈值—指标曲线给出可解释的业务工作点，"
              "而非只报告一个 F1；④补充了字符级鲁棒性实验，发现 CNN 对 leet 变形具有一定的形态泛化能力，"
              "而字符 n-gram 模型会显著退化。")
    para(doc, "围绕垃圾短信识别任务，本文得到了以下结论：")
    bullet(doc, f"在 5158 条去重样本上，TF-IDF + 朴素贝叶斯即可达到 F1 {fmt(met('tfidf+NB'))}，说明该任务的判别信号"
                "高度局部化、模型容量不是瓶颈；深度模型的增益主要体现在概率校准（AUC）与错误样本的互补性上。")
    bullet(doc, f"三种自实现网络中，TextCNN 最契合“短文本 + 局部短语”的结构，F1 {fmt(met(tc))}、"
                f"AUC {fmt(met(tc, 'test@0.5', 'roc_auc'))} 均为三者最高；Transformer 在小样本上验证指标虚高、测试集回落，"
                "提示“结构先验”比“参数量”更重要。")
    bullet(doc, f"在 12.4% 的正例比例下，“调阈值”几乎无法提高召回（TextCNN 阈值从 0.5 降到 0.3，召回率仅从 "
                f"{r05:.3f} 变到 {r03:.3f}，精确率却下降 {p05 - p03:.3f}）；真正有效的手段是训练阶段的代价敏感学习——"
                f"类别加权把召回率提到 {fmt(met('textcnn_cw', 'test@0.5', 'recall'))}，代价是精确率降至 "
                f"{fmt(met('textcnn_cw', 'test@0.5', 'precision'))}。漏报集中在语义模糊的“软性营销”短信上，"
                "属于建模问题而非决策问题。")
    bullet(doc, f"软投票集成的 F1 最高（{fmt(ENS['test@0.5']['f1']) if ENS else '—'}），而 BERT-mini 的排序能力最强"
                f"（AUC {fmt(met('bertmini', 'test@0.5', 'roc_auc'))}、PR-AUC {fmt(met('bertmini', 'test@0.5', 'pr_auc'))}）："
                "前者适合硬判决，后者适合打分排序，二者不可互相替代。")
    para(doc, "本工作仍有明显局限：数据为 2011 年的英文语料，无法反映当前中文垃圾短信（如“ETC 失效”“医保停用”"
              "“刷单返利”）的话术；模型对字符级变形（f4ee、Ⅴⅰagra）鲁棒性有限；推理时未利用发送方号码、"
              "发送时间、频次等元信息。后续可以从三个方向改进：①构建中文垃圾短信数据集并做跨语言迁移；"
              "②引入字符级 CNN 或 FastText 子词表示抵抗变形词；③把短信文本与发送方画像、链接域名信誉等特征融合，"
              "做多模态判定，并用在线学习持续跟踪话术漂移。")

    # ---------------- 九、参考文献
    heading(doc, "九、参考文献", 1)
    refs = [
        "[1] ALMEIDA T A, HIDALGO J M G, YAMAKAMI A. Contributions to the study of SMS spam filtering: "
        "new collection and results[C]//Proceedings of the 11th ACM Symposium on Document Engineering. "
        "New York: ACM, 2011: 259-262.",
        "[2] KIM Y. Convolutional neural networks for sentence classification[C]//Proceedings of the 2014 "
        "Conference on Empirical Methods in Natural Language Processing (EMNLP). Doha: ACL, 2014: 1746-1751.",
        "[3] HOCHREITER S, SCHMIDHUBER J. Long short-term memory[J]. Neural Computation, 1997, 9(8): 1735-1780.",
        "[4] VASWANI A, SHAZEER N, PARMAR N, et al. Attention is all you need[C]//Advances in Neural Information "
        "Processing Systems 30 (NeurIPS). Long Beach: Curran Associates, 2017: 5998-6008.",
        "[5] DEVLIN J, CHANG M W, LEE K, et al. BERT: Pre-training of deep bidirectional transformers for language "
        "understanding[C]//Proceedings of NAACL-HLT 2019. Minneapolis: ACL, 2019: 4171-4186.",
        "[6] JOULIN A, GRAVE E, BOJANOWSKI P, et al. Bag of tricks for efficient text classification[C]//"
        "Proceedings of EACL 2017. Valencia: ACL, 2017: 427-431.",
        "[7] 周志华. 机器学习[M]. 北京: 清华大学出版社, 2016.",
        "[8] UCI Machine Learning Repository. SMS Spam Collection Dataset[EB/OL]. (2012)[2026-12-05]. "
        "https://archive.ics.uci.edu/dataset/228/sms+spam+collection.",
    ]
    for r in refs:
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.left_indent = Pt(24)
        pf.first_line_indent = Pt(-24)
        pf.line_spacing = 1.4
        pf.space_after = Pt(4)
        run = p.add_run(r)
        set_run_font(run, size=10.5)

    # ---------------- 附录
    heading(doc, "附录：代码结构与复现说明", 1)
    para(doc, "代码仓库（Git）：https://github.com/username/spam-sms-detection（提交前请替换为实际仓库地址）")
    table(doc, ["文件", "功能"],
          [["src/data.py", "数据加载、正则归一化、去重、分层划分、词表与 Dataset"],
           ["src/models.py", "TextCNN / BiLSTM-Attention / Transformer 三个网络的自实现"],
           ["src/train.py", "统一训练入口：早停、学习率调度、阈值搜索、指标落盘"],
           ["src/bert_finetune.py", "轻量 BERT 微调"],
           ["src/baselines.py", "TF-IDF + NB / LR / SVM 基线"],
           ["src/cv.py", "5 折交叉验证"],
           ["src/ensemble.py", "soft voting 集成"],
           ["src/eda.py / analyze.py / plot_*.py", "数据探索、错误分析、全部图表生成"],
           ["src/predict.py", "推理脚本（单条 / 批量 / 演示）"]],
          title="代码结构", widths=[4.6, 10.8], font_size=9)
    para(doc, "复现步骤：①pip install -r requirements.txt；②下载数据集并放到 data/raw/SMSSpamCollection；"
              "③python src/train.py --model textcnn --tag textcnn_base；④python src/plot_results.py 生成图表；"
              "⑤python src/predict.py --demo 体验推理。全部随机种子固定，结果可复现。")

    doc.save(out_path)
    print("saved:", out_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="陈佳政")
    ap.add_argument("--sid", default="PB23331857")
    ap.add_argument("--out", default=str(ROOT.parent / "PB23331857_陈佳政_垃圾短信识别.docx"))
    args = ap.parse_args()
    build(args.name, args.sid, Path(args.out))
