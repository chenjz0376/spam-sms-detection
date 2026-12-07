# -*- coding: utf-8 -*-
"""生成精简版大作业报告：只保留评分标准要求的要点。"""
import json
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
OUT = ROOT.parent / "PB23331857_陈佳政_垃圾短信识别.docx"

SONG, HEI = "宋体", "黑体"


def set_run(run, size=12, bold=False, font=SONG):
    run.font.name = font
    run.font.size = Pt(size)
    run.bold = bold
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font)


def body(doc, text, indent=True):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = 1.5
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    if indent:
        pf.first_line_indent = Pt(24)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    set_run(p.add_run(text), 12)
    return p


def heading(doc, text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(12)
    pf.space_after = Pt(6)
    pf.line_spacing = 1.3
    pf.keep_with_next = True
    set_run(p.add_run(text), 14, True, HEI)
    return p


def caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.space_before = Pt(3)
    pf.space_after = Pt(6)
    set_run(p.add_run(text), 9)
    return p


def figure(doc, name, width_cm):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(FIG / name), width=Cm(width_cm))


def _border(cell, edge, sz=6):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = tcPr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tcPr.append(borders)
    el = OxmlElement(f"w:{edge}")
    el.set(qn("w:val"), "single")
    el.set(qn("w:sz"), str(sz))
    el.set(qn("w:color"), "000000")
    borders.append(el)


def table(doc, header, rows, widths, font_size=9, bold_rows=()):
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, w in enumerate(widths):
        for row in t.rows:
            row.cells[i].width = Cm(w)
    data = [header] + rows
    for ri, row_vals in enumerate(data):
        for ci, val in enumerate(row_vals):
            cell = t.cell(ri, ci)
            cell.width = Cm(widths[ci])
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pf = p.paragraph_format
            pf.space_before = Pt(2)
            pf.space_after = Pt(2)
            pf.line_spacing = 1.0
            set_run(p.add_run(str(val)), font_size, ri == 0 or ri - 1 in bold_rows)
    for ri in range(len(data)):
        for ci in range(len(header)):
            cell = t.cell(ri, ci)
            _border(cell, "top", 12 if ri == 0 else 4)
            _border(cell, "bottom", 12 if ri == 0 else (12 if ri == len(data) - 1 else 4))
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def page_number(section):
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            fc = OxmlElement("w:fldChar")
            fc.set(qn("w:fldCharType"), tag)
            run._r.append(fc)
        else:
            it = OxmlElement("w:instrText")
            it.set(qn("xml:space"), "preserve")
            it.text = text
            run._r.append(it)
    set_run(run, 9)


def main():
    fig_no = {"fig07_models.png": 1, "fig09_compare.png": 2}
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.top_margin = sec.bottom_margin = Cm(2.54)
    sec.left_margin = sec.right_margin = Cm(2.5)
    page_number(sec)

    st = doc.styles["Normal"]
    st.font.name = SONG
    st.font.size = Pt(12)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), SONG)

    # 标题两行
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(10)
    set_run(p.add_run("深度学习大作业——垃圾短信识别"), 18, True, HEI)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(18)
    set_run(p.add_run("陈佳政   PB23331857"), 12)

    # 一、选题
    heading(doc, "一、选题说明")
    body(doc, "短信是验证码、通知与营销的主要通道，也是电信诈骗的入口，垃圾短信识别因此有明确的实用价值。"
              "该任务形式上是短文本二分类，但有四个难点：文本极短（平均 18 个词，缺乏上下文）、类别严重不平衡"
              "（spam 仅 12.45%）、对抗性表达普遍（f4ce、£1000、txt to 87121 等变形规避关键词过滤）、"
              "公开标注语料只有五千条量级。这四点决定了本文的预处理方式、模型容量与评价指标的选择。")

    # 二、数据集与预处理
    heading(doc, "二、数据集与预处理")
    body(doc, "实验使用 UCI 机器学习库的 SMS Spam Collection v1，共 5574 条真实英文短信，垃圾短信（spam）"
              "仅占 12.45%，且短信平均只有 18 个词。判别信息集中在少量强特征上，因此预处理的目标不是把文本"
              "洗“干净”，而是保留这些信号。")
    body(doc, "原始语料含 416 条完全重复的短信，若不去重，同一条短信可能同时进入训练集与测试集，指标会虚高。"
              "按“标签 + 原文”去重后保留 5158 条，再按 8∶1∶1 分层抽样得到训练集 4125 条、验证集 515 条、"
              "测试集 518 条，三个子集的 spam 比例都在 12.4% 左右，难度一致（表 1）。")
    body(doc, "归一化不删除数字与链接，而是替换为占位符 <phone>、<url>、<money>、<num>。统计显示 spam 中"
              "含数字的占 75.2%、含电话号码的占 54.2%、含链接的占 13.7%，而 ham 分别只有 12.4%、0.1%、0.0%，"
              "“是否含号码或链接”本身就是最强的判别特征，直接删除等于抹掉信号。文本小写化后用正则统一分词，"
              "保留 ！ ？ 等标点（对促销语气有指示作用）；按最小频次 2 截断词表得 3214 词，序列截断或补齐到 64，"
              "可覆盖 99% 的样本（95 分位仅 39 个 token）。")
    caption(doc, "表 1  数据集基本情况")
    table(doc, ["统计项", "数值", "统计项", "数值"], [
        ["原始样本数", "5574", "去重后样本数", "5158"],
        ["垃圾短信占比", "12.45%", "平均 token 数", "18.41"],
        ["训练 / 验证 / 测试", "4125 / 515 / 518", "95 分位 token 数", "39"],
        ["词表规模（min_freq=2）", "3214", "序列最大长度", "64"],
    ], widths=[4.6, 3.2, 4.6, 3.2])

    # 二、模型结构
    heading(doc, "三、模型结构与实现")
    body(doc, "三个自实现网络共享“嵌入层 → 编码器 → 全连接 → softmax”的骨架，只在编码器部分不同，"
              "参数量分别为 0.53M、0.71M、0.68M，量级相当，性能差异只来自归纳偏置（图 1）。TextCNN 用宽度"
              " 2/3/4 的卷积核各 100 个捕捉“claim your prize”这类 2~4 词短语，最大池化后拼接为 300 维；"
              "BiLSTM-Attention 用双向 128 维隐状态建模顺序，再以加性注意力与掩码最大池化拼接；Transformer "
              "为 2 层 4 头、前馈 256 维的 Pre-LN 编码器，掩码均值池化后接分类层。此外微调一个 4 层、隐层 "
              "256 的轻量 BERT（约 11M 参数），作为“预训练 + 微调”的参照。")
    figure(doc, "fig07_models.png", 15.0)
    caption(doc, "图 1  三种编码器的结构与信息流对比")

    # 三、实验设置
    heading(doc, "四、实验设置")
    body(doc, "全部实验在单机 CPU（i9-13900H，32 GB 内存）上完成，PyTorch 2.15，随机种子固定为 42。三个网络"
              "统一使用 Adam（学习率 1e-3、权重衰减 1e-4）、batch 64、最多 30 轮，以验证集 spam-F1 早停"
              "（耐心 6 轮），梯度裁剪 5.0，指标停滞时学习率减半；BERT 微调用 3e-5、batch 16、8 轮（表 2）。"
              "为控制泄漏，阈值与超参数只在验证集上选择，测试集只评估一次，指标固定阈值 0.5、以 spam 为正类。")
    caption(doc, "表 2  主要超参数配置")
    table(doc, ["超参数", "三个自实现网络", "BERT-mini"], [
        ["嵌入 / 隐层维度", "128", "256（预训练）"],
        ["优化器 / 学习率", "Adam / 1e-3", "AdamW / 3e-5"],
        ["批大小 / 最大长度", "64 / 64", "16 / 64"],
        ["Dropout / 权重衰减", "0.5 / 1e-4", "0.1 / 0.01"],
        ["训练轮数", "≤ 30（早停）", "8"],
    ], widths=[5.0, 5.2, 5.4])

    # 四、优化过程
    heading(doc, "五、优化过程")
    body(doc, "以 TextCNN 为基线做 9 组对照，每组只改一个变量。类别加权（按频率反比，spam 权重约 4.02）是唯一"
              "有效提升召回的手段，召回从 0.892 升到 0.908，代价是精确率由 0.967 降到 0.908；标签平滑 0.1 的"
              "效果为负（F1 0.893），它把所有正类概率压向 0.9，而本任务的瓶颈恰恰是正类概率不够高；嵌入维度"
              " 128 最优，64 维（F1 0.909）表示能力不足，256 维（0.905）在 4125 条样本上开始过拟合；最大长度"
              "由 64 降到 32 掉到 0.913，升到 128 与基线持平，说明 64 已覆盖全部有效信息；dropout 降到 0.3 "
              "掉到 0.900，小样本需要较强正则。换两个随机种子复现，F1 分别为 0.928 与 0.912，说明在只有 65 条"
              " spam 的测试集上，0.01 量级的差异不具备统计显著性。")
    body(doc, "另外检验了“降阈值提召回”这一常见做法：阈值从 0.5 降到 0.3，召回率始终停在 0.892，精确率却由 "
              "0.967 降到 0.921；降到 0.15 才把召回推到 0.908，精确率已跌至 0.855。可见漏报的短信不是落在决策"
              "边界附近的“灰区样本”，而是被模型以极低概率判为正常的样本，事后平移阈值无能为力。这也解释了"
              "类别加权为何有效：它改变的是训练目标，而不是判决位置。")

    # 五、对比实验与量化指标
    heading(doc, "六、对比实验与量化指标")
    rows = json.loads((ROOT / "results" / "summary_table.json").read_text(encoding="utf-8"))
    label = {"tfidf+NB": "TF-IDF + 朴素贝叶斯", "tfidf+LR": "TF-IDF + 逻辑回归",
             "tfidf+SVM": "TF-IDF + 线性 SVM", "char-tfidf+LR": "字符 TF-IDF + 逻辑回归",
             "textcnn_base": "TextCNN（本文）", "bilstm_base": "BiLSTM-Attn（本文）",
             "transformer_base": "Transformer（本文）", "bertmini": "BERT-mini 微调",
             "ensemble": "集成（soft voting）"}
    body_rows = []
    for r in rows:
        body_rows.append([label[r["name"]], f"{r['accuracy']:.4f}", f"{r['precision']:.4f}",
                          f"{r['recall']:.4f}", f"{r['f1']:.4f}", f"{r['roc_auc']:.4f}",
                          f"{r['pr_auc']:.4f}"])
    caption(doc, "表 3  各模型在测试集上的表现（阈值 0.5，spam 为正类）")
    table(doc, ["模型", "准确率", "精确率", "召回率", "F1", "ROC-AUC", "PR-AUC"],
          body_rows, widths=[4.9, 2.0, 2.0, 2.0, 1.8, 2.2, 2.1], bold_rows=(len(body_rows) - 1,))

    body(doc, "传统基线 TF-IDF + 朴素贝叶斯以 F1 0.9344 与本文的 TextCNN 持平，说明该任务的判别信号高度局部化，"
              "模型容量不是瓶颈。三种自实现网络按 TextCNN（0.928）> BiLSTM-Attn（0.911）> Transformer（0.881）"
              "排序，与归纳偏置的强弱一致：判别信息集中在 2~4 词的短语片段上，局部卷积加最大池化正好匹配这一结构。"
              "Transformer 在验证集上 F1 曾达 0.945，但测试集回落到 0.881，是四个模型中泛化最差的一个。")
    body(doc, "BERT-mini 的 ROC-AUC（0.996）与 PR-AUC（0.980）全场最高，说明预训练先验显著改善了概率排序；"
              "但其在阈值 0.5 下召回只有 0.815（输出概率整体偏低），更适合打分排序而非硬判决。四个模型的 soft "
              "voting 集成取得最高 F1 0.9355 与最高精确率 0.9831，代价是 AUC（0.985）不及 BERT 单模型。")
    figure(doc, "fig09_compare.png", 15.5)
    caption(doc, "图 2  各模型测试集指标对比")

    body(doc, "为降低单次划分的偶然性，在全部 5158 条样本上做了分层 5 折交叉验证：朴素贝叶斯、TextCNN、逻辑"
              "回归的 F1 分别为 0.949、0.945、0.941，其中 TextCNN 召回最高（0.928，另两者为 0.916 与 0.905）、"
              "方差最小。鲁棒性方面，对 65 条 spam 施加 leet 替换（free→fr33、a→4）后，TextCNN 的召回反升到 "
              "0.954，因为数字归一化生成了更多 <num> 占位符，而数字密度本身就是强特征；字符级 TF-IDF + 逻辑"
              "回归则从 0.831 跌到 0.692，暴露出 n-gram 模型对字符变形的脆弱性。CPU 上单条推理耗时 TextCNN "
              "0.95 ms、BiLSTM 2.61 ms（含正则预处理），可支撑短信网关的实时判定。")

    # 六、创新点
    heading(doc, "七、创新点")
    for txt in [
        "用实体占位符代替删除：号码、链接、金额、数字保留为 <phone>、<url>、<money>、<num>，既利用"
        "“含号码或链接”这一最强信号，又避免模型记忆具体号码，兼顾效果与脱敏。",
        "量化并消除数据泄漏：指出原始语料含 416 条重复样本，去重后以“验证集调参、测试集只评估一次 + "
        "5 折交叉验证”的流程保证结论可信。",
        "用阈值曲线证否“降阈值提召回”，指出类别加权才是提升召回的有效手段，并据此给出高召回部署档位。",
        "补充字符级鲁棒性实验与 CPU 延迟实测：CNN 对 leet 变形具有一定形态泛化能力，字符 n-gram 模型"
        "则显著退化，为工业选型提供依据。",
        "给出 soft voting 集成方案与三档可落地配置（默认、高召回、轻量），F1 由 0.928 提升到 0.9355。",
    ]:
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.line_spacing = 1.5
        pf.left_indent = Pt(24)
        pf.first_line_indent = Pt(-12)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        set_run(p.add_run("· " + txt), 12)

    # 七、代码
    heading(doc, "八、代码")
    body(doc, "代码仓库（Git）：https://github.com/chenjz0376/spam-sms-detection 。包含数据清洗与划分、三个网络"
              "的实现与训练脚本、传统基线、5 折交叉验证、集成、鲁棒性测试与推理脚本；随机种子固定，按 README "
              "中的命令可复现全部结果。")

    doc.save(str(OUT))
    print("saved:", OUT)


if __name__ == "__main__":
    main()
