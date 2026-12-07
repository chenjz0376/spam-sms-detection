# 垃圾短信识别（Spam SMS Detection）

《深度学习实践》课程大作业 · 基础题 2。

代码仓库：<https://github.com/chenjz0376/spam-sms-detection>

在 UCI SMS Spam Collection v.1（5574 条英文短信，去重后 5158 条）上完成垃圾短信二分类，
自实现 TextCNN、BiLSTM-Attention、Transformer Encoder 三种网络，与 TF-IDF 传统基线、
轻量 BERT 微调做系统对比，并给出集成方案与推理脚本。

## 目录结构

```
spam-sms-detection/
├── data/
│   ├── raw/SMSSpamCollection      # 原始数据（UCI，制表符分隔）
│   └── processed/                 # 清洗后的 train/val/test、词表、统计
├── src/
│   ├── config.py                  # 路径与超参数
│   ├── data.py                    # 正则归一化、去重、分层划分、词表与 Dataset
│   ├── models.py                  # TextCNN / BiLSTM-Attention / Transformer
│   ├── train.py                   # 统一训练入口（早停/调度/阈值搜索/落盘）
│   ├── bert_finetune.py           # 轻量 BERT 微调
│   ├── baselines.py               # TF-IDF + NB / LR / SVM
│   ├── cv.py                      # 5 折交叉验证
│   ├── ensemble.py                # soft voting 集成
│   ├── eda.py / analyze.py        # 数据探索、错误分析
│   ├── plot_arch.py / plot_results.py  # 模型结构图、结果图
│   ├── bench.py                   # 推理延迟测试
│   ├── predict.py                 # 推理（单条 / 批量 / 演示）
│   └── make_report.py             # 生成 Word 报告
├── figures/                       # 全部图片（含公式渲染）
├── results/                       # 指标 JSON、概率 npy、日志
├── checkpoints/                   # 模型权重（不入库）
└── requirements.txt
```

## 环境

Python 3.13 + PyTorch 2.15（CPU 即可，全部实验在 i9-13900H 上完成）。

```bash
pip install -r requirements.txt
```

## 数据

从 UCI 下载 SMS Spam Collection：

```bash
# https://archive.ics.uci.edu/dataset/228/sms+spam+collection
# 解压后把 SMSSpamCollection 放到 data/raw/
python src/data.py          # 生成 data/processed/{train,val,test}.csv 与 stats.json
```

划分方式：按“标签 + 原文”去重后，分层抽样 8:1:1，`seed=42`。

## 训练

```bash
# 三个自实现模型
python src/train.py --model textcnn      --tag textcnn_base
python src/train.py --model bilstm       --tag bilstm_base
python src/train.py --model transformer  --tag transformer_base

# 传统基线
python src/baselines.py

# 轻量 BERT（国内网络需设置镜像）
#   PowerShell: $env:HF_ENDPOINT="https://hf-mirror.com"
python src/bert_finetune.py --model-name google/bert_uncased_L-4_H-256_A-4 \
    --tokenizer-name bert-base-uncased --tag bertmini --epochs 8 --lr 3e-5

# 消融实验（类别权重 / 标签平滑 / emb / max_len / dropout / 多随机种子）
python src/train.py --model textcnn --tag textcnn_cw --class-weight balanced
python src/train.py --model textcnn --tag textcnn_ls --label-smoothing 0.1
python src/train.py --model textcnn --tag textcnn_emb64 --emb-dim 64
python src/train.py --model textcnn --tag textcnn_len32 --max-len 32

# 集成与 5 折交叉验证
python src/ensemble.py
python src/cv.py --what all
```

## 出图与报告

```bash
python src/eda.py            # 图 1–2、词云、关键词
python src/plot_arch.py      # 结构示意图
python src/analyze.py        # 错误样本、实体分布、阈值曲线
python src/plot_results.py   # 训练曲线、模型对比、ROC/PR、混淆矩阵、消融图
python src/bench.py          # 推理延迟
python src/make_report.py    # 生成 Word 报告
```

## 推理

```bash
python src/predict.py --demo
python src/predict.py --tag textcnn_base --text "WINNER!! You have won a £900 prize, call 09061701461"
python src/predict.py --file inputs.txt --threshold 0.3
```

## 主要结果（测试集 518 条，阈值 0.5）

| 模型 | 准确率 | 精确率 | 召回率 | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| TF-IDF + NB | 0.9846 | 1.0000 | 0.8769 | 0.9344 | 0.9736 | 0.9447 |
| TF-IDF + LR | 0.9826 | 0.9828 | 0.8769 | 0.9268 | 0.9827 | 0.9603 |
| TF-IDF + 线性 SVM | 0.9826 | 0.9667 | 0.8923 | 0.9280 | 0.9846 | 0.9605 |
| 字符 TF-IDF + LR | 0.9788 | 1.0000 | 0.8308 | 0.9076 | 0.9893 | 0.9764 |
| TextCNN | 0.9826 | 0.9667 | 0.8923 | 0.9280 | 0.9818 | 0.9516 |
| BiLSTM-Attn | 0.9788 | 0.9655 | 0.8615 | 0.9106 | 0.9787 | 0.9533 |
| Transformer | 0.9691 | 0.8551 | 0.9077 | 0.8806 | 0.9810 | 0.9521 |
| BERT-mini | 0.9749 | 0.9815 | 0.8154 | 0.8908 | 0.9961 | 0.9802 |
| **集成（soft voting）** | **0.9846** | **0.9831** | **0.8923** | **0.9355** | 0.9846 | 0.9591 |

详见 `results/summary_table.json` 与 Word 报告。

## 说明

- 全部代码为本人实现，模型结构参考 Kim (2014)、Hochreiter & Schmidhuber (1997)、Vaswani et al. (2017)、
  Devlin et al. (2019)，未直接调用现成的文本分类库。
- 数据去重与“验证集调阈值、测试集只评估一次”的流程用于避免数据泄漏，详见报告 2.3、2.4 节。
