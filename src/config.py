"""全局配置：路径与超参数集中管理，保证实验可复现。"""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_FILE = DATA_DIR / "raw" / "SMSSpamCollection"
PROCESSED_DIR = DATA_DIR / "processed"
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"
CKPT_DIR = ROOT / "checkpoints"

for _d in (PROCESSED_DIR, FIG_DIR, RES_DIR, CKPT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42
LABELS = ["ham", "spam"]
LABEL2ID = {"ham": 0, "spam": 1}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


@dataclass
class Config:
    """神经网络模型的统一训练配置。"""
    seed: int = SEED
    max_len: int = 64          # 训练/推理统一截断长度（按 token 计）
    min_freq: int = 2          # 词表最小词频
    emb_dim: int = 128         # 词向量维度
    hidden_dim: int = 128
    num_filters: int = 100     # TextCNN 每个卷积核的通道数
    kernel_sizes: tuple = (2, 3, 4)
    num_heads: int = 4
    num_layers: int = 2
    batch_size: int = 64
    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.5
    patience: int = 6          # 早停轮数（监控验证集 spam-F1）


def set_seed(seed: int = SEED):
    import random
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
