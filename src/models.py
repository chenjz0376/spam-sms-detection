"""三个自实现的文本分类网络：TextCNN / BiLSTM-Attention / Transformer-Encoder。

所有模型输入 shape=(B, L) 的 token id，输出 shape=(B, 2) 的 logits。
"""
import math

import torch
import torch.nn as nn


def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


class TextCNN(nn.Module):
    """Kim (2014) Convolutional Neural Networks for Sentence Classification。

    1x2 / 1x3 / 1x4 三种宽度的卷积核在词向量序列上滑动，提取 n-gram 局部特征，
    每个通道做时间维最大池化，拼接后接全连接分类。
    """

    def __init__(self, vocab_size, emb_dim=128, num_filters=100, kernel_sizes=(2, 3, 4),
                 num_classes=2, dropout=0.5, padding_idx=0, emb_matrix=None, freeze_emb=False):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=padding_idx)
        if emb_matrix is not None:
            self.embedding.weight.data.copy_(emb_matrix)
        self.embedding.weight.requires_grad = not freeze_emb

        self.convs = nn.ModuleList([
            nn.Conv2d(1, num_filters, (k, emb_dim)) for k in kernel_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)
        self.apply(init_weights)

    def forward(self, x):
        emb = self.dropout(self.embedding(x))            # (B, L, E)
        emb = emb.unsqueeze(1)                            # (B, 1, L, E)
        feats = []
        for conv in self.convs:
            h = torch.relu(conv(emb)).squeeze(3)          # (B, C, L-k+1)
            feats.append(torch.max(h, dim=2).values)      # (B, C)
        out = self.dropout(torch.cat(feats, dim=1))
        return self.fc(out)


class BiLSTMAttention(nn.Module):
    """双向 LSTM + 加性注意力池化。

    LSTM 建模长距离上下文，注意力层为每个时间步学习权重并加权求和，
    同时拼接最大池化特征以保留显著性信号。
    """

    def __init__(self, vocab_size, emb_dim=128, hidden_dim=128, num_classes=2,
                 dropout=0.5, padding_idx=0, num_layers=1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=padding_idx)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, num_layers=num_layers,
                            batch_first=True, bidirectional=True)
        self.attn = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.Tanh(),
                                  nn.Linear(hidden_dim, 1, bias=False))
        self.fc = nn.Linear(hidden_dim * 4, num_classes)

    def forward(self, x):
        mask = (x != 0)                                   # (B, L)
        emb = self.dropout(self.embedding(x))
        h, _ = self.lstm(emb)                             # (B, L, 2H)
        score = self.attn(h).squeeze(-1)                  # (B, L)
        score = score.masked_fill(~mask, -1e9)
        alpha = torch.softmax(score, dim=1)
        ctx = torch.bmm(alpha.unsqueeze(1), h).squeeze(1)  # (B, 2H)
        h_max = h.masked_fill(~mask.unsqueeze(-1), -1e9).max(dim=1).values
        return self.fc(self.dropout(torch.cat([ctx, h_max], dim=1)))


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512, dropout=0.1):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(x + self.pe[:, : x.size(1)])


class TransformerClassifier(nn.Module):
    """从零训练的 Transformer Encoder：多头自注意力 + 前馈网络 + 残差 + LayerNorm。"""

    def __init__(self, vocab_size, emb_dim=128, num_heads=4, num_layers=2, dim_ff=256,
                 num_classes=2, dropout=0.2, padding_idx=0, max_len=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=padding_idx)
        self.pos = PositionalEncoding(emb_dim, max_len=max_len, dropout=dropout)
        layer = nn.TransformerEncoderLayer(d_model=emb_dim, nhead=num_heads, dim_feedforward=dim_ff,
                                           dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(emb_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(emb_dim, num_classes)

    def forward(self, x):
        mask = (x != 0)
        h = self.pos(self.embedding(x) * math.sqrt(self.embedding.embedding_dim))
        h = self.encoder(h, src_key_padding_mask=~mask)
        m = mask.unsqueeze(-1).float()
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1e-6)   # 掩码均值池化
        return self.fc(self.dropout(self.norm(pooled)))


def build_model(name: str, vocab_size: int, cfg, **kw):
    if name == "textcnn":
        return TextCNN(vocab_size, emb_dim=cfg.emb_dim, num_filters=cfg.num_filters,
                       kernel_sizes=cfg.kernel_sizes, dropout=cfg.dropout, **kw)
    if name == "bilstm":
        return BiLSTMAttention(vocab_size, emb_dim=cfg.emb_dim, hidden_dim=cfg.hidden_dim,
                               dropout=cfg.dropout, **kw)
    if name == "transformer":
        return TransformerClassifier(vocab_size, emb_dim=cfg.emb_dim, num_heads=cfg.num_heads,
                                     num_layers=cfg.num_layers, dim_ff=cfg.hidden_dim * 2,
                                     dropout=0.2, max_len=cfg.max_len, **kw)
    raise ValueError(f"unknown model: {name}")
