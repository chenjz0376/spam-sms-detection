"""推理延迟测试：单条短信（含预处理）在 CPU 上的平均耗时。"""
import json
import time

import numpy as np
import torch
import pandas as pd

from config import CKPT_DIR, RES_DIR, PROCESSED_DIR
from predict import load, predict

torch.set_num_threads(8)
df = pd.read_csv(PROCESSED_DIR / "test.csv")
texts = df["text"].tolist()
out = {"n": len(texts)}

for tag, key in [("textcnn_base", "textcnn_ms_per_msg"), ("bilstm_base", "bilstm_ms_per_msg")]:
    model, vocab, cfg = load(tag)
    predict(texts[:5], model, vocab, cfg.max_len)       # 预热
    t0 = time.perf_counter()
    predict(texts, model, vocab, cfg.max_len)
    dt = (time.perf_counter() - t0) * 1000 / len(texts)
    out[key] = round(dt, 2)
    print(tag, f"{dt:.2f} ms/msg")

(RES_DIR / "latency.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
