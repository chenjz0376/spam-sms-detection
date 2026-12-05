"""模型集成（soft voting）：对多个模型的 spam 概率取平均，评估集成增益。"""
import json

import numpy as np

from config import RES_DIR
from utils import compute_metrics, best_threshold, dump_json

MEMBERS = ["textcnn_base", "bilstm_base", "transformer_base", "bertmini"]

probs = {k: np.load(RES_DIR / f"prob_test_{k}.npy") for k in MEMBERS if (RES_DIR / f"prob_{k}.npy").exists()}
if not probs:
    probs = {k: np.load(RES_DIR / f"prob_test_{k}.npy") for k in MEMBERS}
y = np.load(RES_DIR / "y_test.npy")
y_val = np.load(RES_DIR / "y_val.npy")

val_probs = np.mean([np.load(RES_DIR / f"prob_val_{k}.npy") for k in probs], axis=0)
test_prob = np.mean(list(probs.values()), axis=0)
thr, val_f1 = best_threshold(y_val, val_probs)

res = {"members": list(probs), "threshold_tuned": round(thr, 3), "val_f1_tuned": round(val_f1, 4),
       "test@0.5": compute_metrics(y, test_prob, 0.5),
       "test@0.3": compute_metrics(y, test_prob, 0.3),
       "test@tuned": compute_metrics(y, test_prob, thr)}
np.save(RES_DIR / "prob_test_ensemble.npy", test_prob)
np.save(RES_DIR / "prob_val_ensemble.npy", val_probs)
dump_json(res, RES_DIR / "ensemble.json")

print("集成成员:", ", ".join(res["members"]))
for k, v in res["test@0.5"].items():
    print(f"  {k:10s}: {v:.4f}")
