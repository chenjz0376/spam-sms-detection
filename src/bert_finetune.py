"""预训练语言模型微调：BERT-base-uncased 作为强基线/上限对照。

用法：先设置镜像（国内网络）：$env:HF_ENDPOINT="https://hf-mirror.com"
    python bert_finetune.py --epochs 4
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from config import RES_DIR, CKPT_DIR, LABEL2ID, set_seed
from data import build_dataset
from utils import compute_metrics, best_threshold, dump_json

MODEL_NAME = "bert-base-uncased"


class BertSMS(Dataset):
    def __init__(self, df, tok, max_len):
        enc = tok(list(df["clean"]), truncation=True, max_length=max_len,
                  padding="max_length", return_tensors="pt")
        self.ids = enc["input_ids"]
        self.mask = enc["attention_mask"]
        self.y = torch.tensor([LABEL2ID[l] for l in df["label"]])

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.ids[i], self.mask[i], self.y[i]


def run_eval(model, loader, device, criterion=None):
    model.eval()
    probs, ys, loss_sum, n = [], [], 0.0, 0
    with torch.no_grad():
        for ids, mask, y in loader:
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            out = model(input_ids=ids, attention_mask=mask)
            logits = out.logits
            if criterion is not None:
                loss_sum += criterion(logits, y).item() * len(y)
                n += len(y)
            probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
            ys.append(y.cpu().numpy())
    return np.concatenate(probs), np.concatenate(ys), loss_sum / max(n, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max-len", type=int, default=64)
    p.add_argument("--tag", default="bert_base")
    p.add_argument("--model-name", default="bert-base-uncased")
    p.add_argument("--tokenizer-name", default="")
    args = p.parse_args()

    set_seed(42)
    torch.set_num_threads(14)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, val, test, _, _ = build_dataset(save=False)

    tok = AutoTokenizer.from_pretrained(args.tokenizer_name or args.model_name)
    ds = {k: BertSMS(v, tok, args.max_len) for k, v in [("train", train), ("val", val), ("test", test)]}
    ld = {
        "train": DataLoader(ds["train"], batch_size=args.batch_size, shuffle=True),
        "val": DataLoader(ds["val"], batch_size=64),
        "test": DataLoader(ds["test"], batch_size=64),
    }

    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2).to(device)
    n_param = sum(p.numel() for p in model.parameters())
    opt = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = len(ld["train"]) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    crit = nn.CrossEntropyLoss()

    history, best_f1, wait = [], -1, 0
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tl, seen = 0.0, 0
        for ids, mask, y in ld["train"]:
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            opt.zero_grad()
            loss = model(input_ids=ids, attention_mask=mask, labels=y).loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tl += loss.item() * len(y)
            seen += len(y)
        vp, vy, vl = run_eval(model, ld["val"], device, crit)
        vm = compute_metrics(vy, vp)
        history.append({"epoch": ep, "train_loss": round(tl / seen, 4), "val_loss": round(vl, 4),
                        "val_acc": round(vm["accuracy"], 4), "val_f1": round(vm["f1"], 4),
                        "val_recall": round(vm["recall"], 4), "val_precision": round(vm["precision"], 4)})
        print(f"[{args.tag}] epoch {ep} | train_loss {tl/seen:.4f} | val_acc {vm['accuracy']:.4f} "
              f"| val_f1 {vm['f1']:.4f} | {time.time()-t0:.0f}s")
        if vm["f1"] > best_f1:
            best_f1, wait = vm["f1"], 0
            torch.save(model.state_dict(), CKPT_DIR / f"{args.tag}.pt")
        else:
            wait += 1
            if wait >= 2:
                print("early stop")
                break

    model.load_state_dict(torch.load(CKPT_DIR / f"{args.tag}.pt", map_location=device))
    vp, vy, _ = run_eval(model, ld["val"], device)
    thr, val_f1_tuned = best_threshold(vy, vp)
    tp, ty, _ = run_eval(model, ld["test"], device)
    dump_json({"config": vars(args),
               "result": {"tag": args.tag, "model": "bert-base-uncased", "params": int(n_param),
                          "best_val_f1": round(best_f1, 4),
                          "train_time_sec": round(time.time() - t0, 1),
                          "threshold_tuned": round(thr, 3), "val_f1_tuned": round(val_f1_tuned, 4),
                          "val@0.5": compute_metrics(vy, vp, 0.5),
                          "test@0.5": compute_metrics(ty, tp, 0.5),
                          "test@tuned": compute_metrics(ty, tp, thr)},
               "history": history}, RES_DIR / f"run_{args.tag}.json")
    np.save(RES_DIR / f"prob_test_{args.tag}.npy", tp)
    np.save(RES_DIR / f"prob_val_{args.tag}.npy", vp)
    print("\n=== BERT 测试集 ===")
    for k, v in compute_metrics(ty, tp, 0.5).items():
        print(f"  {k:10s}: {v:.4f}")


if __name__ == "__main__":
    main()
