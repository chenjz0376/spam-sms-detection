"""神经网络模型训练脚本。

用法示例：
    python train.py --model textcnn --tag textcnn_base
    python train.py --model bilstm --class-weight balanced --tag bilstm_balanced
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam

from config import Config, CKPT_DIR, RES_DIR, PROCESSED_DIR, set_seed
from data import build_dataset, Vocab, get_dataloaders
from models import build_model
from utils import compute_metrics, best_threshold, dump_json


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="textcnn", choices=["textcnn", "bilstm", "transformer"])
    p.add_argument("--tag", default="")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-len", type=int, default=64)
    p.add_argument("--emb-dim", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--class-weight", default="none", choices=["none", "balanced"])
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--threads", type=int, default=8)
    return p.parse_args()


def evaluate(model, loader, device, criterion=None):
    model.eval()
    probs, ys, loss_sum, n = [], [], 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            if criterion is not None:
                loss_sum += criterion(logits, y).item() * len(y)
                n += len(y)
            probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
            ys.append(y.cpu().numpy())
    return np.concatenate(probs), np.concatenate(ys), (loss_sum / max(n, 1))


def main():
    args = parse_args()
    cfg = Config(seed=args.seed, max_len=args.max_len, emb_dim=args.emb_dim, dropout=args.dropout,
                 batch_size=args.batch_size, lr=args.lr, epochs=args.epochs, patience=args.patience)
    tag = args.tag or f"{args.model}"
    set_seed(cfg.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train, val, test, stats, _ = build_dataset(save=False)
    vocab = Vocab.build(train["clean"], min_freq=cfg.min_freq)
    vocab.save(PROCESSED_DIR / "vocab.txt")
    loaders = get_dataloaders(train, val, test, vocab, cfg.max_len, cfg.batch_size)

    model = build_model(args.model, len(vocab), cfg).to(device)
    n_param = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if args.class_weight == "balanced":
        cnt = train["label"].value_counts().to_dict()
        w = torch.tensor([len(train) / (2 * cnt["ham"]), len(train) / (2 * cnt["spam"])],
                         dtype=torch.float, device=device)
    else:
        w = None
    criterion = nn.CrossEntropyLoss(weight=w, label_smoothing=args.label_smoothing)
    optimizer = Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    history, best_f1, best_epoch, wait = [], -1, 0, 0
    ckpt_path = CKPT_DIR / f"{tag}.pt"
    t0 = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        tr_loss, seen = 0.0, 0
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            tr_loss += loss.item() * len(y)
            seen += len(y)

        val_prob, val_y, val_loss = evaluate(model, loaders["val"], device, criterion)
        vm = compute_metrics(val_y, val_prob)
        row = {"epoch": epoch, "train_loss": round(tr_loss / seen, 4),
               "val_loss": round(val_loss, 4), "val_acc": round(vm["accuracy"], 4),
               "val_f1": round(vm["f1"], 4), "val_recall": round(vm["recall"], 4),
               "val_precision": round(vm["precision"], 4)}
        history.append(row)
        print(f"[{tag}] epoch {epoch:02d} | train_loss {row['train_loss']:.4f} | "
              f"val_loss {row['val_loss']:.4f} | val_acc {vm['accuracy']:.4f} | val_f1 {vm['f1']:.4f}")
        scheduler.step(vm["f1"])

        if vm["f1"] > best_f1:
            best_f1, best_epoch, wait = vm["f1"], epoch, 0
            torch.save({"model": args.model, "state_dict": model.state_dict(),
                        "vocab_size": len(vocab), "emb_dim": cfg.emb_dim, "max_len": cfg.max_len,
                        "args": vars(args)}, ckpt_path)
        else:
            wait += 1
            if wait >= cfg.patience:
                print(f"early stop at epoch {epoch} (best val_f1={best_f1:.4f})")
                break

    # ---- 载入最优权重，在验证集上做阈值搜索，再评估测试集
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    val_prob, val_y, _ = evaluate(model, loaders["val"], device)
    thr, val_f1_tuned = best_threshold(val_y, val_prob)
    test_prob, test_y, _ = evaluate(model, loaders["test"], device)

    result = {
        "tag": tag, "model": args.model, "params": int(n_param),
        "best_epoch": best_epoch, "best_val_f1": round(best_f1, 4),
        "train_time_sec": round(time.time() - t0, 1),
        "threshold_tuned": round(thr, 3), "val_f1_tuned": round(val_f1_tuned, 4),
        "val@0.5": compute_metrics(val_y, val_prob, 0.5),
        "val@tuned": compute_metrics(val_y, val_prob, thr),
        "test@0.5": compute_metrics(test_y, test_prob, 0.5),
        "test@tuned": compute_metrics(test_y, test_prob, thr),
    }
    dump_json({"config": vars(args), "result": result, "history": history},
              RES_DIR / f"run_{tag}.json")
    np.save(RES_DIR / f"prob_test_{tag}.npy", test_prob)
    np.save(RES_DIR / f"prob_val_{tag}.npy", val_prob)
    np.save(RES_DIR / f"y_test.npy", test_y)
    np.save(RES_DIR / f"y_val.npy", val_y)
    print(f"\n=== {tag} 测试集(阈值0.5) ===")
    for k, v in result["test@0.5"].items():
        print(f"  {k:10s}: {v:.4f}")
    print(f"=== {tag} 测试集(阈值{thr:.2f}) ===")
    for k, v in result["test@tuned"].items():
        print(f"  {k:10s}: {v:.4f}")


if __name__ == "__main__":
    main()
