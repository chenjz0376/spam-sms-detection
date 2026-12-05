"""推理脚本：加载已训练权重，对新短信做垃圾短信判定（可直接演示）。

用法：
    python predict.py --text "WINNER!! You have won a £1000 prize. Call 09061701461 now!"
    python predict.py --file inputs.txt --threshold 0.5
    python predict.py --demo
"""
import argparse

import torch

from config import CKPT_DIR, PROCESSED_DIR, ID2LABEL
from data import Vocab, clean_text
from models import build_model
from config import Config


def load(tag):
    ckpt = torch.load(CKPT_DIR / f"{tag}.pt", map_location="cpu", weights_only=False)
    args = ckpt["args"]
    cfg = Config(max_len=ckpt["max_len"], emb_dim=ckpt["emb_dim"], dropout=args["dropout"])
    vocab = Vocab.load(PROCESSED_DIR / "vocab.txt")
    model = build_model(ckpt["model"], len(vocab), cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, vocab, cfg


@torch.no_grad()
def predict(texts, model, vocab, max_len, threshold=0.5):
    ids = torch.tensor([vocab.encode(clean_text(t), max_len) for t in texts])
    prob = torch.softmax(model(ids), dim=1)[:, 1].numpy()
    return prob, (prob >= threshold).astype(int)


DEMO = [
    "WINNER!! As a valued network customer you have been selected to receivea £900 prize reward! To claim call 09061701461.",
    "Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005. Text FA to 87121 to receive entry.",
    "Ugh. Can't wait to see you tomorrow, what time does your train arrive?",
    "Ok lar... Joking wif u oni...",
    "Dear customer, your parcel cannot be delivered, please update your address at http://dhl-track.info",
    "I'll be home around 8, do you want me to bring anything?",
    "Congratulations! You won a 1000$ Walmart gift card. Reply YES to claim now.",
    "Hey, are we still meeting at the library at 7?",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="textcnn_base")
    ap.add_argument("--text", default=None)
    ap.add_argument("--file", default=None)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    model, vocab, cfg = load(args.tag)
    if args.text:
        texts = [args.text]
    elif args.file:
        texts = [l.strip() for l in open(args.file, encoding="utf-8") if l.strip()]
    else:
        texts = DEMO

    probs, preds = predict(texts, model, vocab, cfg.max_len, args.threshold)
    print(f"{'P(spam)':>8} | {'判定':<6} | 短信（截断显示）")
    print("-" * 92)
    for t, p, y in zip(texts, probs, preds):
        print(f"{p:8.4f} | {ID2LABEL[y]:<6} | {t[:70]}")


if __name__ == "__main__":
    main()
