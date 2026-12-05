"""传统机器学习基线：TF-IDF 特征 + 朴素贝叶斯 / 逻辑回归 / 线性 SVM。

用于与神经网络模型做对照，量化“深度模型带来的增益”。
"""
import time

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from config import RES_DIR, PROCESSED_DIR
from data import build_dataset
from utils import compute_metrics, best_threshold, dump_json

train, val, test, _, _ = build_dataset(save=False)


def run(name, vectorizer, clf):
    pipe = Pipeline([("tfidf", vectorizer), ("clf", clf)])
    t0 = time.time()
    pipe.fit(train["clean"], train["label"])
    val_prob = pipe.predict_proba(val["clean"])[:, 1]
    thr, _ = best_threshold((val["label"] == "spam").astype(int).values, val_prob)
    test_prob = pipe.predict_proba(test["clean"])[:, 1]
    y_test = (test["label"] == "spam").astype(int).values
    res = {
        "name": name,
        "train_time_sec": round(time.time() - t0, 2),
        "threshold_tuned": round(thr, 3),
        "test@0.5": compute_metrics(y_test, test_prob, 0.5),
        "test@tuned": compute_metrics(y_test, test_prob, thr),
        "n_features": len(pipe.named_steps["tfidf"].get_feature_names_out()),
    }
    np.save(RES_DIR / f"prob_test_{name}.npy", test_prob)
    print(f"{name:28s} acc={res['test@0.5']['accuracy']:.4f} "
          f"P={res['test@0.5']['precision']:.4f} R={res['test@0.5']['recall']:.4f} "
          f"F1={res['test@0.5']['f1']:.4f} AUC={res['test@0.5']['roc_auc']:.4f}")
    return res


word_vec = lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=False)
char_vec = lambda: TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2,
                                   sublinear_tf=True, lowercase=False)

results = [
    run("tfidf+NB", word_vec(), MultinomialNB(alpha=0.1)),
    run("tfidf+LR", word_vec(), LogisticRegression(C=10, max_iter=2000)),
    run("tfidf+SVM", word_vec(), CalibratedClassifierCV(LinearSVC(C=1.0), cv=3)),
    run("char-tfidf+LR", char_vec(), LogisticRegression(C=10, max_iter=2000)),
]
np.save(RES_DIR / "y_test.npy", (test["label"] == "spam").astype(int).values)
np.save(RES_DIR / "y_val.npy", (val["label"] == "spam").astype(int).values)
dump_json(results, RES_DIR / "baselines.json")
