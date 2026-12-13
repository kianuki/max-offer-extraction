"""Есть ли в формулировках договорённостей сигнал, который модели не взяли.

Группы договорённостей ищем регулярками по репликам покупателя:
- роли перевёрнуты (клиент сам продаёт);
- цена конкурента ("нашёл за 50", "другие просят");
- вопрос о цене объявления ("актуальна?", "стоит?").

Внутри каждой группы метка = есть ли в эталоне цена. Сравниваем AUC:
1. итоговой P(цена есть) моих моделей (среднее 1 - P(NONE) ruRoberta-large и извлекающей модели);
2. TF-IDF + логрег, обученного только на чатах группы (5 фолдов по chat_id, как везде);
3. того же логрега с P(цена есть) как дополнительным признаком.
Если 2 и 3 заметно выше 1, в формулировках есть сигнал, который модели не используют.

Запуск из корня репозитория: python experiments/checks/convention_signal.py
"""
import argparse
import glob
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))  # experiments: checks, compare_pilot
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from checks.sale_chats import LISTING, SELL
from utils import fold_of, load_data

COMPETITOR = re.compile(r"нашл?[её]л|нашла|нашли|другие (?:просят|предлагают|делают|берут|отдают)|в другом месте|"
                        r"у других|предлагают за|предложили за|дешевле|конкурент", re.I)


def p_price(data, listwise_oof, extractive_dir):
    lw = pd.read_csv(listwise_oof, dtype={"chat_id": str}).groupby("chat_id").p_none.first()
    ext = pd.concat([pd.read_csv(f, dtype={"chat_id": str}, keep_default_na=False)
                     for f in glob.glob(f"{extractive_dir}/extractive_chat_oof_fold*.csv")])
    ext = ext.groupby("chat_id").p_none.first()
    large = 1 - data["chat_id"].map(lw).fillna(1.0)  # чат без кандидатов - цены нет
    extractive = 1 - data["chat_id"].map(ext)
    return ((large + extractive) / 2).values


def cv_proba(texts, y, folds, extra=None):
    """Предсказания логрега на TF-IDF (слова 1-2 и символы 2-5) по 5 фолдам; extra - дополнительный признак."""
    proba = np.zeros(len(y))
    for k in range(5):
        tr, te = folds != k, folds == k
        if te.sum() == 0 or len(set(y[tr])) < 2:
            continue
        words = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
        x_tr = hstack([words.fit_transform(texts[tr]), chars.fit_transform(texts[tr])])
        x_te = hstack([words.transform(texts[te]), chars.transform(texts[te])])
        if extra is not None:
            x_tr = hstack([x_tr, csr_matrix(extra[tr, None] * 3)])
            x_te = hstack([x_te, csr_matrix(extra[te, None] * 3)])
        model = LogisticRegression(C=2.0, max_iter=2000, class_weight="balanced")
        model.fit(x_tr, y[tr])
        proba[te] = model.predict_proba(x_te)[:, 1]
    return proba


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--listwise-oof", default="artifacts/large/listwise_oof.csv")
    parser.add_argument("--extractive", default="artifacts/extractive_full")
    args = parser.parse_args()

    data = pd.concat([load_data(f"{args.data}/train.csv"), load_data(f"{args.data}/val.csv")], ignore_index=True)
    data["buyer"] = [" \n ".join(m["text"] for m in ms if not m["side"]) for ms in data["messages"]]
    data["dialog"] = [" \n ".join(("[S] " if m["side"] else "[B] ") + m["text"] for m in ms) for ms in data["messages"]]
    data["p_price"] = p_price(data, args.listwise_oof, args.extractive)
    data["fold"] = data["chat_id"].map(fold_of)
    data["y"] = (data["target"] != "NONE").astype(int)

    groups = {
        "роли перевёрнуты, Services": (data["vertical"] == "Services") & data["buyer"].str.contains(SELL),
        "роли перевёрнуты, все вертикали": data["buyer"].str.contains(SELL),
        "цена конкурента, все вертикали": data["buyer"].str.contains(COMPETITOR),
        "вопрос о цене объявления, все": data["buyer"].str.contains(LISTING),
        "вопрос о цене объявления, Services": (data["vertical"] == "Services") & data["buyer"].str.contains(LISTING),
    }
    print("AUC внутри группы; в скобках - только чаты, где наша P(цена есть) от 0.1 до 0.9")
    print(f"{'группа':38s} {'чатов':>11s} {'с ценой':>8s} {'модель':>14s} {'TF-IDF':>14s} {'TF-IDF+модель':>14s}")
    for name, mask in groups.items():
        g = data[mask]
        y, folds, p = g["y"].values, g["fold"].values, g["p_price"].values
        text = cv_proba(g["dialog"].values, y, folds)
        both = cv_proba(g["dialog"].values, y, folds, extra=p)
        band = (p > 0.1) & (p < 0.9)
        cells = []
        for pred in (p, text, both):
            in_band = roc_auc_score(y[band], pred[band]) if len(set(y[band])) == 2 else float("nan")
            cells.append(f"{roc_auc_score(y, pred):.3f} ({in_band:.3f})")
        print(f"{name:38s} {len(g):5d} ({band.sum():3d}) {y.mean():8.2f} " + " ".join(f"{c:>14s}" for c in cells))

if __name__ == "__main__":
    main()
