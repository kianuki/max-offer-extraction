"""Итоговое решение: есть ли цена (presence.py) + какой кандидат (ranker.py, при желании + cross_encoder.py).

Запуск без трансформера:  python experiments/solution.py --data data --out answer.csv
С трансформером:          python src/cross_encoder.py --data data --out artifacts
                          python experiments/solution.py --data data --out answer.csv --ce artifacts
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from presence import presence_proba, train_presence
from ranker import best_per_chat, build_candidates, predict_proba, train_model
from utils import VERTICALS, f1, load_data, print_report, save_answer


def score_chats(train, df, ce=None):
    """Обучаемся на train, для каждого чата из df возвращаем лучший кандидат и уверенность, что цена есть.

    ce - вероятности кросс-энкодера для кандидатов df (если есть, усредняем их с логрегом).
    """
    ranker = train_model(build_candidates(train))
    cands = build_candidates(df)
    cands["proba"] = predict_proba(ranker, cands)
    if ce is not None:
        cands = cands.merge(ce.rename(columns={"proba": "ce"}), on=["chat_id", "msg_index", "start"])
        cands["proba"] = (cands["proba"] + cands["ce"]) / 2
    best = best_per_chat(df, cands)

    presence = train_presence(train)
    # уверенность, что цена есть: среднее двух моделей
    best["score"] = (best["proba"] + presence_proba(presence, df)) / 2
    best["target"] = df["target"].values if "target" in df else "NONE"
    return best


def apply_thresholds(table, thresholds):
    limit = table["vertical"].map(thresholds)
    return np.where(table["score"] >= limit, table["cand"], "NONE")


def choose_thresholds(table):
    thresholds = {}
    for v in VERTICALS:
        part = table[table["vertical"] == v]
        scores = {}
        for t in np.arange(0.05, 0.95, 0.01):
            pred = np.where(part["score"] >= t, part["cand"], "NONE")
            scores[t] = f1(pred, part["target"])
        thresholds[v] = max(scores, key=scores.get)
        print(f"  {v}: threshold={thresholds[v]:.2f}  f1={scores[thresholds[v]]:.3f}")
    return thresholds


def oof_table(train):
    """Out-of-fold предсказания на train: по ним подбираем пороги, не трогая val."""
    parts = []
    for train_idx, test_idx in KFold(n_splits=5, shuffle=True, random_state=0).split(train):
        parts.append(score_chats(train.iloc[train_idx], train.iloc[test_idx]))
    return pd.concat(parts)


def read_ce(path):
    ce = pd.read_csv(path, dtype={"chat_id": str})
    return ce[["chat_id", "msg_index", "start", "proba"]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="answer.csv")
    parser.add_argument("--ce", default=None, help="папка с ce_val.csv и ce_test.csv от cross_encoder.py")
    args = parser.parse_args()

    train = load_data(f"{args.data}/train.csv")
    val = load_data(f"{args.data}/val.csv")
    test = load_data(f"{args.data}/test.csv")

    if args.ce is None:
        print("thresholds: out-of-fold on train")
        thresholds = choose_thresholds(oof_table(train))
        val["pred"] = apply_thresholds(score_chats(train, val), thresholds)
        print_report("solution", val)

        print("train + val -> test")
        full = pd.concat([train, val], ignore_index=True)
        thresholds = choose_thresholds(oof_table(full))
        test["pred"] = apply_thresholds(score_chats(full, test), thresholds)
    else:
        # кросс-энкодер обучен только на train, поэтому пороги подбираем на val,
        # и оценка на val здесь немного оптимистична
        print("thresholds: val (cross-encoder is trained on train only)")
        val_table = score_chats(train, val, read_ce(f"{args.ce}/ce_val.csv"))
        thresholds = choose_thresholds(val_table)
        val["pred"] = apply_thresholds(val_table, thresholds)
        print_report("solution + cross-encoder (optimistic)", val)

        test_table = score_chats(train, test, read_ce(f"{args.ce}/ce_test.csv"))
        test["pred"] = apply_thresholds(test_table, thresholds)

    save_answer(test, "pred", args.out)


if __name__ == "__main__":
    main()
