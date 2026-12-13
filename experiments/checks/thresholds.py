"""Выбор порога на полной вложенной OOF (5 фолдов train+val) и сдвиг доли NONE между train, val и test.

1. Сравниваем способы выбора порога: точка максимума F1, максимум F1, сглаженной по соседним порогам,
   медиана лучших порогов по бутстреп-выборкам. Вес логрега: подбирается или фиксирован (w=1).
2. В каждой вертикали смотрим лучший порог отдельно на OOF-части train и OOF-части val,
   и долю чатов с ответом (не NONE) в train, val и test при одном пороге.

Запуск из корня репозитория: python experiments/checks/thresholds.py --listwise artifacts/large
"""
import argparse
import os
import pickle
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))  # experiments: checks, compare_pilot
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np
import pandas as pd

from final import (THRESHOLDS, VERTICALS, WEIGHTS, add_ce, bootstrap_delta, chat_table, lr_and_presence,
                   predict_with, report, tune)
from span import fix_spans, train_span_model
from utils import f1, fold_of, load_data


def build_tables(args):
    """То же, что в final.py: OOF-таблицы для train+val и таблицы для test."""
    data = pd.concat([load_data(f"{args.data}/train.csv").assign(part="train"),
                      load_data(f"{args.data}/val.csv").assign(part="val")], ignore_index=True)
    test = load_data(f"{args.data}/test.csv")
    folds = data["chat_id"].map(fold_of).values
    cands_parts, presence_parts = [], []
    for k in range(5):
        print(f"fold {k}", flush=True)
        c, p = lr_and_presence(data[folds != k], data[folds == k])
        cands_parts.append(c)
        presence_parts.append(p)
    cands = add_ce(pd.concat(cands_parts, ignore_index=True), [f"{args.listwise}/listwise_oof.csv"])
    presence = pd.concat(presence_parts)
    tables = {w: chat_table(cands, presence, data, w) for w in WEIGHTS}
    cands["fold"] = cands["chat_id"].map(dict(zip(data["chat_id"], folds)))
    for k in range(5):
        span_model = train_span_model(data[folds != k], cands[cands["fold"] != k])
        for w in WEIGHTS:
            tables[w].loc[folds == k, "cand"] = fix_spans(span_model, tables[w][folds == k], data)

    test_cands, test_presence = lr_and_presence(data, test)
    test_cands = add_ce(test_cands, [f"{args.listwise}/listwise_test.csv"])
    test_tables = {w: chat_table(test_cands, test_presence, test, w) for w in WEIGHTS}
    return data, folds, tables, test_tables


def bootstrap_threshold(tables, mask, vertical, w, n=50):
    """Медиана лучших порогов по бутстреп-выборкам строк mask."""
    rng = np.random.default_rng(0)
    part = tables[w][mask & (tables[w]["vertical"] == vertical).values].reset_index(drop=True)
    best = []
    for _ in range(n):
        s = part.iloc[rng.choice(len(part), len(part), replace=True)]
        scores = [f1(np.where(s["score"] >= t, s["cand"], "NONE"), s["target"]) for t in THRESHOLDS]
        best.append(THRESHOLDS[int(np.argmax(scores))])
    return np.median(best)


def nested(tables, folds, weights, method):
    pred = np.array(["NONE"] * len(folds), dtype=object)
    for k in sorted(set(folds)):
        params = {}
        for v in VERTICALS:
            if method == "point":
                params[v] = tune(tables, folds != k, v, weights)
            elif method.startswith("window"):
                params[v] = tune(tables, folds != k, v, weights, float(method[6:]))
            else:
                w, _ = tune(tables, folds != k, v, weights)
                params[v] = (w, bootstrap_threshold(tables, folds != k, v, w))
        pred[folds == k] = predict_with(tables, params)[folds == k]
    return pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--listwise", default="artifacts/large")
    parser.add_argument("--cache", default="artifacts/checks_tables.pkl")
    args = parser.parse_args()

    if os.path.exists(args.cache):
        data, folds, tables, test_tables = pickle.load(open(args.cache, "rb"))
    else:
        data, folds, tables, test_tables = build_tables(args)
        pickle.dump((data, folds, tables, test_tables), open(args.cache, "wb"))

    print("\n1. Способы выбора порога (вложенная OOF):")
    preds = {}
    for weights, wname in [(WEIGHTS, "вес подбирается"), ([1], "w=1")]:
        for method in ["point", "window0.03", "window0.05", "bootstrap"]:
            name = f"{wname}, {method}"
            preds[name] = nested(tables, folds, weights, method)
            report(f"  {name:28s}", tables[0], preds[name])
    for name in ["вес подбирается, window0.05", "w=1, point", "w=1, window0.05", "w=1, bootstrap"]:
        print(f"\nbootstrap: {name} минус вес подбирается, point")
        bootstrap_delta(tables[0], preds["вес подбирается, point"], preds[name])

    print("\n2. Сдвиг между train и val (w=1):")
    t = tables[1]
    is_val = (data["part"] == "val").values
    for v in VERTICALS:
        m = (t["vertical"] == v).values
        none_train = (t["target"][m & ~is_val] == "NONE").mean()
        none_val = (t["target"][m & is_val] == "NONE").mean()
        _, thr_train = tune(tables, ~is_val, v, [1], 0.05)
        _, thr_val = tune(tables, is_val, v, [1], 0.05)
        _, thr_all = tune(tables, np.ones(len(t), dtype=bool), v, [1], 0.05)
        part = t[m & is_val]
        f1_val = {name: f1(np.where(part["score"] >= x, part["cand"], "NONE"), part["target"])
                  for name, x in [("train", thr_train), ("val", thr_val), ("все", thr_all)]}
        answered = [(t["score"][m & ~is_val] >= thr_all).mean(), (t["score"][m & is_val] >= thr_all).mean(),
                    (test_tables[1]["score"][test_tables[1]["vertical"] == v] >= thr_all).mean()]
        print(f"  {v:9s} доля NONE train {none_train:.3f} val {none_val:.3f} (чатов в val {(m & is_val).sum()})")
        print(f"  {'':9s} лучший порог: по train {thr_train:.2f}, по val {thr_val:.2f}, по всем {thr_all:.2f}")
        print(f"  {'':9s} F1 на val с порогом от train {f1_val['train']:.3f}, от val {f1_val['val']:.3f}, от всех {f1_val['все']:.3f}")
        print(f"  {'':9s} доля ответов при пороге по всем: train {answered[0]:.3f}, val {answered[1]:.3f}, test {answered[2]:.3f}")


if __name__ == "__main__":
    main()
