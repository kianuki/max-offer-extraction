"""Две дешёвые правки для Services, проверенные вложенной OOF.

1. "Продажные" чаты (клиент сам продаёт): калибровка уверенности на них и отдельный порог для них.
2. Схема comp: фрагмент извлекающей модели вне regex-кандидатов берём, если его вероятность выше
   отдельного порога (подбирается вложенно), а не только если она выше уверенности large.

Нужен кэш таблиц из experiments/checks/thresholds.py.
Запуск из корня репозитория: python experiments/checks/services_fixes.py
"""
import os
import pickle
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))  # experiments: checks, compare_pilot
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np
import pandas as pd

from checks.sale_chats import SELL
from final import THRESHOLDS, bootstrap_delta, load_extractive, nested_oof, report, scheme_tables, tune
from utils import VERTICALS, buyer_texts, f1

WINDOW = 0.05
EXT_THRESHOLDS = [0.3, 0.5, 0.7, 0.9]


def smoothed_best(scores):
    k = int(round(WINDOW / 0.01))
    smooth = [np.mean(scores[max(0, i - k):i + k + 1]) for i in range(len(scores))]
    i = int(np.argmax(smooth))
    return THRESHOLDS[i]


def nested_with_sale(tables, folds, keys, sale):
    """Как nested_oof, но в каждой вертикали "продажные" чаты получают свой порог.
    Сначала обычные схема и порог, затем при них подбираем порог для продажных чатов."""
    pred = np.array(["NONE"] * len(folds), dtype=object)
    for k in sorted(set(folds)):
        fit = folds != k
        for v in VERTICALS:
            w, t = tune(tables, fit, v, keys, WINDOW)
            table = tables[w]
            rows = fit & (table["vertical"] == v).values
            part, part_sale = table[rows], sale[rows]
            scores = []
            for t_sale in THRESHOLDS:
                thr = np.where(part_sale, t_sale, t)
                scores.append(f1(np.where(part["score"] >= thr, part["cand"], "NONE"), part["target"]))
            t_sale = smoothed_best(scores)
            test_rows = (folds == k) & (table["vertical"] == v).values
            thr = np.where(sale[test_rows], t_sale, t)
            pred[test_rows] = np.where(table["score"][test_rows] >= thr, table["cand"][test_rows], "NONE")
    return pred


def main():
    data, folds, tables, _ = pickle.load(open("artifacts/checks_tables.pkl", "rb"))
    cands = pd.read_csv("artifacts/large/listwise_oof.csv", dtype={"chat_id": str, "cand": str},
                        keep_default_na=False)
    ext = load_extractive([f"artifacts/extractive_full/extractive_chat_oof_fold{k}.csv" for k in range(5)], data, 1)
    sale = data["messages"].apply(lambda m: " ".join(buyer_texts(m))).str.contains(SELL).values

    base = scheme_tables(tables[1], cands, ext)
    keys = list(base)
    preds = {"итог": nested_oof(base, folds, keys, WINDOW)}
    report(f"  {'итог (как в final.py)':36s}", data, preds["итог"])

    print("\n1. Калибровка схемы comp: доля верных ответов по корзинам уверенности")
    comp = base["comp"]
    correct = (comp["cand"] == comp["target"]).values & (comp["target"] != "NONE").values
    bins = [0, 0.2, 0.4, 0.6, 0.8, 1.01]
    for v in ["Services", "всё"]:
        m = np.ones(len(comp), dtype=bool) if v == "всё" else (comp["vertical"] == v).values
        for name, mask in [("продажные", m & sale), ("остальные", m & ~sale)]:
            cells = []
            for lo, hi in zip(bins[:-1], bins[1:]):
                b = mask & (comp["score"].values >= lo) & (comp["score"].values < hi)
                cells.append(f"{lo:.1f}-{min(hi, 1):.1f}: {correct[b].mean() if b.sum() else float('nan'):.2f} (n={b.sum()})")
            print(f"  {v:8s} {name:9s} " + "  ".join(cells))

    preds["порог для продажных"] = nested_with_sale(base, folds, keys, sale)
    report(f"  {'+ отдельный порог для продажных':36s}", data, preds["порог для продажных"])

    print("\n2. Порог для фрагментов ext вне кандидатов в схеме comp")
    variants = dict(base)
    for tau in EXT_THRESHOLDS:
        variants[f"comp@{tau}"] = scheme_tables(tables[1], cands, ext, ext_threshold=tau)["comp"]
    preds["comp с порогом ext"] = nested_oof(variants, folds, list(variants), WINDOW)
    report(f"  {'+ порог ext вне кандидатов':36s}", data, preds["comp с порогом ext"])
    chosen = {v: tune(variants, np.ones(len(data), dtype=bool), v, list(variants), WINDOW) for v in VERTICALS}
    print("  схема и порог на всех OOF:", {v: (w, round(t, 2)) for v, (w, t) in chosen.items()})

    for name in ["порог для продажных", "comp с порогом ext"]:
        print(f"\nbootstrap: {name} минус итог")
        bootstrap_delta(data, preds["итог"], preds[name])


if __name__ == "__main__":
    main()
