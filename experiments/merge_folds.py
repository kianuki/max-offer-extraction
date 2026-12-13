"""Склейка результатов listwise.py, посчитанных по частям (например, фолд 0 в пилоте, фолды 1-2 и 3-4 на двух GPU).

OOF: каждая часть покрывает свои фолды, их просто объединяем.
Test: каждая часть - среднее своих моделей фолдов, поэтому берём среднее с весом = числу фолдов в части.

Запуск: python experiments/merge_folds.py --parts artifacts/large_pilot artifacts/large_full/folds12 \
    artifacts/large_full/folds34 --out artifacts/large
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from utils import fold_of

KEYS = ["chat_id", "msg_index", "start", "cand"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts", nargs="+", required=True, help="папки с listwise_oof.csv и listwise_test.csv")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    oofs, tests, weights = [], [], []
    for part in args.parts:
        oof = pd.read_csv(f"{part}/listwise_oof.csv", dtype={"chat_id": str, "cand": str}, keep_default_na=False)
        n_folds = oof["chat_id"].map(fold_of).nunique()
        print(f"{part}: фолдов {n_folds}, строк OOF {len(oof)}")
        oofs.append(oof)
        tests.append(pd.read_csv(f"{part}/listwise_test.csv", dtype={"chat_id": str, "cand": str},
                                 keep_default_na=False))
        weights.append(n_folds)

    oof = pd.concat(oofs, ignore_index=True)
    assert not oof.duplicated(["chat_id", "msg_index", "start"]).any(), "части пересекаются по фолдам"
    test = tests[0][KEYS].copy()
    for col in ["proba", "p_none"]:
        test[col] = sum(w * t[col].values for w, t in zip(weights, tests)) / sum(weights)
    for t in tests[1:]:
        assert (t[KEYS].values == test[KEYS].values).all(), "кандидаты test в частях не совпадают"

    os.makedirs(args.out, exist_ok=True)
    oof.to_csv(f"{args.out}/listwise_oof.csv", index=False)
    test.to_csv(f"{args.out}/listwise_test.csv", index=False)
    print(f"сохранено в {args.out}: OOF {len(oof)} строк, test {len(test)} строк, всего фолдов {sum(weights)}")


if __name__ == "__main__":
    main()
