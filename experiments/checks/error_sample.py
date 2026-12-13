"""Случайные ошибки итогового ансамбля по вертикалям - для ручного разбора на типы
(договорённость разметки, границы фрагмента, покрытие кандидатов, ошибка модели).

Запуск из корня репозитория:
python experiments/checks/error_sample.py --verticals Goods,Transport,Realty --n 30 --out /tmp/errors.txt
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))  # experiments: checks, compare_pilot
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import pandas as pd

from checks.label_noise import short
from ranker import build_candidates
from utils import load_data


def error_type(pred, target):
    if target == "NONE":
        return "ложная цена"
    if pred == "NONE":
        return "пропуск"
    return "не то число"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--oof", default="artifacts/large/final_oof_ext.csv")
    parser.add_argument("--verticals", default="Goods,Transport,Realty")
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--out", required=True, help="файл для ручного просмотра (держите вне репозитория)")
    args = parser.parse_args()

    oof = pd.read_csv(args.oof, dtype=str, keep_default_na=False)
    data = pd.concat([load_data(f"{args.data}/train.csv"), load_data(f"{args.data}/val.csv")], ignore_index=True)
    data = data.merge(oof[["chat_id", "pred"]], on="chat_id")
    cands = build_candidates(data)
    in_cands = set(zip(cands["chat_id"], cands["cand"]))

    with open(args.out, "w") as f:
        for v in args.verticals.split(","):
            errors = data[(data["vertical"] == v) & (data["pred"] != data["target"])]
            sample = errors.sample(min(args.n, len(errors)), random_state=0)
            print(f"{v}: ошибок {len(errors)}, в выгрузку {len(sample)}")
            for i, r in enumerate(sample.itertuples()):
                covered = "-" if r.target == "NONE" else ("да" if (r.chat_id, r.target) in in_cands else "НЕТ")
                f.write(f"=== {v} #{i} {r.chat_id} | {error_type(r.pred, r.target)} | эталон: {r.target} | "
                        f"ответ: {r.pred} | эталон среди кандидатов: {covered}\n")
                for m in r.messages:
                    f.write(f"  {'Продавец' if m['side'] else 'Покупатель'}: {short(m['text'])}\n")
                f.write("\n")
    print(f"выгрузка: {args.out}")


if __name__ == "__main__":
    main()
