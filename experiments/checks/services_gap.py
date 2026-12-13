"""Почему Services ниже Goods: арифметика редкого класса и типы ошибок.

1. Контрфактическая F1: перевзвешиваем NONE-чаты вертикали так, чтобы доля позитивов стала как в другой вертикали.
   F1 = 2C / (P + T): число верных C и позитивов T не меняются, а ложные цены на NONE-чатах масштабируются.
2. Типы ошибок на 100 позитивов: ложная цена, пропуск, не то число.
3. Выгрузка неуверенных ошибок Services (не вошедших в ручной разбор уверенных) для просмотра глазами.

Запуск из корня репозитория: python experiments/checks/services_gap.py --out /tmp/uncertain.txt
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))  # experiments: checks, compare_pilot
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np
import pandas as pd

from checks.label_noise import short
from utils import VERTICALS, load_data


def counts(pred, target):
    pos = target != "NONE"
    return {
        "C": np.sum(pos & (pred == target)),
        "T": np.sum(pos),
        "P_pos": np.sum(pos & (pred != "NONE")),
        "P_none": np.sum(~pos & (pred != "NONE")),
        "N": np.sum(~pos),
    }


def f1_with_share(c, share):
    """F1, если бы доля позитивов была share: NONE-чатов становится T * (1 - share) / share."""
    weight = c["T"] * (1 - share) / share / c["N"]
    return 2 * c["C"] / (c["P_pos"] + weight * c["P_none"] + c["T"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--oof", default="artifacts/large/final_oof_ext.csv")
    parser.add_argument("--listwise-oof", default="artifacts/large/listwise_oof.csv")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--out", required=True, help="файл для ручного просмотра (держите вне репозитория)")
    args = parser.parse_args()

    oof = pd.read_csv(args.oof, dtype=str, keep_default_na=False)
    share = {v: (oof.loc[oof["vertical"] == v, "target"] != "NONE").mean() for v in VERTICALS}
    c = {v: counts(oof.loc[oof["vertical"] == v, "pred"].values, oof.loc[oof["vertical"] == v, "target"].values)
         for v in VERTICALS}

    print("1. F1 при другой доле позитивов (строка - вертикаль, столбец - чья доля позитивов)")
    print("   " + " " * 10 + "".join(f"{v:>11s}" for v in VERTICALS))
    print("   " + " " * 10 + "".join(f"{share[v]:11.3f}" for v in VERTICALS))
    for v in VERTICALS:
        print(f"   {v:10s}" + "".join(f"{f1_with_share(c[v], share[u]):11.3f}" for u in VERTICALS))

    print("\n2. Ошибки на 100 позитивов и доля ложных цен среди NONE-чатов")
    for v in VERTICALS:
        d = oof[oof["vertical"] == v]
        pos = d["target"] != "NONE"
        missed = (pos & (d["pred"] == "NONE")).sum()
        wrong = (pos & (d["pred"] != "NONE") & (d["pred"] != d["target"])).sum()
        false_price = c[v]["P_none"]
        print(f"   {v:10s} позитивов {pos.sum():5d}: пропуск {100 * missed / pos.sum():5.1f}, не то число "
              f"{100 * wrong / pos.sum():5.1f}, ложная цена {100 * false_price / pos.sum():5.1f} "
              f"(это {false_price / (~pos).sum():.3f} от NONE-чатов)")

    # неуверенные ошибки: модель не была уверена (иначе чат был в ручном разборе уверенных расхождений)
    data = pd.concat([load_data(f"{args.data}/train.csv"), load_data(f"{args.data}/val.csv")], ignore_index=True)
    data = data.merge(oof[["chat_id", "pred"]], on="chat_id")
    lw = pd.read_csv(args.listwise_oof, dtype={"chat_id": str})
    best = lw.sort_values("proba", ascending=False).drop_duplicates("chat_id").set_index("chat_id")
    data["proba"] = data["chat_id"].map(best["proba"]).fillna(0.0)
    data["p_none"] = data["chat_id"].map(best["p_none"]).fillna(1.0)
    confident = (data["proba"] > 0.9) | (data["p_none"] > 0.9)
    errors = data[(data["vertical"] == "Services") & (data["pred"] != data["target"]) & ~confident]
    print(f"\n3. Неуверенных ошибок в Services: {len(errors)}, в выгрузку {min(args.n, len(errors))}")
    sample = errors.sample(min(args.n, len(errors)), random_state=0)
    with open(args.out, "w") as f:
        for _, r in sample.iterrows():
            f.write(f"=== {r['chat_id']} | эталон: {r['target']} | ответ: {r['pred']} "
                    f"(large p={r['proba']:.2f}, p_none={r['p_none']:.2f})\n")
            for m in r["messages"]:
                f.write(f"  {'Продавец' if m['side'] else 'Покупатель'}: {short(m['text'])}\n")
            f.write("\n")
    print(f"   выгрузка: {args.out}")


if __name__ == "__main__":
    main()
