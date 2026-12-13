""""Продажные" чаты (клиент сам продаёт: выкуп авто, техники) и скрытые закономерности в разметке.

1. F1 по OOF на всех чатах вертикали и без "продажных" - сколько они стоят модели.
2. Группируются ли метки сериями по chat_id или по порядку строк в CSV (разные разметчики/партии):
   доля совпадений меток у соседей против случайных перестановок.

Запуск из корня репозитория: python experiments/checks/sale_chats.py --oof artifacts/large/final_oof.csv
"""
import argparse
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))  # experiments: checks, compare_pilot
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np
import pandas as pd

from utils import VERTICALS, buyer_texts, f1, load_data

SELL = re.compile(r"продам|продаю|продать|отдам|сдать|выкуп|за сколько (?:возьм|забер|купит|выкуп)|"
                  r"сколько (?:дадите|предложите)|(?:вы )?покупаете|интересует ли|интересно\?|рассмотрите\?", re.I)
LISTING = re.compile(r"актуальн|в объявлении|у вас (?:в|на) (?:объявлении|профиле)|(?:стоит|стоимость)\s*\?", re.I)

# чаты с перевёрнутыми ролями из ручного разбора 118 уверенных расхождений в Services
MANUAL_NONE = """51068120734 68430364887 87538317833 96176999337 38874635707 11559357002 99833693287 82521528653
40427586308 64790810796 95926452436 87854177137 91986837093 95274458383 37339500136 88510923549 66436736979
74834814543 13719327512 27695875868 18392520769 41003232509 84326094608 50644160756 50216939274 94598389792
27319964664 53248158584 22149441019""".split()
MANUAL_PRICE = """95480801984 27085427832 12726295204 67844168765 92559308785 73643360844 35910024549 19784416978
31762811337 32705958393 82528197301 57591497643 97725836961 32648497242 13029282738 38233308471 44372031649
17827132754 82902490741 57621032414 84288018506 63226664490 14302330874 39396875610 15469800712
90461502153""".split()


def neighbour_test(labels, n=10000):
    """Доля совпадений соседних меток и p-value против случайных перестановок."""
    labels = np.asarray(labels)
    observed = np.mean(labels[1:] == labels[:-1])
    rng = np.random.default_rng(0)
    shuffled = [np.mean(p[1:] == p[:-1]) for p in (rng.permutation(labels) for _ in range(n))]
    return observed, np.mean(shuffled), np.mean(np.array(shuffled) >= observed)


def residual_test(residual, n=2000):
    """Корреляция остатков у соседей (лаг 1) против перестановок."""
    r = np.asarray(residual) - np.mean(residual)
    observed = np.mean(r[1:] * r[:-1]) / np.var(r)
    rng = np.random.default_rng(0)
    shuffled = []
    for _ in range(n):
        p = rng.permutation(r)
        shuffled.append(np.mean(p[1:] * p[:-1]) / np.var(p))
    return observed, np.mean(np.array(shuffled) >= observed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--oof", default="artifacts/large/final_oof.csv")
    parser.add_argument("--listwise-oof", default="artifacts/large/listwise_oof.csv")
    args = parser.parse_args()

    train = load_data(f"{args.data}/train.csv").assign(part="train")
    val = load_data(f"{args.data}/val.csv").assign(part="val")
    train["row"] = np.arange(len(train))
    val["row"] = np.arange(len(val))
    data = pd.concat([train, val], ignore_index=True)
    buyer = data["messages"].apply(lambda m: " ".join(buyer_texts(m)))
    data["sell"] = buyer.str.contains(SELL)
    data["listing"] = buyer.str.contains(LISTING)
    oof = pd.read_csv(args.oof, dtype=str, keep_default_na=False).set_index("chat_id")
    data["pred"] = data["chat_id"].map(oof["pred"])
    cands = pd.read_csv(args.listwise_oof, dtype={"chat_id": str})
    p_price = 1 - cands.groupby("chat_id")["p_none"].first()
    data["p_price"] = data["chat_id"].map(p_price).fillna(0.0)
    data["has_cand"] = data["chat_id"].isin(p_price.index)

    print("1. F1 по вложенной OOF: все чаты / без «продажных»")
    for v in VERTICALS:
        d = data[data["vertical"] == v]
        s = d[d["sell"]]
        rest = d[~d["sell"]]
        fp = ((s["pred"] != "NONE") & (s["target"] == "NONE")).sum()
        fn = ((s["pred"] == "NONE") & (s["target"] != "NONE")).sum()
        wrong = ((s["pred"] != "NONE") & (s["target"] != "NONE") & (s["pred"] != s["target"])).sum()
        print(f"  {v:9s} {f1(d['pred'], d['target']):.3f} / {f1(rest['pred'], rest['target']):.3f}"
              f"  (продажных {len(s)}: ложная цена {fp}, пропуск {fn}, не то число {wrong})")

    print("\n2. Серии в метках (доля совпадений соседних меток: наблюдаемая, при перестановках, p-value)")
    services = data[data["vertical"] == "Services"]
    sets = {
        "ручные 55 с перевёрнутыми ролями": data[data["chat_id"].isin(MANUAL_NONE + MANUAL_PRICE)],
        "Services, продажа, есть число у клиента": services[services["sell"] & services["has_cand"]],
        "Services, цена из объявления, есть число": services[services["listing"] & services["has_cand"]],
        "все вертикали, продажа, есть число": data[data["sell"] & data["has_cand"]],
    }
    for name, d in sets.items():
        for order in ["chat_id", "row"]:
            d_sorted = d.sort_values(["part", order] if order == "row" else order)
            obs, rand, p = neighbour_test((d_sorted["target"] != "NONE").values)
            print(f"  {name:42s} по {order:7s} n={len(d):4d}: {obs:.3f} vs {rand:.3f}, p={p:.3f}")

    print("\n   остаток (есть цена - P модели) у соседей, корреляция и p-value:")
    for v in VERTICALS + ["все"]:
        d = data if v == "все" else data[data["vertical"] == v]
        for order in ["chat_id", "row"]:
            d_sorted = d.sort_values(["part", order] if order == "row" else order)
            residual = (d_sorted["target"] != "NONE").astype(float) - d_sorted["p_price"]
            corr, p = residual_test(residual.values)
            print(f"  {v:9s} по {order:7s}: {corr:+.4f}, p={p:.3f}")


if __name__ == "__main__":
    main()
