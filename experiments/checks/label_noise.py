"""Поиск подозрительных меток (идея confident learning): чаты, где OOF-модель уверенно расходится с эталоном.

Группы:
  price_vs_none - эталон NONE, а модель уверена в каком-то кандидате (proba > порога);
  none_vs_price - эталон - цена, а модель уверена, что цены нет (p_none > порога);
  other_price   - эталон - цена, а модель уверенно выбрала другое число.
Печатает размеры групп по вертикалям и сохраняет чаты выбранной вертикали для ручного просмотра.

Запуск из корня репозитория:
    python experiments/checks/label_noise.py --oof artifacts/large/listwise_oof.csv --out /tmp/review.txt
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))  # experiments: checks, compare_pilot
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np
import pandas as pd

from utils import VERTICALS, load_data


def digits(text):
    return "".join(ch for ch in text if ch.isdigit())


def short(text, head=300, tail=150):
    return text if len(text) <= head + tail + 20 else text[:head] + " … " + text[-tail:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--oof", default="artifacts/large/listwise_oof.csv")
    parser.add_argument("--conf", type=float, default=0.9)
    parser.add_argument("--vertical", default="Services")
    parser.add_argument("--out", required=True, help="файл для ручного просмотра (держите вне репозитория)")
    args = parser.parse_args()

    data = pd.concat([load_data(f"{args.data}/train.csv").assign(part="train"),
                      load_data(f"{args.data}/val.csv").assign(part="val")], ignore_index=True)
    oof = pd.read_csv(args.oof, dtype={"chat_id": str, "cand": str}, keep_default_na=False)
    best = oof.sort_values("proba", ascending=False).drop_duplicates("chat_id").set_index("chat_id")
    df = data.set_index("chat_id")
    df["best"] = best["cand"]
    df["proba"] = best["proba"]
    df["p_none"] = best["p_none"]
    df = df[df["best"].notna()]  # без кандидатов модель не может уверенно спорить

    gold_none = df["target"] == "NONE"
    groups = {
        "price_vs_none": gold_none & (df["proba"] > args.conf),
        "none_vs_price": ~gold_none & (df["p_none"] > args.conf),
        "other_price": ~gold_none & (df["proba"] > args.conf)
                       & (df["best"].map(digits) != df["target"].map(digits)),
    }
    print(f"чатов с кандидатами: {len(df)}; уверенность > {args.conf}")
    for v in VERTICALS:
        m = df["vertical"] == v
        print(f"  {v:9s} чатов {m.sum():5d}  " + "  ".join(f"{g} {(mask & m).sum():4d}" for g, mask in groups.items()))

    with open(args.out, "w") as f:
        for g, mask in groups.items():
            part = df[mask & (df["vertical"] == args.vertical)]
            for cid, r in part.iterrows():
                f.write(f"=== {g} | {cid} | {r['part']} | эталон: {r['target']} | модель: {r['best']} "
                        f"(p={r['proba']:.2f}, p_none={r['p_none']:.2f})\n")
                for m in r["messages"]:
                    who = "Продавец" if m["side"] else "Покупатель"
                    f.write(f"  {who}: {short(m['text'])}\n")
                f.write("\n")
    print(f"чаты {args.vertical} для просмотра: {args.out}")


if __name__ == "__main__":
    main()
