"""Сравнение новых моделей с ансамблем кросс-энкодеров на фолде 0 (пилот перед полным прогоном).

Порог и вес подбираем на одной половине фолда 0 и проверяем на другой (и наоборот),
поэтому все модели сравниваются честно и одинаково.

Запуск: python experiments/compare_pilot.py --data data --new llm=artifacts/llm_pilot/full/llm_oof_fold0.csv \
    large=artifacts/large_pilot/listwise_oof.csv
Модель, которая сама возвращает ответ для чата (extractive.py): --chat ext=artifacts/.../extractive_chat_oof_fold0.csv
"""
import argparse
import os
import sys

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from final import WEIGHTS, bootstrap_delta, chat_table, lr_and_presence, nested_oof, report
from utils import fold_of, load_data

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BASE = {"rubert": "artifacts/listwise_oof.csv", "xlmr": "artifacts/xlmr/listwise_oof.csv"}
KEYS = ["chat_id", "msg_index", "start"]


def load_scores(cands, path):
    scores = pd.read_csv(path, dtype={"chat_id": str})[KEYS + ["proba", "p_none"]]
    return cands[KEYS].merge(scores, on=KEYS, how="left")


def p_price(cands, scores, df):
    """P(цена есть) = 1 - p_none для каждого чата с кандидатами."""
    p = (1 - scores["p_none"]).groupby(cands["chat_id"].values).mean()
    has_price = df.set_index("chat_id")["target"].loc[p.index] != "NONE"
    vertical = df.set_index("chat_id")["vertical"].loc[p.index]
    return p, has_price, vertical


def answer_ap(df, answer, proba):
    """AP по корректности ответа: насколько уверенность модели отделяет верные ответы от неверных."""
    correct = (answer == df["target"].values) & (df["target"].values != "NONE")
    return average_precision_score(correct, proba)


def chat_model_tables(df, presence, path):
    """Ответ модели на уровне чата. Ключ 0 - своя уверенность, ключ 1 - пополам с моделью "есть ли цена"."""
    chat = pd.read_csv(path, dtype={"chat_id": str}, keep_default_na=False).set_index("chat_id").loc[df["chat_id"]]
    table = df[["chat_id", "vertical", "target"]].copy()
    table["cand"] = chat["span"].values
    table["proba"] = chat["proba"].values
    tables = {}
    for w in [0, 1]:
        t = table.copy()
        t["score"] = t["proba"] if w == 0 else (t["proba"] + presence.loc[t["chat_id"]].values) / 2
        tables[w] = t
    return tables


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--new", nargs="+", default=[], help="имя=путь к oof-файлу фолда 0 (формат кандидатов)")
    parser.add_argument("--chat", nargs="+", default=[], help="имя=путь к ответам на уровне чата")
    parser.add_argument("--ensemble", nargs="+", default=[], help="например large+seed1; сравнивается с первой моделью")
    parser.add_argument("--plot", default="artifacts/pilot_calibration.png")
    args = parser.parse_args()

    data = pd.concat([load_data(f"{args.data}/train.csv"), load_data(f"{args.data}/val.csv")], ignore_index=True)
    folds = data["chat_id"].map(fold_of).values
    df = data[folds == 0].reset_index(drop=True)
    halves = df["chat_id"].map(lambda c: fold_of(c, 10)).values  # 0 или 5 - две половины фолда 0
    cands, presence = lr_and_presence(data[folds != 0], df)

    models = dict(BASE)
    models.update(dict(x.split("=") for x in args.new))
    scores = {name: load_scores(cands, path) for name, path in models.items()}
    for name, s in scores.items():
        print(f"{name}: нет оценки у {s['proba'].isna().sum()} из {len(s)} кандидатов")

    configs = {"rubert+xlmr": ["rubert", "xlmr"]}
    for name in dict(x.split("=") for x in args.new):
        configs[name] = [name]
        configs[f"rubert+xlmr+{name}"] = ["rubert", "xlmr", name]
    if len(args.new) > 1:
        configs["all"] = list(models)
    for name in args.ensemble:
        configs[name] = name.split("+")

    preds = {}
    print("\nF1 (порог и вес подобраны на другой половине фолда 0):")
    for config, names in configs.items():
        c = cands.copy()
        c["ce"] = np.nan_to_num(np.nanmean([scores[n]["proba"].values for n in names], axis=0))
        tables = {w: chat_table(c, presence, df, w) for w in WEIGHTS}
        preds[config] = nested_oof(tables, halves, WEIGHTS)
        report(f"  {config:28s}", tables[0], preds[config])

        services = c[c["vertical"] == "Services"]
        best = services.sort_values("ce", ascending=False).drop_duplicates("chat_id").set_index("chat_id")
        target = df.set_index("chat_id")["target"].loc[best.index]
        reachable = [t in set(services.loc[services["chat_id"] == cid, "cand"]) for cid, t in target.items()]
        hit = (best["cand"] == target)[reachable].mean()
        print(f"  {'':28s} Services: выбор верного кандидата {hit:.3f} (где он есть среди кандидатов)")
        print(f"  {'':28s} AP по корректности ответа: {answer_ap(df, tables[1]['cand'].values, tables[1]['proba'].values):.3f}")

    for name, path in (x.split("=") for x in args.chat):
        tables = chat_model_tables(df, presence, path)
        preds[name] = nested_oof(tables, halves, [0, 1])
        report(f"  {name + ' (свой ответ)':28s}", tables[0], preds[name])
        print(f"  {'':28s} AP по корректности ответа: {answer_ap(df, tables[0]['cand'].values, tables[0]['proba'].values):.3f}")
        pos = (df["target"] != "NONE").values
        print(f"  {'':28s} верный фрагмент первым среди чатов с ценой: "
              + "  ".join(f"{v} {(tables[0]['cand'] == df['target'])[pos & (df['vertical'] == v).values].mean():.3f}"
                          for v in ["Goods", "Realty", "Services", "Transport"]))
    table = chat_table(cands.assign(ce=0.0), presence, df, 0)
    for name in dict(x.split("=") for x in args.chat):
        for base in ["rubert+xlmr"] + [n for n in configs if n in models and n not in BASE]:
            print(f"\nbootstrap: {name} минус {base}")
            bootstrap_delta(table, preds[base], preds[name])

    for name in configs:
        if name.count("+") == 2:
            print(f"\nbootstrap: {name} минус rubert+xlmr")
            bootstrap_delta(table, preds["rubert+xlmr"], preds[name])

    for name in args.ensemble:
        first = name.split("+")[0]
        print(f"\nbootstrap: {name} минус {first}")
        bootstrap_delta(table, preds[first], preds[name])

    print("\nAP для P(цена есть) в Services и калибровка (по всем вертикалям):")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--")
    bins = np.linspace(0, 1, 11)
    for name, s in scores.items():
        p, has_price, vertical = p_price(cands, s, df)
        ok = p.notna()
        ap = average_precision_score(has_price[ok & (vertical == "Services")], p[ok & (vertical == "Services")])
        print(f"  {name:8s} AP Services {ap:.3f}")
        bin_id = np.digitize(p[ok], bins[1:-1])
        calib = pd.DataFrame({"p": p[ok].values, "y": has_price[ok].values, "bin": bin_id}).groupby("bin").mean()
        print("           " + "  ".join(f"{r.p:.2f}->{r.y:.2f}" for r in calib.itertuples()))
        ax.plot(calib["p"], calib["y"], marker="o", label=name)
    ax.set_xlabel("предсказанная P(цена есть)")
    ax.set_ylabel("доля чатов с ценой")
    ax.legend()
    fig.savefig(args.plot, dpi=100, bbox_inches="tight")
    print(f"график калибровки: {args.plot}")


if __name__ == "__main__":
    main()
