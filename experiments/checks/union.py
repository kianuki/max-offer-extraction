"""Извлекающая модель на полной вложенной OOF и выбор схемы по вертикалям.

Схемы: large (кросс-энкодер, w=1), ext (свой ответ извлекающей модели), comp (P(цена) - среднее двух моделей,
выбор фрагмента - large, фрагмент вне regex-кандидатов - от ext). Для каждой вертикали вложенно выбираются схема и порог.
Нужен кэш таблиц из experiments/checks/thresholds.py.

Запуск из корня репозитория: python experiments/checks/union.py
"""
import os
import pickle
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))  # experiments: checks, compare_pilot
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np
import pandas as pd

from final import bootstrap_delta, nested_oof, report
from utils import VERTICALS

data, folds, tables, _ = pickle.load(open("artifacts/checks_tables.pkl", "rb"))
large = tables[1]
presence = (2 * large["score"] - large["proba"]).values

ext = pd.concat([pd.read_csv(f"artifacts/extractive_full/extractive_chat_oof_fold{k}.csv", dtype={"chat_id": str},
                             keep_default_na=False) for k in range(5)]).set_index("chat_id").loc[data["chat_id"]]
cands = pd.read_csv("artifacts/large/listwise_oof.csv", dtype={"chat_id": str, "cand": str}, keep_default_na=False)
p_none_large = data["chat_id"].map(cands.groupby("chat_id")["p_none"].first()).fillna(1.0).values
cand_texts = cands.groupby("chat_id")["cand"].agg(set)


def with_score(table, proba, own):
    t = table.copy()
    t["proba"] = proba
    t["score"] = proba if own else (proba + presence) / 2
    return t


ext_table = large[["chat_id", "vertical", "target"]].assign(cand=ext["span"].values)
ext_proba = ext["proba"].values
comp_table = large.copy()
price = ((1 - ext["p_none"].values) + (1 - p_none_large)) / 2
comp_proba = price * large["proba"].values / np.clip(1 - p_none_large, 1e-6, None)
comp_proba = np.where(large["cand"].values == "NONE", 0.0, comp_proba)
outside = np.array([s != "NONE" and s not in cand_texts.get(c, set()) for c, s in zip(data["chat_id"], ext["span"])])
use_ext = outside & (ext_proba > comp_proba)
comp_table["cand"] = np.where(use_ext, ext["span"].values, comp_table["cand"].values)
comp_proba = np.where(use_ext, ext_proba, comp_proba)
print("comp: ответов ext вне regex-кандидатов", use_ext.sum())

schemes = {
    "large": with_score(large, large["proba"].values, own=False),
    "ext": with_score(ext_table, ext_proba, own=True),
    "ext+presence": with_score(ext_table, ext_proba, own=False),
    "comp": with_score(comp_table, comp_proba, own=True),
    "comp+presence": with_score(comp_table, comp_proba, own=False),
}
preds = {}
for name in schemes:
    preds[name] = nested_oof(schemes, folds, [name], window=0.05)
    report(f"  {name:28s}", large, preds[name])
preds["выбор по вертикали"] = nested_oof(schemes, folds, list(schemes), window=0.05)
report(f"  {'выбор по вертикали':28s}", large, preds["выбор по вертикали"])
for name in ["ext", "comp", "выбор по вертикали"]:
    print(f"\nbootstrap: {name} минус large")
    bootstrap_delta(large, preds["large"], preds[name])

# сколько из 37 ошибок "модель неправа" (ручной разбор Services) исправляет каждая схема
MODEL_WRONG = """40747651560 79881867374 32340839846 31940339625 12855676988 77173873031 78861959884 42505954636
65322135249 79663453464 99760262884 82653340794 97248517311 62313092055 60714174831 51495356054 85869887852
84090613355 57776291892 73480668922 69511760263 91513105210 92471244582 35722417426 42792034225 71779599054
37359194857 70052075593 69447731025 38523344349 23454532858 67578227162 37378449464 26080406359 80528126113
31454737479 93508733082""".split()
rows = data["chat_id"].isin(MODEL_WRONG).values
print(f"\nчаты «модель неправа» из ручного разбора: {rows.sum()}")
for name, pred in preds.items():
    print(f"  {name:28s} верно {np.sum(pred[rows] == data['target'].values[rows])}")
