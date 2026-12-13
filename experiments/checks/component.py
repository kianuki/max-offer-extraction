"""Ансамбль по компонентам на фолде 0: P(цена есть) от одной модели, выбор фрагмента от другой,
фрагменты вне regex-кандидатов - от извлекающей модели.
Запуск из корня репозитория: python experiments/checks/component.py
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))  # experiments: checks, compare_pilot
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np
import pandas as pd
from compare_pilot import load_scores, chat_model_tables
from final import chat_table, lr_and_presence, nested_oof, report, bootstrap_delta, WEIGHTS
from utils import fold_of, load_data, VERTICALS

data = pd.concat([load_data("data/train.csv"), load_data("data/val.csv")], ignore_index=True)
folds = data["chat_id"].map(fold_of).values
df = data[folds == 0].reset_index(drop=True)
halves = df["chat_id"].map(lambda c: fold_of(c, 10)).values
cands, presence = lr_and_presence(data[folds != 0], df)
L = load_scores(cands, "artifacts/large_pilot/listwise_oof.csv")
E = load_scores(cands, "artifacts/extractive/extractive_oof_fold0.csv")
chat = pd.read_csv("artifacts/extractive/extractive_chat_oof_fold0.csv", dtype={"chat_id": str},
                   keep_default_na=False).set_index("chat_id").loc[df["chat_id"]]

def tables_for(ce):
    c = cands.copy(); c["ce"] = ce
    return {w: chat_table(c, presence, df, w) for w in WEIGHTS}

preds = {}
def run(name, tables, weights):
    preds[name] = nested_oof(tables, halves, weights)
    report(f"  {name:40s}", tables[weights[0]], preds[name])

run("large (вес подбирается)", tables_for(L["proba"].values), WEIGHTS)
run("large (w=1)", tables_for(L["proba"].values), [1])
run("large+ext по кандидатам (w=1)", tables_for((L["proba"].values + E["proba"].values) / 2), [1])
ext_tables = chat_model_tables(df, presence, "artifacts/extractive/extractive_chat_oof_fold0.csv")
run("ext свой ответ", ext_tables, [0, 1])

# P(ответ=c) = P_ext(цена есть) * P_large(c | цена есть); вне regex-кандидатов - ответ ext целиком
c = cands[["chat_id", "cand"]].copy()
p_price_ext = 1 - chat.loc[c["chat_id"], "p_none"].values
p_cond_large = L["proba"].values / np.clip(1 - L["p_none"].values, 1e-6, None)
for name, price in [("P_ext(цена)", p_price_ext), ("среднее P(цена) ext и large", (p_price_ext + 1 - L["p_none"].values) / 2)]:
    c["score"] = price * p_cond_large
    best = c.sort_values("score", ascending=False).drop_duplicates("chat_id").set_index("chat_id")
    table = df[["chat_id", "vertical", "target"]].copy()
    table["cand"] = table["chat_id"].map(best["cand"]).fillna("NONE")
    table["proba"] = table["chat_id"].map(best["score"]).fillna(0.0)
    # фрагмент ext, которого нет среди regex-кандидатов
    cand_texts = cands.groupby("chat_id")["cand"].agg(set)
    outside = np.array([s != "NONE" and s not in cand_texts.get(cid, set()) for cid, s in zip(df["chat_id"], chat["span"])])
    use_ext = outside & (chat["proba"].values > table["proba"].values)
    table.loc[use_ext, "cand"] = chat["span"].values[use_ext]
    table.loc[use_ext, "proba"] = chat["proba"].values[use_ext]
    tables = {}
    for w in [0, 1]:
        t = table.copy()
        t["score"] = t["proba"] if w == 0 else (t["proba"] + presence.loc[t["chat_id"]].values) / 2
        tables[w] = t
    run(f"по компонентам, {name}", tables, [0, 1])
    print(f"  {'':40s} ответов вне кандидатов: {use_ext.sum()}")

table0 = ext_tables[0]
for a, b in [("large (вес подбирается)", "по компонентам, P_ext(цена)"),
             ("ext свой ответ", "по компонентам, P_ext(цена)"),
             ("large (вес подбирается)", "по компонентам, среднее P(цена) ext и large")]:
    print(f"\nbootstrap: {b} минус {a}")
    bootstrap_delta(table0, preds[a], preds[b])
