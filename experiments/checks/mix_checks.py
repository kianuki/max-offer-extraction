"""Проверки смешивания моделей на фолде 0: модель в паре сама с собой, "обе правы - ансамбль ошибся",
шкала P(NONE), фиксированные вес и порог.
Запуск из корня репозитория: python experiments/checks/mix_checks.py
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))  # experiments: checks, compare_pilot
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np
import pandas as pd
from compare_pilot import load_scores
from final import chat_table, lr_and_presence, nested_oof, predict_with, report, tune, WEIGHTS
from utils import fold_of, load_data, f1, VERTICALS

data = pd.concat([load_data("data/train.csv"), load_data("data/val.csv")], ignore_index=True)
folds = data["chat_id"].map(fold_of).values
df = data[folds == 0].reset_index(drop=True)
halves = df["chat_id"].map(lambda c: fold_of(c, 10)).values
cands, presence = lr_and_presence(data[folds != 0], df)
paths = {"large": "artifacts/large_pilot/listwise_oof.csv",
         "seed1": "artifacts/large_pair/large_seed1/listwise_oof.csv",
         "xlmrL": "artifacts/large_pair/xlmr_large/listwise_oof.csv"}
S = {n: load_scores(cands, p) for n, p in paths.items()}

def tables_for(ce):
    c = cands.copy(); c["ce"] = ce
    return {w: chat_table(c, presence, df, w) for w in WEIGHTS}

def mean_ce(names):
    return np.mean([S[n]["proba"].values for n in names], axis=0)

def run(name, ce, weights=WEIGHTS, show=True):
    t = tables_for(ce)
    pred = nested_oof(t, halves, weights)
    if show:
        report(f"  {name:34s}", t[0], pred)
    return t, pred

print("1. large + large")
t1, p_large = run("large", mean_ce(["large"]))
t2, p_ll = run("large+large", mean_ce(["large", "large"]))
print("   разных ответов:", (p_large != p_ll).sum())

print("\n2. обе правы, ансамбль ошибся (по вертикалям)")
_, p_seed = run("seed1", mean_ce(["seed1"]))
te, p_ens = run("large+seed1", mean_ce(["large", "seed1"]))
target = df["target"].values
for v in VERTICALS:
    m = (df["vertical"] == v).values
    both = m & (p_large == target) & (p_seed == target)
    bad = both & (p_ens != target)
    print(f"   {v:9s} обе верны {both.sum():4d}, ансамбль ошибся {bad.sum():3d}, из них ответил NONE {(bad & (p_ens == 'NONE')).sum()}")
    # тот же вопрос без порога: лучший кандидат
    c_l = tables_for(mean_ce(["large"]))[1]["cand"].values
    c_s = tables_for(mean_ce(["seed1"]))[1]["cand"].values
    c_e = te[1]["cand"].values
    pos = m & (target != "NONE")
    print(f"   {'':9s} без порога: обе выбрали верный {(pos & (c_l == target) & (c_s == target)).sum()}, ансамбль нет {(pos & (c_l == target) & (c_s == target) & (c_e != target)).sum()}")

print("\n   подобранные параметры (вес ce, порог) на каждой половине, Realty и Services:")
for name, names in [("large", ["large"]), ("seed1", ["seed1"]), ("large+seed1", ["large", "seed1"])]:
    t = tables_for(mean_ce(names))
    print("   ", name, [(v, [tune(t, halves != k, v, WEIGHTS) for k in (0, 5)]) for v in ["Realty", "Services"]])

print("\n3. шкала: P(NONE) и вероятность лучшего кандидата")
for n in S:
    pn = S[n].groupby(cands["chat_id"].values)["p_none"].first()
    best = S[n].groupby(cands["chat_id"].values)["proba"].max()
    print(f"   {n:6s} P(NONE) среднее {pn.mean():.3f}, квантили {np.round(pn.quantile([.1,.25,.5,.75,.9]).values, 3)}; лучший кандидат среднее {best.mean():.3f}")

print("\n4. фиксированные параметры")
def fixed(name, ce, w, t):
    tb = tables_for(ce)[w]
    pred = np.where(tb["score"] >= t, tb["cand"], "NONE")
    report(f"  {name:34s}", tb, pred)
    return pred
for name, names in [("large", ["large"]), ("seed1", ["seed1"]), ("xlmrL", ["xlmrL"]),
                    ("large+seed1", ["large", "seed1"]), ("large+xlmrL", ["large", "xlmrL"])]:
    fixed(name + " w=1 t=0.5", mean_ce(names), 1, 0.5)
print()
for name, names in [("large", ["large"]), ("seed1", ["seed1"]), ("large+seed1", ["large", "seed1"]), ("large+xlmrL", ["large", "xlmrL"])]:
    run(name + " w=1, порог подбирается", mean_ce(names), weights=[1])
