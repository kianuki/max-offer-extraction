"""F1 в Services на фолде 0 в зависимости от порога: насколько результат зависит от сида и порога.
Запуск из корня репозитория: python experiments/checks/services_thr.py
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))  # experiments: checks, compare_pilot
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np
import pandas as pd
from compare_pilot import load_scores, chat_model_tables
from final import chat_table, lr_and_presence
from utils import fold_of, load_data, f1

data = pd.concat([load_data("data/train.csv"), load_data("data/val.csv")], ignore_index=True)
folds = data["chat_id"].map(fold_of).values
df = data[folds == 0].reset_index(drop=True)
cands, presence = lr_and_presence(data[folds != 0], df)
m = (df["vertical"] == "Services").values
print("Services fold 0: чатов", m.sum(), "с ценой", (df["target"][m] != "NONE").sum())
tables = {}
for n, p in [("large", "artifacts/large_pilot/listwise_oof.csv"), ("seed1", "artifacts/large_pair/large_seed1/listwise_oof.csv"),
             ("xlmrL", "artifacts/large_pair/xlmr_large/listwise_oof.csv")]:
    c = cands.copy(); c["ce"] = load_scores(cands, p)["proba"].values
    tables[n] = chat_table(c, presence, df, 1)
tables["ext"] = chat_model_tables(df, presence, "artifacts/extractive/extractive_chat_oof_fold0.csv")[1]
thr = np.arange(0.2, 0.71, 0.05)
print("порог     " + " ".join(f"{t:5.2f}" for t in thr) + "   лучший   верный ответ первым")
for n, t in tables.items():
    part = t[m]
    s = [f1(np.where(part["score"] >= x, part["cand"], "NONE"), part["target"]) for x in thr]
    fine = np.arange(0.05, 0.95, 0.01)
    best = max(f1(np.where(part["score"] >= x, part["cand"], "NONE"), part["target"]) for x in fine)
    pos = part["target"] != "NONE"
    print(f"{n:9s} " + " ".join(f"{x:5.3f}" for x in s) + f"   {best:.3f}   {(part['cand'] == part['target'])[pos].mean():.3f}")
