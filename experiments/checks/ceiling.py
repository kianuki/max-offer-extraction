"""Потолок: какую F1 дало бы исправление всех модельных ошибок (Services подробно, остальные вертикали кратко).

Доли модельных ошибок взяты из ручного разбора:
- уверенные расхождения (large p > 0.9): 37 модельных из 118;
- неуверенные ошибки: 8 модельных и 4 граничных из 50.
Остальное - соглашения разметки и ошибки разметки, модель их не исправит.

Случайно исправляем такую долю ошибок итогового ансамбля в каждой группе и смотрим F1.

Запуск из корня репозитория: python experiments/checks/ceiling.py
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))  # experiments: checks, compare_pilot
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np
import pandas as pd

from utils import VERTICALS


def f1(pred, target):
    pos = target != "NONE"
    c = np.sum(pos & (pred == target))
    return 2 * c / (np.sum(pred != "NONE") + np.sum(pos))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--oof", default="artifacts/large/final_oof_ext.csv")
    parser.add_argument("--listwise-oof", default="artifacts/large/listwise_oof.csv")
    parser.add_argument("--draws", type=int, default=1000)
    args = parser.parse_args()

    oof = pd.read_csv(args.oof, dtype=str, keep_default_na=False)
    lw = pd.read_csv(args.listwise_oof, dtype={"chat_id": str})
    best = lw.sort_values("proba", ascending=False).drop_duplicates("chat_id").set_index("chat_id")
    proba = oof["chat_id"].map(best["proba"]).fillna(0.0)
    p_none = oof["chat_id"].map(best["p_none"]).fillna(1.0)
    oof["confident"] = (proba > 0.9) | (p_none > 0.9)

    base = {v: f1(oof.loc[oof["vertical"] == v, "pred"].values, oof.loc[oof["vertical"] == v, "target"].values)
            for v in VERTICALS}
    print("Сейчас: " + ", ".join(f"{v} {base[v]:.3f}" for v in VERTICALS) + f", macro {np.mean(list(base.values())):.4f}")

    d = oof[oof["vertical"] == "Services"].reset_index(drop=True)
    errors = d["pred"] != d["target"]
    print(f"Ошибок Services: {errors.sum()} (уверенных {(errors & d['confident']).sum()}, "
          f"неуверенных {(errors & ~d['confident']).sum()})")

    scenarios = {
        "только модельные": (37 / 118, 8 / 50),
        "модельные + граничные": (37 / 118, 12 / 50),
        "все ошибки, кроме соглашений": (40 / 118, 13 / 50),
    }
    rng = np.random.default_rng(0)
    for name, (r_conf, r_unc) in scenarios.items():
        scores = []
        for _ in range(args.draws):
            pred = d["pred"].values.copy()
            for mask, rate in [(errors & d["confident"], r_conf), (errors & ~d["confident"], r_unc)]:
                idx = np.flatnonzero(mask.values)
                fixed = rng.choice(idx, size=int(round(rate * len(idx))), replace=False)
                pred[fixed] = d["target"].values[fixed]
            scores.append(f1(pred, d["target"].values))
        s = np.array(scores)
        gain = (s.mean() - base["Services"]) / len(VERTICALS)
        print(f"{name:30s} Services {s.mean():.3f} [{np.percentile(s, 5):.3f}, {np.percentile(s, 95):.3f}], "
              f"macro +{100 * gain:.2f} пункта")

    # остальные вертикали: доля модельных ошибок из разбора 30 случайных ошибок (experiments/checks/error_sample.py)
    model_share = {"Goods": 8 / 30, "Transport": 10 / 30, "Realty": 7 / 30}
    print("\nОстальные вертикали, если исправить модельные ошибки:")
    for v, rate in model_share.items():
        d = oof[oof["vertical"] == v].reset_index(drop=True)
        idx = np.flatnonzero((d["pred"] != d["target"]).values)
        scores = []
        for _ in range(args.draws):
            pred = d["pred"].values.copy()
            fixed = rng.choice(idx, size=int(round(rate * len(idx))), replace=False)
            pred[fixed] = d["target"].values[fixed]
            scores.append(f1(pred, d["target"].values))
        gain = (np.mean(scores) - base[v]) / len(VERTICALS)
        print(f"   {v:10s} {base[v]:.3f} -> {np.mean(scores):.3f}, macro +{100 * gain:.2f} пункта")


if __name__ == "__main__":
    main()
