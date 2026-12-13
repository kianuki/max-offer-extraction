"""Мягкие метки учителя для дистилляции: распределение по текстам фрагментов и NONE для каждого чата.

Учитель - ruRoberta-large (ранжирует regex-кандидатов) и извлекающая модель (любые фрагменты), сведённые
в распределение по тем же схемам, что и final.py (comp или ext, схема выбирается по вертикали).
Модель, которая не видела фрагмент (large не видит фрагменты вне regex-кандидатов), в нём не участвует.
Распределение нормируем, чтобы с NONE сумма была 1. У P_large вероятности одинаковых текстов складываются.

Для train+val берём OOF-предсказания (учитель эти чаты не видел), для test - среднее фолдов.
Скрипт печатает качество самого учителя: вложенный подбор порогов по вертикалям, как в final.py.

Запуск: python src/teacher.py --out artifacts/teacher
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from final import bootstrap_delta, nested_oof, report, tune
from utils import VERTICALS, fold_of, load_data


def large_by_text(path):
    lw = pd.read_csv(path, dtype={"chat_id": str}, keep_default_na=False)
    probas = lw.groupby(["chat_id", "cand"])["proba"].sum()
    return probas, lw.groupby("chat_id")["p_none"].first()


def ext_by_text(cand_files, chat_files):
    """P_ext по тексту: для regex-кандидатов из файла кандидатов, плюс лучший фрагмент модели.
    Файлы идут парами по фолдам; если чат есть в нескольких фолдах (test), вероятности усредняем."""
    parts = []
    for cand_file, chat_file in zip(sorted(cand_files), sorted(chat_files)):
        cands = pd.read_csv(cand_file, dtype={"chat_id": str}, keep_default_na=False)[["chat_id", "cand", "proba"]]
        best = pd.read_csv(chat_file, dtype={"chat_id": str}, keep_default_na=False)
        best = best[best["span"] != "NONE"].rename(columns={"span": "cand"})[["chat_id", "cand", "proba"]]
        # у всех вхождений одного текста одна вероятность (модель уже сложила их): берём один раз
        parts.append(pd.concat([cands, best]).drop_duplicates(["chat_id", "cand"]))
    chats = pd.concat([pd.read_csv(f, dtype={"chat_id": str}, keep_default_na=False) for f in chat_files])
    n_models = chats.groupby("chat_id").size()
    both = pd.concat(parts)
    probas = both.groupby(["chat_id", "cand"])["proba"].sum()
    probas = probas / n_models.reindex(probas.index.get_level_values("chat_id")).values
    return probas, chats.groupby("chat_id")["p_none"].mean()


def scheme_distribution(scheme, lp, ep, none_large, none_ext):
    """Распределение по текстам и NONE для одного чата в одной из схем (как в final.py):
    mix  - среднее двух моделей; фрагмент, которого одна модель не видела, берём у другой;
    comp - P(цена) = среднее двух моделей, текст среди кандидатов по large: P(цена) * P_large(текст | цена),
           фрагмент вне кандидатов - с вероятностью извлекающей модели;
    ext  - распределение самой извлекающей модели."""
    dist = {}
    if scheme == "mix":
        for text in set(lp) | set(ep):
            if text in lp and text in ep:
                dist[text] = (lp[text] + ep[text]) / 2
            else:
                dist[text] = lp.get(text, ep.get(text))
        dist["NONE"] = (none_large + none_ext) / 2
    elif scheme == "comp":
        price = ((1 - none_large) + (1 - none_ext)) / 2
        for text, p in lp.items():
            dist[text] = price * p / max(1 - none_large, 1e-6)
        for text, p in ep.items():
            if text not in lp:  # вне regex-кандидатов: видела только извлекающая модель
                dist[text] = p
        dist["NONE"] = 1 - price
    else:
        dist = dict(ep)
        dist["NONE"] = none_ext
    total = sum(dist.values())
    return {t: p / total for t, p in dist.items()}


def build_teacher(df, large, ext, schemes):
    """schemes: вертикаль -> схема. Возвращает строки (chat_id, span, proba), сумма по чату = 1."""
    large_p, large_none = large
    ext_p, ext_none = ext
    large_dict, ext_dict = {}, {}
    for (chat_id, text), p in large_p.items():
        large_dict.setdefault(chat_id, {})[text] = p
    for (chat_id, text), p in ext_p.items():
        ext_dict.setdefault(chat_id, {})[text] = p

    rows = []
    for chat_id, vertical in zip(df["chat_id"], df["vertical"]):
        dist = scheme_distribution(schemes[vertical], large_dict.get(chat_id, {}), ext_dict.get(chat_id, {}),
                                   large_none.get(chat_id, 1.0), ext_none[chat_id])  # без кандидатов large: цены нет
        rows += [{"chat_id": chat_id, "span": t, "proba": p} for t, p in dist.items()]
    return pd.DataFrame(rows)


def chat_answers(teacher, df):
    """Лучший фрагмент учителя (без NONE) и его вероятность - для подбора порога."""
    spans = teacher[teacher["span"] != "NONE"].sort_values("proba", ascending=False).drop_duplicates("chat_id")
    spans = spans.set_index("chat_id").reindex(df["chat_id"])
    table = df[["chat_id", "vertical", "target"]].reset_index(drop=True).copy()
    table["cand"] = spans["span"].fillna("NONE").values
    table["score"] = spans["proba"].fillna(0.0).values
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--large", default="artifacts/large")
    parser.add_argument("--extractive", default="artifacts/extractive_full")
    parser.add_argument("--final-oof", default="artifacts/large/final_oof_ext.csv")
    parser.add_argument("--window", type=float, default=0.05)
    parser.add_argument("--out", default="artifacts/teacher")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    data = pd.concat([load_data(f"{args.data}/train.csv"), load_data(f"{args.data}/val.csv")], ignore_index=True)
    test = load_data(f"{args.data}/test.csv")

    large_oof = large_by_text(f"{args.large}/listwise_oof.csv")
    ext_oof = ext_by_text(glob.glob(f"{args.extractive}/extractive_oof_fold*.csv"),
                          glob.glob(f"{args.extractive}/extractive_chat_oof_fold*.csv"))
    folds = data["chat_id"].map(fold_of).values
    final = pd.read_csv(args.final_oof, dtype=str, keep_default_na=False).set_index("chat_id").loc[data["chat_id"]]
    report("итоговый ансамбль          ", data.reset_index(drop=True), final["pred"].values)

    # качество каждой схемы и выбор схемы по вертикалям - вложенно, как в final.py
    tables = {}
    for scheme in ["mix", "comp", "ext"]:
        dist = build_teacher(data, large_oof, ext_oof, {v: scheme for v in VERTICALS})
        tables[scheme] = chat_answers(dist, data)
        report(f"учитель {scheme:4s}, вложенная OOF", tables[scheme],
               nested_oof({scheme: tables[scheme]}, folds, [scheme], args.window))
    pred = nested_oof(tables, folds, ["comp", "ext"], args.window)
    report("учитель comp/ext по вертик.", tables["comp"], pred)
    print("бутстреп, учитель минус итоговый ансамбль:")
    bootstrap_delta(tables["comp"], final["pred"].values, pred)

    # схема для мягких меток - выбранная на всех данных
    mask = np.ones(len(data), dtype=bool)
    schemes = {v: tune(tables, mask, v, ["comp", "ext"], args.window)[0] for v in VERTICALS}
    print("схемы учителя:", schemes)
    teacher = build_teacher(data, large_oof, ext_oof, schemes)
    teacher.to_csv(f"{args.out}/teacher_oof.csv", index=False)
    teacher_test = build_teacher(test, large_by_text(f"{args.large}/listwise_test.csv"),
                                 ext_by_text(glob.glob(f"{args.extractive}/extractive_test_fold*.csv"),
                                             glob.glob(f"{args.extractive}/extractive_chat_test_fold*.csv")), schemes)
    teacher_test.to_csv(f"{args.out}/teacher_test.csv", index=False)
    sums = teacher.groupby("chat_id")["proba"].sum()
    print(f"мягкие метки: {teacher['chat_id'].nunique()} чатов, сумма {sums.min():.4f}-{sums.max():.4f}, "
          f"в среднем {len(teacher) / teacher['chat_id'].nunique():.1f} вариантов на чат")

if __name__ == "__main__":
    main()
