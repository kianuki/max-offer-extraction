"""Итоговая сборка с LLM: распределение учителя (teacher.py, по качеству равно ансамблю final.py)
смешивается с ответами генеративной LLM (llm_gen.py) по тексту фрагмента:
P(текст) = (1 - w) * учитель + w * LLM. Вес w и порог подбираются для каждой вертикали вложенно по 5 фолдам.

На test у LLM 5 моделей (по одной на фолд): вероятности одинаковых ответов складываем и делим на 5.

Запуск (после final.py и teacher.py):
    python src/final_llm.py --llm artifacts/llm_gen/qwen4b artifacts/llm_gen_full/folds12 \
        artifacts/llm_gen_full/folds34 --out answer.csv
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from final import bootstrap_delta, nested_oof, predict_with, report, tune
from teacher import chat_answers
from utils import VERTICALS, fold_of, load_data, save_answer

WEIGHTS = [0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0]


def mix_table(df, teacher, llm, w):
    """Лучший фрагмент смеси (без NONE) и его вероятность для каждого чата."""
    parts = [teacher.assign(proba=teacher["proba"] * (1 - w))]
    if w > 0:
        answer = llm[llm["span"] != "NONE"][["chat_id", "span", "proba"]]
        parts.append(answer.assign(proba=answer["proba"] * w))
    mix = pd.concat(parts)
    mix = mix[mix["span"] != "NONE"].groupby(["chat_id", "span"])["proba"].sum().reset_index()
    best = mix.sort_values("proba", ascending=False).drop_duplicates("chat_id").set_index("chat_id")
    best = best.reindex(df["chat_id"])
    table = df[["chat_id", "vertical", "target"]].reset_index(drop=True).copy()
    table["cand"] = best["span"].fillna("NONE").values
    table["score"] = best["proba"].fillna(0.0).values
    return table


def load_llm(files):
    """Ответы LLM по чатам; если чат предсказан несколькими моделями (test), вероятности ответов усредняем."""
    llm = pd.concat([pd.read_csv(f, dtype={"chat_id": str}, keep_default_na=False) for f in files])
    n_models = llm.groupby("chat_id").size()
    answers = llm[llm["span"] != "NONE"].groupby(["chat_id", "span"])["proba"].sum().reset_index()
    answers["proba"] = answers["proba"] / n_models.loc[answers["chat_id"]].values
    return answers


def load_llm_dist(files):
    """Распределение LLM для мягких меток: её ответ с вероятностью proba и NONE с вероятностью p_none.
    Остальные ответы модель не выдала, их долю убираем нормировкой. Несколько моделей (test) - среднее."""
    llm = pd.concat([pd.read_csv(f, dtype={"chat_id": str}, keep_default_na=False) for f in files])
    n_models = llm.groupby("chat_id").size()
    answers = llm[llm["span"] != "NONE"][["chat_id", "span", "proba"]]
    nones = llm[["chat_id", "p_none"]].rename(columns={"p_none": "proba"}).assign(span="NONE")
    dist = pd.concat([answers, nones]).groupby(["chat_id", "span"])["proba"].sum().reset_index()
    dist["proba"] = dist["proba"] / n_models.loc[dist["chat_id"]].values
    dist["proba"] = dist["proba"] / dist.groupby("chat_id")["proba"].transform("sum").clip(lower=1e-12)
    return dist


def soft_labels(df, teacher, llm_dist, weights):
    """Мягкие метки учителя с LLM: (1 - w) * учитель + w * LLM, w - вес вертикали чата, сумма по чату = 1."""
    w = df.set_index("chat_id")["vertical"].map(weights)
    parts = [teacher.assign(proba=teacher["proba"] * (1 - w.loc[teacher["chat_id"]].values)),
             llm_dist.assign(proba=llm_dist["proba"] * w.loc[llm_dist["chat_id"]].values)]
    mix = pd.concat(parts).groupby(["chat_id", "span"])["proba"].sum().reset_index()
    mix["proba"] = mix["proba"] / mix.groupby("chat_id")["proba"].transform("sum")
    return mix[mix["proba"] > 0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--llm", nargs="+", required=True, help="папки с llm_gen_chat_oof_fold*.csv и test")
    parser.add_argument("--teacher", default="artifacts/teacher")
    parser.add_argument("--final-oof", default="artifacts/large/final_oof_ext.csv", help="для сравнения")
    parser.add_argument("--window", type=float, default=0.05)
    parser.add_argument("--out", default="answer.csv")
    parser.add_argument("--soft-out", default="artifacts/teacher_llm", help="куда сохранить мягкие метки для студента")
    args = parser.parse_args()

    data = pd.concat([load_data(f"{args.data}/train.csv"), load_data(f"{args.data}/val.csv")], ignore_index=True)
    test = load_data(f"{args.data}/test.csv")
    test["target"] = "NONE"
    folds = data["chat_id"].map(fold_of).values

    oof_files = sorted(f for d in args.llm for f in glob.glob(f"{d}/llm_gen_chat_oof_fold*.csv"))
    test_files = sorted(f for d in args.llm for f in glob.glob(f"{d}/llm_gen_chat_test_fold*.csv"))
    print("LLM:", len(oof_files), "OOF-файлов,", len(test_files), "test-файлов")
    llm = load_llm(oof_files)
    assert set(llm["chat_id"]) <= set(data["chat_id"])
    assert pd.concat([pd.read_csv(f, dtype={"chat_id": str}) for f in oof_files])["chat_id"].nunique() == len(data), \
        "у LLM нет ответов для части чатов"

    teacher = pd.read_csv(f"{args.teacher}/teacher_oof.csv", dtype={"chat_id": str}, keep_default_na=False)
    tables = {w: mix_table(data, teacher, llm, w) for w in WEIGHTS}

    final = pd.read_csv(args.final_oof, dtype=str, keep_default_na=False).set_index("chat_id").loc[data["chat_id"]]
    pred_final = final["pred"].values
    pred_teacher = nested_oof({0.0: tables[0.0]}, folds, [0.0], args.window)
    pred_llm = nested_oof({1.0: tables[1.0]}, folds, [1.0], args.window)
    pred = nested_oof(tables, folds, WEIGHTS, args.window)
    print("вложенная OOF на train+val:")
    report("  ансамбль final.py", data, pred_final)
    report("  учитель          ", data, pred_teacher)
    report("  LLM одна         ", data, pred_llm)
    report("  учитель + LLM    ", data, pred)
    print("бутстреп, учитель + LLM минус ансамбль final.py:")
    bootstrap_delta(data, pred_final, pred)
    data[["chat_id", "vertical", "target"]].assign(pred=pred).to_csv(f"{args.teacher}/final_llm_oof.csv", index=False)

    params = {v: tune(tables, np.ones(len(data), dtype=bool), v, WEIGHTS, args.window) for v in VERTICALS}
    print("вес LLM и порог по вертикалям:", {v: (w, round(t, 2)) for v, (w, t) in params.items()})
    teacher_test = pd.read_csv(f"{args.teacher}/teacher_test.csv", dtype={"chat_id": str}, keep_default_na=False)
    llm_test = load_llm(test_files)
    test_tables = {w: mix_table(test, teacher_test, llm_test, w) for w in WEIGHTS}
    test["pred"] = predict_with(test_tables, params)
    save_answer(test, "pred", args.out)

    # мягкие метки для дистилляции: учитель + LLM с весами вертикалей, подобранными выше
    os.makedirs(args.soft_out, exist_ok=True)
    weights = {v: w for v, (w, t) in params.items()}
    soft = soft_labels(data, teacher, load_llm_dist(oof_files), weights)
    soft.to_csv(f"{args.soft_out}/teacher_oof.csv", index=False)
    soft_labels(test, teacher_test, load_llm_dist(test_files), weights).to_csv(f"{args.soft_out}/teacher_test.csv",
                                                                               index=False)
    # проверка: качество лучшего фрагмента из мягких меток (веса подобраны на всех данных - оценка чуть завышена)
    report("мягкие метки, вложенная OOF", data, nested_oof({"soft": chat_answers(soft, data)}, folds, ["soft"],
                                                         args.window))
    sums = soft.groupby("chat_id")["proba"].sum()
    print(f"мягкие метки: {soft['chat_id'].nunique()} чатов, сумма {sums.min():.4f}-{sums.max():.4f}, "
          f"в среднем {len(soft) / soft['chat_id'].nunique():.1f} вариантов на чат")


if __name__ == "__main__":
    main()
