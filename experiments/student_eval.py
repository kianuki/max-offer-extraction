"""Качество студентов дистилляции: один извлекающий фрагмент + порог по вертикали, без regex и учителя.

Сравниваем вложенную OOF студента на эталоне (hard), студента с подсказками учителя (distill),
самого учителя (итоговый ансамбль) и ruRoberta-large в той же роли (одна извлекающая модель).

    python experiments/student_eval.py --students hard=artifacts/student_dl/hard distill=artifacts/student_dl/distill
"""
import argparse
import os
import sys
import glob

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from final import bootstrap_delta, nested_oof, predict_with, report, tune
from utils import VERTICALS, fold_of, load_data, save_answer


def student_table(files, data):
    """Лучший фрагмент студента и его вероятность для каждого чата."""
    ext = pd.concat([pd.read_csv(p, dtype={"chat_id": str}, keep_default_na=False) for p in files])
    ext = ext.drop_duplicates("chat_id").set_index("chat_id").loc[data["chat_id"]]
    table = data[["chat_id", "vertical", "target"]].reset_index(drop=True).copy()
    table["cand"] = ext["span"].values
    table["score"] = ext["proba"].values
    return table


def oof_files(folder):
    files = sorted(glob.glob(f"{folder}/extractive_chat_oof_fold*.csv"))
    assert len(files) == 5, f"в {folder} не 5 фолдов"
    return files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--students", nargs="+", required=True, help="имя=папка")
    parser.add_argument("--baseline", default="artifacts/extractive_full", help="ruRoberta-large извлекающая")
    parser.add_argument("--final-oof", default="artifacts/large/final_oof_ext.csv")
    parser.add_argument("--window", type=float, default=0.05)
    args = parser.parse_args()

    data = pd.concat([load_data(f"{args.data}/train.csv"), load_data(f"{args.data}/val.csv")], ignore_index=True)
    folds = data["chat_id"].map(fold_of).values
    final = pd.read_csv(args.final_oof, dtype=str, keep_default_na=False).set_index("chat_id").loc[data["chat_id"]]
    teacher_pred = final["pred"].values
    report("учитель (итоговый ансамбль)", data, teacher_pred)

    test = load_data(f"{args.data}/test.csv")
    test["target"] = "NONE"
    preds = {}
    for name, folder in [("ruRoberta-large", args.baseline)] + [s.split("=", 1) for s in args.students]:
        table = student_table(oof_files(folder), data)
        preds[name] = nested_oof({"ext": table}, folds, ["ext"], args.window)
        report(f"{name:27s}", table, preds[name])
        if name == "ruRoberta-large":
            continue

        # прод: одна модель, обученная на всех данных, и пороги, подобранные на всей OOF
        mask = np.ones(len(data), dtype=bool)
        params = {v: tune({"ext": table}, mask, v, ["ext"], args.window) for v in VERTICALS}
        print("  пороги:", {v: round(t, 2) for v, (_, t) in params.items()})
        test_table = student_table([f"{folder}/extractive_chat_test_all.csv"], test)
        test["pred"] = predict_with({"ext": test_table}, params)
        save_answer(test, "pred", f"{folder}/answer_student.csv")

    names = [s.split("=", 1)[0] for s in args.students]
    for name in names:
        print(f"бутстреп, {name} минус учитель:")
        bootstrap_delta(data, teacher_pred, preds[name])
    if len(names) == 2:
        print(f"бутстреп, {names[1]} минус {names[0]}:")
        bootstrap_delta(data, preds[names[0]], preds[names[1]])


if __name__ == "__main__":
    main()
