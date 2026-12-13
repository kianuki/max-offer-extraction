"""Генеративная LLM (llm_gen.py) на фолде 0: одна и в смеси с итоговым ансамблем.

Ансамбль берём в виде распределения учителя (teacher.py, по качеству равен итоговому ансамблю).
Смесь: P(текст) = (1 - w) * учитель + w * LLM, где у LLM {ответ: proba, NONE: p_none}.
Вес и пороги подбираем на одной половине фолда 0 и проверяем на другой, и наоборот.

    python experiments/llm_gen_eval.py --llm qwen7b=artifacts/llm_gen/qwen7b qwen4b=artifacts/llm_gen/qwen4b
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from final import bootstrap_delta, nested_oof, predict_with, report, tune
from final_llm import WEIGHTS, mix_table
from utils import VERTICALS, fold_of, load_data, save_answer

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--llm", nargs="+", required=True, help="имя=папка с llm_gen_chat_oof_fold0.csv")
    parser.add_argument("--teacher", default="artifacts/teacher/teacher_oof.csv")
    parser.add_argument("--final-oof", default="artifacts/large/final_oof_ext.csv")
    parser.add_argument("--window", type=float, default=0.05)
    parser.add_argument("--teacher-test", default="artifacts/teacher/teacher_test.csv")
    parser.add_argument("--answer", default=None, help="записать ответ на test для смеси с этой LLM (имя из --llm)")
    args = parser.parse_args()

    data = pd.concat([load_data(f"{args.data}/train.csv"), load_data(f"{args.data}/val.csv")], ignore_index=True)
    df = data[data["chat_id"].map(fold_of) == 0].reset_index(drop=True)
    halves = df["chat_id"].map(lambda c: int(c) % 2).values
    teacher = pd.read_csv(args.teacher, dtype={"chat_id": str}, keep_default_na=False)
    teacher = teacher[teacher["chat_id"].isin(set(df["chat_id"]))]

    final = pd.read_csv(args.final_oof, dtype=str, keep_default_na=False).set_index("chat_id").loc[df["chat_id"]]
    report("итоговый ансамбль (пороги с фолдов 1-4)", df, final["pred"].values)
    tables = {0.0: mix_table(df, teacher, None, 0.0)}
    base = nested_oof(tables, halves, [0.0], args.window)
    report("учитель, пороги по половинам          ", df, base)

    for name, folder in [s.split("=", 1) for s in args.llm]:
        llm = pd.read_csv(f"{folder}/llm_gen_chat_oof_fold0.csv", dtype={"chat_id": str}, keep_default_na=False)
        assert set(llm["chat_id"]) == set(df["chat_id"]), f"{name}: не все чаты фолда 0"
        exact = (llm.set_index("chat_id")["span"].loc[df["chat_id"]].values == df["target"].values).mean()
        print(f"\n{name}: точное совпадение без порога {exact:.3f}, "
              f"не нашлось в тексте покупателя {(llm['generated'].astype(str) != llm['span']).mean():.3f}")
        tables = {w: mix_table(df, teacher, llm, w) for w in WEIGHTS}
        alone = nested_oof({1.0: tables[1.0]}, halves, [1.0], args.window)
        report(f"{name} один                          ", df, alone)
        mixed = nested_oof(tables, halves, WEIGHTS, args.window)
        report(f"учитель + {name}, вес по половинам   ", df, mixed)
        print(f"бутстреп, учитель + {name} минус учитель:")
        bootstrap_delta(df, base, mixed)

        if name == args.answer:
            # вес и пороги - на всём фолде 0; на test LLM - одна модель пилота (обучена на фолдах 1-4)
            mask = np.ones(len(df), dtype=bool)
            params = {v: tune(tables, mask, v, WEIGHTS, args.window) for v in VERTICALS}
            print("  вес LLM и порог:", {v: (w, round(t, 2)) for v, (w, t) in params.items()})
            test = load_data(f"{args.data}/test.csv")
            test["target"] = "NONE"
            teacher_test = pd.read_csv(args.teacher_test, dtype={"chat_id": str}, keep_default_na=False)
            llm_test = pd.read_csv(f"{folder}/llm_gen_chat_test_fold0.csv", dtype={"chat_id": str},
                                   keep_default_na=False)
            test_tables = {w: mix_table(test, teacher_test, llm_test, w) for w in WEIGHTS}
            test["pred"] = predict_with(test_tables, params)
            save_answer(test, "pred", f"{folder}/answer_teacher_{name}.csv")


if __name__ == "__main__":
    main()
