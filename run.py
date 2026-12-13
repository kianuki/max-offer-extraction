"""Воспроизведение решения одной командой (из корня репозитория, данные в data/).

    python run.py          сборка answer.csv из готовых предсказаний моделей (CPU, несколько минут)
    python run.py --train  сначала обучить модели на своей GPU, потом сборка
                           (на одной T4 около 33 часов; я обучала на Kaggle T4x2, по частям фолдов)

    --student              ещё и продовый вариант: одна RuModernBERT-base, дистиллированная из ансамбля.
                           Ответ пишется в {папка студента}/answer_student.csv. С --train студент
                           обучается заново (ещё около 4.5 ч на T4), без него берутся готовые предсказания.
"""
import argparse
import subprocess
import sys


def run(script, *args):
    print(">>", script, *args, flush=True)
    subprocess.run([sys.executable, f"src/{script}", "--data", "data", *args], check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="обучить модели заново (нужна GPU)")
    parser.add_argument("--student", action="store_true", help="собрать ещё и ответ студента (продовый вариант)")
    args = parser.parse_args()

    # готовые предсказания моделей: 5 фолдов train+val и test
    large = "artifacts/large"  # ранжирующий кросс-энкодер ruRoberta-large
    extractive = "artifacts/extractive_full"  # извлекающая модель ruRoberta-large
    qwen = ["artifacts/llm_gen/qwen4b", "artifacts/llm_gen_full/folds12", "artifacts/llm_gen_full/folds34"]
    student = "artifacts/student_dl/distill"  # студент RuModernBERT-base

    if args.train:
        large, extractive, qwen = "artifacts/repro/large", "artifacts/repro/extractive", ["artifacts/repro/qwen"]
        student = "artifacts/repro/student"
        run("listwise.py", "--model", "ai-forever/ruRoberta-large", "--lr", "1e-5", "--head-lr", "1e-4",
            "--warmup", "0.1", "--checkpointing", "--out", large)
        run("extractive.py", "--checkpointing", "--out", extractive)
        run("llm_gen.py", "--model", "Qwen/Qwen3-4B-Instruct-2507", "--train-hours", "4.5", "--out", qwen[0])

    # 1. ансамбль двух large-моделей и логрега (ответ без LLM сохраняем для сравнения)
    run("final.py", "--listwise", large, "--extractive", extractive, "--out", f"{large}/answer_no_llm.csv")
    # 2. учитель: тот же ансамбль в виде распределения по фрагментам
    run("teacher.py", "--large", large, "--extractive", extractive, "--final-oof", f"{large}/final_oof.csv",
        "--out", "artifacts/teacher")
    # 3. смесь учителя и Qwen - итоговый ответ
    run("final_llm.py", "--llm", *qwen, "--teacher", "artifacts/teacher", "--final-oof", f"{large}/final_oof.csv",
        "--out", "answer.csv")

    if args.student:
        # 4. студент учится на эталоне и мягких метках учителя из шага 2 (5 фолдов для оценки и модель на всех данных)
        if args.train:
            run("extractive.py", "--model", "deepvk/RuModernBERT-base", "--attn", "sdpa", "--max-length", "1024",
                "--lr", "3e-5", "--head-lr", "1e-4", "--epochs", "3", "--checkpointing", "--seed-per-fold",
                "--folds-to-run", "0,1,2,3,4,all", "--soft-targets", "artifacts/teacher/teacher_oof.csv",
                "--alpha", "0.5", "--out", student)
        # 5. пороги студента по OOF и его ответ на test
        run("student_eval.py", "--students", f"student={student}", "--baseline", extractive,
            "--final-oof", f"{large}/final_oof.csv")


if __name__ == "__main__":
    main()
