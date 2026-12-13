"""Бейзлайн: последнее число в последнем сообщении покупателя, где есть цифры.

Запуск: python src/baseline.py --data data --out answer.csv
"""
import argparse
import re

from utils import buyer_texts, load_data, print_report, save_answer

# 150000, 150 000, 1.800.000, 12,5
# разделитель тысяч - точка, запятая или пробел (обычный, неразрывный, узкий), но не перенос строки
NUMBER = r"\d+(?:[.,\u0020\u00a0\u202f]\d{3})*(?:[.,]\d+)?"
# то, что часто идёт сразу после числа в разметке: 15к, 15 тыс, 1,3 млн, 500₽
SUFFIX = r"(?:\s?(?:тысяч\w*|тыс|т\.?\s?р\.?|тр|т|к|k|млн|миллион\w*|мил|мл|лям|рублей|руб|р)(?!\w)|\s?₽)*"

NUMBER_RE = re.compile(NUMBER)
NUMBER_WITH_SUFFIX_RE = re.compile(NUMBER + SUFFIX, re.IGNORECASE)


def last_number(messages, pattern):
    for text in reversed(buyer_texts(messages)):
        found = pattern.findall(text)
        if found:
            return found[-1].strip()
    return "NONE"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="answer.csv")
    args = parser.parse_args()

    val = load_data(f"{args.data}/val.csv")
    val["all_none"] = "NONE"
    val["last_number"] = val["messages"].apply(last_number, pattern=NUMBER_RE)
    val["last_number_suffix"] = val["messages"].apply(last_number, pattern=NUMBER_WITH_SUFFIX_RE)

    for col in ["all_none", "last_number", "last_number_suffix"]:
        print_report(col, val, col)

    test = load_data(f"{args.data}/test.csv")
    test["pred"] = test["messages"].apply(last_number, pattern=NUMBER_WITH_SUFFIX_RE)
    save_answer(test, "pred", args.out)


if __name__ == "__main__":
    main()
