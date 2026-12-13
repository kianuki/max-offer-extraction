import hashlib
import json
import re

import pandas as pd

VERTICALS = ["Goods", "Transport", "Realty", "Services"]

# эмодзи в текстах записаны как "\uD83D\uDE01", и регулярка находит в них числа 83, 01
EMOJI_CODE_RE = re.compile(r"\\u[0-9A-Fa-f]{4}")


def fold_of(chat_id, n_folds=5):
    """Номер фолда по хешу chat_id: одинаковый на Kaggle и локально."""
    return int(hashlib.md5(chat_id.encode()).hexdigest(), 16) % n_folds


def clean_messages(messages):
    return [{"side": m["side"], "text": EMOJI_CODE_RE.sub(" ", m["text"])} for m in messages]


def load_data(path):
    # keep_default_na=False, иначе pandas превратит строку "NONE" в NaN
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    # в train 10 чатов записаны дважды (у трёх ещё и разный target)
    df = df.drop_duplicates("chat_id").reset_index(drop=True)
    df["messages"] = df["payload"].apply(json.loads).apply(clean_messages)
    return df


def buyer_texts(messages):
    return [m["text"] for m in messages if not m["side"]]


def f1(pred, gold):
    pred = pd.Series(pred).reset_index(drop=True)
    gold = pd.Series(gold).reset_index(drop=True)

    p = (pred != "NONE").sum()
    t = (gold != "NONE").sum()
    c = ((pred == gold) & (pred != "NONE")).sum()
    if p + t == 0:
        return 0.0
    return 2 * c / (p + t)


def macro_f1(df, pred_col="pred"):
    scores = {}
    for v in VERTICALS:
        part = df[df["vertical"] == v]
        scores[v] = f1(part[pred_col], part["target"])
    scores["macro"] = sum(scores[v] for v in VERTICALS) / len(VERTICALS)
    return scores


def error_types(df, pred_col="pred"):
    pred, gold = df[pred_col], df["target"]
    counts = {
        "correct": ((pred == gold) & (gold != "NONE")).sum(),
        "fp (gold NONE)": ((pred != "NONE") & (gold == "NONE")).sum(),
        "fn (pred NONE)": ((pred == "NONE") & (gold != "NONE")).sum(),
        "wrong span": 0,
        "wrong value": 0,
    }
    both = df[(pred != "NONE") & (gold != "NONE") & (pred != gold)]
    for p, g in zip(both[pred_col], both["target"]):
        # цифры совпали: число угадали, а границы фрагмента нет
        if re.sub(r"\D", "", p) == re.sub(r"\D", "", g):
            counts["wrong span"] += 1
        else:
            counts["wrong value"] += 1
    return {k: int(v) for k, v in counts.items()}


def print_report(name, df, pred_col="pred"):
    scores = macro_f1(df, pred_col)
    line = "  ".join(f"{k}={v:.3f}" for k, v in scores.items())
    print(f"{name}: {line}")
    print("   ", error_types(df, pred_col))


def save_answer(df, pred_col, path):
    answer = df[["chat_id", pred_col]].rename(columns={pred_col: "target_price"})
    answer["target_price"] = answer["target_price"].replace("", "NONE")
    answer.to_csv(path, index=False, encoding="utf-8")

    # перечитываем и проверяем, что файл читается так же, как он был записан
    check = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert len(check) == len(df)
    assert check["chat_id"].is_unique
    assert (check["target_price"] != "").all()
    assert (check["target_price"].values == answer["target_price"].values).all()
    print(f"saved {len(check)} rows to {path}")
