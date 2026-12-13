"""Границы фрагмента: когда число уже выбрано, решаем, какой хвост к нему взять (13 / 13 тыс / 13 тыс. руб).

Варианты - число плюс 0..6 следующих токенов: слово, ещё число (1 млн 200), соединитель (+, /, -), точка
или валюта. Останавливаемся на запятой, переносе строки и других знаках. Словаря хвостов нет: списки,
собранные по эталонам train, вне фолда обобщались хуже. Какой вариант взять, решает логрег по простым признакам.
"""
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

from baseline import NUMBER_RE
from ranker import digits, words

TOKEN_RE = re.compile(r"[ \xa0]?(?:\d+|[^\W\d_]+|[₽$€+/.\-])")
MAX_TAIL = 6


def variants(text, start):
    number = NUMBER_RE.match(text, start)
    out = [number.group()]
    pos = number.end()
    for _ in range(MAX_TAIL):
        token = TOKEN_RE.match(text, pos)
        if not token:
            break
        pos = token.end()
        out.append(text[start:pos].strip())
    return list(dict.fromkeys(out))  # "13 " и "13" дают одну строку


def variant_features(text, start, vertical, regex_cand):
    core = NUMBER_RE.match(text, start).group()
    rows = []
    for k, v in enumerate(variants(text, start)):
        added = v[len(core):]
        after = words(text[start + len(v):])[:1]
        feats = [
            f"k{k}",
            "vert_" + vertical,
            "add_" + added.lower().replace(" ", "_"),
            "after_" + (after[0] if after else "<end>"),
            "space" if added.startswith(" ") else "nospace",
            "dot" if v.endswith(".") else "nodot",
            "regex_same" if v == regex_cand else "regex_diff",
        ] + ["w_" + w for w in words(added)]
        rows.append((v, " ".join(feats)))
    return rows


def train_span_model(df, cands):
    """Учимся на кандидатах, среди вариантов которых есть эталон: какой из вариантов хвоста правильный."""
    messages = df.set_index("chat_id")["messages"]
    target = df.set_index("chat_id")["target"]
    texts, labels = [], []
    for r in cands.itertuples():
        gold = target[r.chat_id]
        if gold == "NONE" or not digits(gold).startswith(digits(r.cand)[:1]):
            continue
        rows = variant_features(messages[r.chat_id][r.msg_index]["text"], r.start, r.vertical, r.cand)
        if not any(v == gold for v, _ in rows):
            continue
        texts += [f for _, f in rows]
        labels += [int(v == gold) for v, _ in rows]

    vectorizer = CountVectorizer(token_pattern=r"\S+", ngram_range=(1, 2), min_df=2)
    model = LogisticRegression(C=1, max_iter=3000)
    model.fit(vectorizer.fit_transform(texts), labels)
    return {"vectorizer": vectorizer, "model": model}


def fix_spans(m, table, df):
    """Для каждой строки таблицы с выбранным кандидатом возвращает лучший вариант границ."""
    messages = df.set_index("chat_id")["messages"]
    result = table["cand"].values.copy()
    for i, r in enumerate(table.itertuples()):
        if r.cand == "NONE":
            continue
        rows = variant_features(messages[r.chat_id][int(r.msg_index)]["text"], int(r.start), r.vertical, r.cand)
        proba = m["model"].predict_proba(m["vectorizer"].transform([f for _, f in rows]))[:, 1]
        result[i] = rows[int(np.argmax(proba))][0]
    return result
