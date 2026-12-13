"""Какой кандидат: модель, которая выбирает цену среди чисел из сообщений покупателя."""
import re

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from baseline import NUMBER_WITH_SUFFIX_RE
from utils import VERTICALS

WORD_RE = re.compile(r"\w+|[?!+-]")

NUMERIC_FEATURES = [
    "msg_from_end", "cand_from_end", "is_last_cand", "log_value", "is_max",
    "seller_said", "n_cands", "has_suffix", "n_digits",
] + [f"vertical_{v}" for v in VERTICALS]


def words(text):
    return WORD_RE.findall(text.lower())


def digits(text):
    return re.sub(r"\D", "", text)


def to_number(text):
    """'12,5к' -> 12500, '1.800.000' -> 1800000. Если не получилось - 0."""
    text = text.lower().replace("\xa0", " ")
    number = re.match(r"[\d .,]+", text).group().strip()
    number = number.replace(" ", "")
    # 1.800.000 или 30,000 - разделители тысяч, а 12,5 или 3.8 - дробь
    if re.fullmatch(r"\d{1,3}([.,]\d{3})+", number):
        number = number.replace(".", "").replace(",", "")
    number = number.replace(",", ".")
    try:
        value = float(number)
    except ValueError:
        return 0.0

    rest = text[len(re.match(r"[\d .,]+", text).group()):]
    if re.search(r"млн|мил|мл|лям", rest):
        value *= 1_000_000
    elif re.search(r"к|k|т", rest):
        value *= 1000
    return value


def make_candidates(row):
    messages = row["messages"]
    seller_digits = set()
    for m in messages:
        if m["side"]:
            seller_digits.update(digits(x) for x in NUMBER_WITH_SUFFIX_RE.findall(m["text"]))

    buyer_positions = [i for i, m in enumerate(messages) if not m["side"]]
    cands = []
    for buyer_index, i in enumerate(buyer_positions):
        text = messages[i]["text"]
        prev_seller = ""
        if i > 0 and messages[i - 1]["side"]:
            prev_seller = messages[i - 1]["text"]

        matches = list(NUMBER_WITH_SUFFIX_RE.finditer(text))
        for j, m in enumerate(matches):
            cand = m.group().strip()
            left = words(text[:m.start()])[-5:]
            right = words(text[m.end():])[:5]
            shape = re.sub(r"\d+", "9", cand.lower())
            context = (
                ["l_" + w for w in left]
                + ["r_" + w for w in right]
                + ["p_" + w for w in words(prev_seller)]
                + ["s_" + shape.replace(" ", "_")]
            )
            cands.append({
                "chat_id": row["chat_id"],
                "vertical": row["vertical"],
                "cand": cand,
                "msg_index": i,
                "start": m.start(),
                "end": m.end(),
                "context": " ".join(context),
                "msg_from_end": len(buyer_positions) - 1 - buyer_index,
                "cand_from_end": len(matches) - 1 - j,
                "value": to_number(cand),
                "seller_said": int(digits(cand) in seller_digits),
                "has_suffix": int(not cand[-1].isdigit()),
                "n_digits": len(digits(cand)),
            })
    return cands


def build_candidates(df):
    rows = []
    for _, row in df.iterrows():
        rows.extend(make_candidates(row))
    cands = pd.DataFrame(rows)

    cands["log_value"] = np.log1p(cands["value"])
    cands["is_max"] = (cands["value"] == cands.groupby("chat_id")["value"].transform("max")).astype(int)
    cands["n_cands"] = cands.groupby("chat_id")["cand"].transform("count")
    cands["is_last_cand"] = ((cands["msg_from_end"] == 0) & (cands["cand_from_end"] == 0)).astype(int)
    for v in VERTICALS:
        cands[f"vertical_{v}"] = (cands["vertical"] == v).astype(int)

    if "target" in df.columns:
        target = df.set_index("chat_id")["target"]
        cands["label"] = (cands["cand"] == cands["chat_id"].map(target)).astype(int)
    return cands


def train_model(cands):
    vectorizer = TfidfVectorizer(token_pattern=r"\S+", min_df=2, sublinear_tf=True)
    X_text = vectorizer.fit_transform(cands["context"])
    mean = cands[NUMERIC_FEATURES].mean()
    std = cands[NUMERIC_FEATURES].std() + 1e-6
    X = hstack([X_text, csr_matrix(((cands[NUMERIC_FEATURES] - mean) / std).values)]).tocsr()

    model = LogisticRegression(C=3, max_iter=2000)
    model.fit(X, cands["label"])
    return {"vectorizer": vectorizer, "mean": mean, "std": std, "model": model}


def predict_proba(m, cands):
    X_text = m["vectorizer"].transform(cands["context"])
    X_num = csr_matrix(((cands[NUMERIC_FEATURES] - m["mean"]) / m["std"]).values)
    return m["model"].predict_proba(hstack([X_text, X_num]).tocsr())[:, 1]


def best_per_chat(df, cands):
    """Для каждого чата лучший кандидат и его вероятность. Чаты без кандидатов получают NONE."""
    best = cands.sort_values("proba", ascending=False).drop_duplicates("chat_id")
    best = best.set_index("chat_id")
    result = df[["chat_id", "vertical"]].copy()
    result["cand"] = result["chat_id"].map(best["cand"]).fillna("NONE")
    result["proba"] = result["chat_id"].map(best["proba"]).fillna(0.0)
    result["msg_index"] = result["chat_id"].map(best["msg_index"])
    result["start"] = result["chat_id"].map(best["start"])
    return result
