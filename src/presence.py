"""Есть ли в диалоге цена покупателя: классификатор по тексту всего диалога."""
import re

import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from ranker import words
from utils import VERTICALS


def dialog_text(messages):
    # слова покупателя и продавца различаем приставкой, конкретные числа заменяем на 9
    tokens = []
    for m in messages:
        prefix = "s_" if m["side"] else "b_"
        text = re.sub(r"\d+", "9", m["text"])
        tokens += [prefix + w for w in words(text)]
    return " ".join(tokens)


def vertical_matrix(df):
    return csr_matrix(pd.DataFrame({v: (df["vertical"] == v).astype(float) for v in VERTICALS}).values)


def train_presence(df):
    vectorizer = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 2), min_df=2,
                                 sublinear_tf=True, max_features=300_000)
    X = hstack([vectorizer.fit_transform(df["messages"].apply(dialog_text)), vertical_matrix(df)])
    model = LogisticRegression(C=3, max_iter=3000)
    model.fit(X, df["target"] != "NONE")
    return {"vectorizer": vectorizer, "model": model}


def presence_proba(m, df):
    X = hstack([m["vectorizer"].transform(df["messages"].apply(dialog_text)), vertical_matrix(df)])
    return m["model"].predict_proba(X)[:, 1]
