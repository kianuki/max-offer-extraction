"""Кросс-энкодер: rubert-tiny2 смотрит на диалог с помеченным кандидатом и решает, это target или нет.

Обучается на train, вероятности для кандидатов val и test сохраняет в artifacts/.
Запуск: python src/cross_encoder.py --data data --out artifacts
"""
import argparse
import os
import random

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from ranker import build_candidates
from utils import load_data

MODEL_NAME = "cointegrated/rubert-tiny2"
MAX_LENGTH = 256
EPOCHS = 3
BATCH_SIZE = 32
LR = 5e-5


def who(message):
    return "Продавец" if message["side"] else "Покупатель"


def marked_text(messages, vertical, msg_index, start, end):
    text = messages[msg_index]["text"]
    marked = text[max(0, start - 200):start] + " [C] " + text[start:end] + " [/C] " + text[end:end + 150]

    before = " ".join(f"{who(m)}: {m['text']}" for m in messages[:msg_index])[-400:]
    after = " ".join(f"{who(m)}: {m['text']}" for m in messages[msg_index + 1:])[:250]
    return f"{vertical}. {before} Покупатель: {marked} {after}"


def make_texts(df, cands):
    messages = df.set_index("chat_id")["messages"]
    return [
        marked_text(messages[r.chat_id], r.vertical, r.msg_index, r.start, r.end)
        for r in cands.itertuples()
    ]


def predict(model, tokenizer, texts):
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            batch = tokenizer(texts[i:i + 64], truncation=True, max_length=MAX_LENGTH,
                              padding=True, return_tensors="pt")
            logits = model(**batch).logits
            probs.extend(torch.softmax(logits, dim=1)[:, 1].tolist())
    return np.array(probs)


def train(texts, labels):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.add_tokens(["[C]", "[/C]"])
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    model.resize_token_embeddings(len(tokenizer))

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    steps = EPOCHS * (len(texts) // BATCH_SIZE + 1)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.06 * steps), steps)

    order = list(range(len(texts)))
    for epoch in range(EPOCHS):
        model.train()
        random.shuffle(order)
        total_loss = 0
        for step, i in enumerate(range(0, len(order), BATCH_SIZE)):
            idx = order[i:i + BATCH_SIZE]
            batch = tokenizer([texts[j] for j in idx], truncation=True, max_length=MAX_LENGTH,
                              padding=True, return_tensors="pt")
            y = torch.tensor([labels[j] for j in idx])
            loss = model(**batch, labels=y).loss
            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            total_loss += loss.item()
            if step % 100 == 0:
                print(f"epoch {epoch} step {step} loss {total_loss / (step + 1):.4f}", flush=True)
    return model, tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="artifacts")
    args = parser.parse_args()

    random.seed(0)
    torch.manual_seed(0)
    torch.set_num_threads(os.cpu_count())
    os.makedirs(args.out, exist_ok=True)

    train_df = load_data(f"{args.data}/train.csv")
    train_cands = build_candidates(train_df)
    model, tokenizer = train(make_texts(train_df, train_cands), train_cands["label"].tolist())

    for name in ["val", "test"]:
        df = load_data(f"{args.data}/{name}.csv")
        cands = build_candidates(df)
        cands["proba"] = predict(model, tokenizer, make_texts(df, cands))
        cands[["chat_id", "msg_index", "start", "cand", "proba"]].to_csv(f"{args.out}/ce_{name}.csv", index=False)
        print(f"saved {args.out}/ce_{name}.csv")


if __name__ == "__main__":
    main()
