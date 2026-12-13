"""Ранжирующий кросс-энкодер: для каждого диалога softmax по кандидатам и варианту "цены нет" ([NONE]).

Обучается по 5 фолдам на train+val: out-of-fold вероятности нужны, чтобы подбирать пороги и веса
на ~23.5k диалогах, а не на одном val. Для test берётся среднее моделей всех фолдов.

Полный запуск: см. run.py (я обучала на Kaggle T4).
Локальная проверка на CPU:   python src/listwise.py --data data --out artifacts/smoke \
                                 --model cointegrated/rubert-tiny2 --max-chats 300 --folds 2 --epochs 1
"""
import argparse
import glob
import os
import random
import sys

if os.path.exists("/kaggle/input"):
    # на Kaggle код и данные лежат в одном приватном датасете
    sys.path.insert(0, os.path.dirname(glob.glob("/kaggle/input/**/utils.py", recursive=True)[0]))

import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from cross_encoder import marked_text, who
from ranker import build_candidates
from utils import fold_of, load_data

MAX_LENGTH = 256
MAX_CANDS = 15  # при обучении в длинных диалогах оставляем последние 15 кандидатов


def none_text(messages, vertical):
    dialog = " ".join(f"{who(m)}: {m['text']}" for m in messages)[-700:]
    return f"{vertical}. [NONE] {dialog}"


def make_groups(df, cands, max_cands=None):
    """Один элемент на диалог: тексты [NONE, кандидат 1, ...] и номера правильных вариантов."""
    messages = df.set_index("chat_id")["messages"]
    targets = df.set_index("chat_id")["target"] if "target" in df else None
    groups = []
    for chat_id, c in cands.groupby("chat_id", sort=False):
        if max_cands is not None:
            c = c.tail(max_cands)
        ms = messages[chat_id]
        vertical = c["vertical"].iloc[0]
        texts = [none_text(ms, vertical)]
        texts += [marked_text(ms, vertical, r.msg_index, r.start, r.end) for r in c.itertuples()]

        positives = []
        if targets is not None:
            if targets[chat_id] == "NONE":
                positives = [0]
            else:
                positives = [i + 1 for i, cand in enumerate(c["cand"]) if cand == targets[chat_id]]
        groups.append({"chat_id": chat_id, "texts": texts, "positives": positives, "rows": list(c.index)})
    return groups


class Scorer(nn.Module):
    def __init__(self, model_name, vocab_size):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.encoder.resize_token_embeddings(vocab_size)
        self.head = nn.Linear(self.encoder.config.hidden_size, 1)

    def forward(self, batch):
        cls = self.encoder(**batch).last_hidden_state[:, 0]
        return self.head(cls).squeeze(-1)


def train_model(groups, args, device):
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.add_tokens(["[C]", "[/C]", "[NONE]"])
    model = Scorer(args.model, len(tokenizer)).to(device)
    if args.checkpointing:
        model.encoder.gradient_checkpointing_enable()

    # голова инициализирована случайно, ей можно учиться быстрее основы
    optimizer = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": args.lr},
                                   {"params": model.head.parameters(), "lr": args.head_lr or args.lr}])
    steps = args.epochs * (len(groups) // args.chats_per_step + 1)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup * steps), steps)
    use_fp16 = device.startswith("cuda")
    scaler = torch.amp.GradScaler(enabled=use_fp16)

    groups = list(groups)
    for epoch in range(args.epochs):
        model.train()
        random.shuffle(groups)
        total_loss = 0
        said_none, is_none = 0, 0  # следим, не скатилась ли модель в "всегда NONE"
        for step, i in enumerate(range(0, len(groups), args.chats_per_step)):
            chunk = groups[i:i + args.chats_per_step]
            texts = [t for g in chunk for t in g["texts"]]
            batch = tokenizer(texts, truncation=True, max_length=MAX_LENGTH,
                              padding=True, return_tensors="pt").to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_fp16):
                logits = model(batch)
            logits = logits.float()

            # softmax внутри каждого диалога; правильных вариантов может быть несколько (одинаковый текст)
            loss = 0
            pos = 0
            for g in chunk:
                group_logits = logits[pos:pos + len(g["texts"])]
                pos += len(g["texts"])
                loss = loss + torch.logsumexp(group_logits, 0) - torch.logsumexp(group_logits[g["positives"]], 0)
                said_none += int(group_logits.argmax() == 0)
                is_none += int(g["positives"] == [0])
            loss = loss / len(chunk)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()

            total_loss += loss.item()
            if step % 200 == 0:
                n = min(len(groups), (step + 1) * args.chats_per_step)
                print(f"  epoch {epoch} step {step} loss {total_loss / (step + 1):.4f} "
                      f"NONE: predicted {said_none / n:.2f}, true {is_none / n:.2f}", flush=True)
    return model, tokenizer


def predict(model, tokenizer, groups, device):
    """Вероятность каждого кандидата и вероятность "цены нет" для диалога (softmax внутри диалога)."""
    model.eval()
    texts = [t for g in groups for t in g["texts"]]
    logits = []
    with torch.no_grad():
        for i in range(0, len(texts), 128):
            batch = tokenizer(texts[i:i + 128], truncation=True, max_length=MAX_LENGTH,
                              padding=True, return_tensors="pt").to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
                logits.append(model(batch).float().cpu())
    logits = torch.cat(logits)

    rows, probas, p_none = [], [], []
    pos = 0
    for g in groups:
        p = torch.softmax(logits[pos:pos + len(g["texts"])], 0).numpy()
        pos += len(g["texts"])
        rows += g["rows"]
        probas += list(p[1:])
        p_none += [p[0]] * len(g["rows"])
    return pd.DataFrame({"proba": probas, "p_none": p_none}, index=rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=None)
    parser.add_argument("--out", default="/kaggle/working" if os.path.exists("/kaggle") else "artifacts")
    parser.add_argument("--model", default="DeepPavlov/rubert-base-cased-conversational")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--chats-per-step", type=int, default=8)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--folds-to-run", default=None, help="например 0 для пилота; по умолчанию все")
    parser.add_argument("--device", default=None, help="например cuda:1; по умолчанию cuda, если есть")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=float, default=0.06)
    parser.add_argument("--head-lr", type=float, default=None, help="по умолчанию как --lr")
    parser.add_argument("--checkpointing", action="store_true", help="экономия памяти для large-моделей")
    parser.add_argument("--max-chats", type=int, default=None, help="только для быстрой проверки")
    args = parser.parse_args()
    if args.data is None:
        args.data = os.path.dirname(glob.glob("/kaggle/input/**/train.csv", recursive=True)[0])

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    print("device", device, "model", args.model, flush=True)

    data = pd.concat([load_data(f"{args.data}/train.csv"), load_data(f"{args.data}/val.csv")], ignore_index=True)
    test = load_data(f"{args.data}/test.csv")
    if args.max_chats:
        data, test = data.sample(args.max_chats, random_state=0), test.head(args.max_chats // 3)
    cands = build_candidates(data)
    test_cands = build_candidates(test)
    fold = data["chat_id"].map(lambda c: fold_of(c, args.folds))
    keep = ["chat_id", "msg_index", "start", "cand"]

    oof = []
    test_preds = []
    folds_to_run = range(args.folds) if args.folds_to_run is None else [int(x) for x in args.folds_to_run.split(",")]
    for k in folds_to_run:
        print(f"fold {k}", flush=True)
        train_part, held_out = data[fold != k], data[fold == k]
        train_groups = make_groups(train_part, cands[cands["chat_id"].isin(train_part["chat_id"])], MAX_CANDS)
        train_groups = [g for g in train_groups if g["positives"]]  # цена есть, но её нет среди кандидатов
        model, tokenizer = train_model(train_groups, args, device)

        held_cands = cands[cands["chat_id"].isin(held_out["chat_id"])]
        oof.append(held_cands[keep].join(predict(model, tokenizer, make_groups(held_out, held_cands), device)))
        test_preds.append(predict(model, tokenizer, make_groups(test, test_cands), device))
        pd.concat(oof).to_csv(f"{args.out}/listwise_oof.csv", index=False)  # сохраняем после каждого фолда

        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    test_out = test_cands[keep].copy()
    test_out["proba"] = np.mean([p["proba"] for p in test_preds], axis=0)
    test_out["p_none"] = np.mean([p["p_none"] for p in test_preds], axis=0)
    test_out.to_csv(f"{args.out}/listwise_test.csv", index=False)
    print("done", flush=True)


if __name__ == "__main__":
    main()
