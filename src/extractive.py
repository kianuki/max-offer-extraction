"""Извлечение цены как фрагмента (как в QA): весь диалог в энкодер, модель предсказывает токен начала
и токен конца цены. "Цены нет" = начало и конец на [CLS]. Кандидаты из регулярки не нужны.

Оценка фрагмента = оценка начала + оценка конца; один softmax по всем допустимым фрагментам и "цены нет"
и при обучении, и при предсказании. Фрагмент целиком внутри одной реплики покупателя. Если эталон встречается
несколько раз, лосс берёт сумму вероятностей всех вхождений, а при предсказании вероятности фрагментов
с одинаковым текстом складываются (метрика сравнивает строки). Длинный диалог обрезаем с начала,
у длинных реплик продавца оставляем начало и конец, чтобы в 512 токенов влезло больше реплик покупателя.

Выход (те же 5 фолдов, что у listwise.py):
  extractive_chat_oof.csv - лучший фрагмент для каждого чата (оценка модели самой по себе)
  extractive_oof.csv      - вероятность для кандидатов регулярки (формат listwise, для ансамбля в final.py)
и то же для test (*_test_fold{k}.csv).

Дистилляция (студент): --soft-targets artifacts/teacher/teacher_oof.csv --alpha 0.5 - лосс смешивает эталон
и распределение учителя по фрагментам. --folds-to-run all обучает продовую модель на всех данных и сохраняет веса.
Студенту на вход нужен только диалог: regex-кандидаты используются лишь для файла в формате final.py.

Локальная проверка: python src/extractive.py --data data --out artifacts/extractive_smoke \
    --model cointegrated/rubert-tiny2 --max-chats 200 --epochs 1 --folds-to-run 0
"""
import argparse
import glob
import os
import random
import sys
import time

if os.path.exists("/kaggle/input"):
    sys.path.insert(0, os.path.dirname(glob.glob("/kaggle/input/**/utils.py", recursive=True)[0]))

import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from ranker import build_candidates
from utils import fold_of, load_data

MAX_LENGTH = 512
SELLER_HEAD, SELLER_TAIL = 150, 100  # у длинной реплики продавца оставляем начало и конец
MAX_SPAN_TOKENS = 12


def build_text(messages, vertical):
    """Текст диалога, диапазоны символов реплик покупателя и начало каждой реплики в тексте."""
    text, buyer, msg_start = vertical, [], []
    for m in messages:
        text += "\nПродавец: " if m["side"] else "\nПокупатель: "
        msg_start.append(len(text))
        if m["side"]:
            t = m["text"]
            text += t if len(t) <= SELLER_HEAD + SELLER_TAIL + 20 else t[:SELLER_HEAD] + " … " + t[-SELLER_TAIL:]
        else:
            buyer.append((len(text), len(text) + len(m["text"])))
            text += m["text"]
    return text, buyer, msg_start


def find_spans(target, text, buyer, offsets, message):
    """Все вхождения target в репликах покупателя, совпадающие с границами токенов: [(токен начала, токен конца)]."""
    starts = {s: k for k, (s, e) in enumerate(offsets) if message[k] >= 0}
    ends = {e: k for k, (s, e) in enumerate(offsets) if message[k] >= 0}
    spans = []
    for bs, be in buyer:
        i = text.find(target, bs)
        while i != -1 and i + len(target) <= be:
            if i in starts and i + len(target) in ends and ends[i + len(target)] - starts[i] < MAX_SPAN_TOKENS:
                spans.append((starts[i], ends[i + len(target)]))
            i = text.find(target, i + 1)
    return spans


def soft_spans(teacher, text, buyer, offsets, message):
    """Мягкая цель учителя: вероятность текста делится поровну между его вхождениями, NONE -> (0, 0).
    Тексты, которых нет в окне, выпадают; остаток нормируем. Возвращает [(начало, конец, вес)]."""
    result = []
    for span, proba in teacher.items():
        if span == "NONE":
            result.append((0, 0, proba))
            continue
        found = find_spans(span, text, buyer, offsets, message)
        result += [(s, e, proba / len(found)) for s, e in found]
    total = sum(w for _, _, w in result)
    return [(s, e, w / total) for s, e, w in result] if total > 0 else []


def encode(tokenizer, messages, vertical, target=None, teacher=None):
    text, buyer, msg_start = build_text(messages, vertical)
    enc = tokenizer(text, truncation=True, max_length=MAX_LENGTH, return_offsets_mapping=True)
    # у части токенизаторов (RuModernBERT) смещение токена " 12" включает пробел: начало сдвигаем на первый не пробел
    offsets = []
    for s, e in enc["offset_mapping"]:
        while s < e and text[s].isspace():
            s += 1
        offsets.append((s, e))
    # номер реплики покупателя для каждого токена (-1 - не покупатель); [CLS] разрешён как "цены нет"
    message = [next((j for j, (bs, be) in enumerate(buyer) if bs <= s and e <= be and e > s), -1) for s, e in offsets]
    gold = []
    if target == "NONE":
        gold = [(0, 0)]
    elif target is not None:
        gold = find_spans(target, text, buyer, offsets, message)
    soft = soft_spans(teacher, text, buyer, offsets, message) if teacher else []
    return {"input_ids": enc["input_ids"], "message": message, "gold": gold, "soft": soft,
            "text": text, "offsets": offsets, "msg_start": msg_start}


def make_items(df, tokenizer, teacher=None):
    """teacher: chat_id -> {текст: вероятность} (мягкие метки для дистилляции) или None."""
    targets = df["target"] if "target" in df else [None] * len(df)
    items = []
    for chat_id, vertical, messages, target in zip(df["chat_id"], df["vertical"], df["messages"], targets):
        item = encode(tokenizer, messages, vertical, target, teacher.get(chat_id) if teacher else None)
        item["chat_id"] = chat_id
        items.append(item)
    return items


class SpanModel(nn.Module):
    def __init__(self, model_name, attn=None):
        super().__init__()
        # на T4 нет flash-attention 2: для RuModernBERT явно просим sdpa
        self.encoder = AutoModel.from_pretrained(model_name, **({"attn_implementation": attn} if attn else {}))
        self.head = nn.Linear(self.encoder.config.hidden_size, 2)

    def forward(self, input_ids, attention_mask):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        logits = self.head(hidden).float()
        return logits[..., 0], logits[..., 1]


def collate(items, pad_id, device):
    n = max(len(it["input_ids"]) for it in items)
    ids = torch.full((len(items), n), pad_id)
    mask = torch.zeros((len(items), n), dtype=torch.long)
    for i, it in enumerate(items):
        ids[i, :len(it["input_ids"])] = torch.tensor(it["input_ids"])
        mask[i, :len(it["input_ids"])] = 1
    return ids.to(device), mask.to(device)


def valid_pairs(message, device):
    """Матрица допустимых фрагментов (начало, конец): одна реплика покупателя, не длиннее MAX_SPAN_TOKENS.
    Элемент (0, 0) - "цены нет"."""
    m = torch.tensor(message, device=device)
    n = len(message)
    same = (m[:, None] == m[None, :]) & (m[:, None] >= 0)
    length = torch.arange(n, device=device)[None, :] - torch.arange(n, device=device)[:, None]
    valid = same & (length >= 0) & (length < MAX_SPAN_TOKENS)
    valid[0, 0] = True
    return valid


def span_log_probas(start, end, valid):
    """log-вероятности всех фрагментов: один softmax по допустимым парам и "цены нет"."""
    scores = (start[:, None] + end[None, :]).masked_fill(~valid, float("-inf"))
    return scores - torch.logsumexp(scores.flatten(), 0)


def train_model(items, args, device):
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = SpanModel(args.model, args.attn).to(device)
    if args.checkpointing:
        model.encoder.gradient_checkpointing_enable()
    optimizer = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": args.lr},
                                   {"params": model.head.parameters(), "lr": args.head_lr or args.lr}])
    steps = args.epochs * (len(items) // args.batch_size + 1)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup * steps), steps)
    use_fp16 = device.startswith("cuda")
    scaler = torch.amp.GradScaler(enabled=use_fp16)

    items = list(items)
    for epoch in range(args.epochs):
        model.train()
        random.shuffle(items)
        total_loss, said_none, is_none = 0, 0, 0
        for step, i in enumerate(range(0, len(items), args.batch_size)):
            chunk = items[i:i + args.batch_size]
            ids, mask = collate(chunk, tokenizer.pad_token_id, device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_fp16):
                start_logits, end_logits = model(ids, mask)

            # правильных вхождений может быть несколько: максимизируем сумму их вероятностей
            loss = 0
            for b, it in enumerate(chunk):
                n = len(it["input_ids"])
                lp = span_log_probas(start_logits[b, :n], end_logits[b, :n], valid_pairs(it["message"], device))
                gold_s = torch.tensor([s for s, e in it["gold"]], device=device)
                gold_e = torch.tensor([e for s, e in it["gold"]], device=device)
                hard = -torch.logsumexp(lp[gold_s, gold_e], 0)
                if it["soft"] and args.alpha < 1:
                    # дистилляция: кросс-энтропия с распределением учителя по фрагментам
                    soft_s = torch.tensor([s for s, e, w in it["soft"]], device=device)
                    soft_e = torch.tensor([e for s, e, w in it["soft"]], device=device)
                    weights = torch.tensor([w for s, e, w in it["soft"]], device=device)
                    soft = -(weights * lp[soft_s, soft_e]).sum()
                    loss = loss + args.alpha * hard + (1 - args.alpha) * soft
                else:
                    loss = loss + hard
                said_none += int(lp.argmax() == 0)
                is_none += int(it["gold"] == [(0, 0)])
            loss = loss / len(chunk)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()

            total_loss += loss.item()
            if step % 200 == 0:
                n = min(len(items), (step + 1) * args.batch_size)
                print(f"  epoch {epoch} step {step} loss {total_loss / (step + 1):.4f} "
                      f"NONE: predicted {said_none / n:.2f}, true {is_none / n:.2f}", flush=True)
    return model, tokenizer


def text_probas(start, end, item):
    """Вероятность "цены нет" и словарь {текст фрагмента: сумма вероятностей его вхождений}."""
    probas = span_log_probas(start, end, valid_pairs(item["message"], start.device)).exp()
    p_none = probas[0, 0].item()
    probas[0, 0] = 0
    by_text = {}
    for s, e in (probas > 1e-4).nonzero().tolist():  # совсем маловероятные фрагменты не влияют на ответ
        span = item["text"][item["offsets"][s][0]:item["offsets"][e][1]]
        by_text[span] = by_text.get(span, 0.0) + probas[s, e].item()
    return p_none, by_text


def predict(model, tokenizer, items, cands, device):
    """Лучший фрагмент для каждого чата и вероятности кандидатов регулярки."""
    model.eval()
    chat_rows, cand_probas = [], {}
    cands_by_chat = {cid: c for cid, c in cands.groupby("chat_id")}
    start_time = time.time()
    with torch.no_grad():
        for i in range(0, len(items), 32):
            chunk = items[i:i + 32]
            ids, mask = collate(chunk, tokenizer.pad_token_id, device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
                start_logits, end_logits = model(ids, mask)
            for b, it in enumerate(chunk):
                n = len(it["input_ids"])
                p_none, by_text = text_probas(start_logits[b, :n], end_logits[b, :n], it)
                span, proba = max(by_text.items(), key=lambda x: x[1]) if by_text else ("NONE", 0.0)
                chat_rows.append({"chat_id": it["chat_id"], "span": span, "proba": proba, "p_none": p_none})

                # вероятность кандидата регулярки - сумма по фрагментам с тем же текстом
                if it["chat_id"] in cands_by_chat:
                    for r in cands_by_chat[it["chat_id"]].itertuples():
                        cand_probas[r.Index] = (by_text.get(r.cand, 0.0), p_none)
    print(f"  predict: {len(items)} chats, {1000 * (time.time() - start_time) / max(1, len(items)):.1f} ms per chat "
          f"on {device}, batch 32", flush=True)
    chat = pd.DataFrame(chat_rows)
    cand = pd.DataFrame.from_dict(cand_probas, orient="index", columns=["proba", "p_none"])
    return chat, cand


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=None)
    parser.add_argument("--out", default="/kaggle/working" if os.path.exists("/kaggle") else "artifacts/extractive")
    parser.add_argument("--model", default="ai-forever/ruRoberta-large")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--warmup", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--checkpointing", action="store_true")
    parser.add_argument("--folds-to-run", default="0,1,2,3,4")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-chats", type=int, default=None, help="только для быстрой проверки")
    parser.add_argument("--max-length", type=int, default=512, help="окно в токенах; RuModernBERT держит 1024+")
    parser.add_argument("--attn", default=None, help="например sdpa для RuModernBERT на T4")
    parser.add_argument("--soft-targets", default=None, help="мягкие метки учителя (src/teacher.py) для дистилляции")
    parser.add_argument("--alpha", type=float, default=1.0, help="вес эталона в лоссе, 1 - без учителя")
    parser.add_argument("--seed-per-fold", action="store_true", help="свой сид на фолд: фолды не зависят друг от друга")
    args = parser.parse_args()
    if args.data is None:
        args.data = os.path.dirname(glob.glob("/kaggle/input/**/train.csv", recursive=True)[0])

    global MAX_LENGTH
    MAX_LENGTH = args.max_length
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    print("device", args.device, "model", args.model, "max length", MAX_LENGTH, "alpha", args.alpha, flush=True)

    teacher = None
    if args.soft_targets:
        soft = pd.read_csv(args.soft_targets, dtype={"chat_id": str}, keep_default_na=False)
        teacher = {}
        for chat_id, span, proba in zip(soft["chat_id"], soft["span"], soft["proba"]):
            teacher.setdefault(chat_id, {})[span] = proba

    data = pd.concat([load_data(f"{args.data}/train.csv"), load_data(f"{args.data}/val.csv")], ignore_index=True)
    test = load_data(f"{args.data}/test.csv")
    if args.max_chats:
        data, test = data.sample(args.max_chats, random_state=0), test.head(args.max_chats // 3)
    cands = build_candidates(data)
    test_cands = build_candidates(test)
    fold = data["chat_id"].map(fold_of)
    keep = ["chat_id", "msg_index", "start", "cand"]

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.truncation_side = "left"  # длинный диалог обрезаем с начала
    test_items = make_items(test, tokenizer)

    for k in args.folds_to_run.split(","):
        if args.seed_per_fold:
            random.seed(args.seed + (5 if k == "all" else int(k)))
            torch.manual_seed(args.seed + (5 if k == "all" else int(k)))
        if k == "all":  # продовая модель: обучение на всех данных, только предсказание test и сохранение весов
            print("all data", flush=True)
            train_items = [it for it in make_items(data, tokenizer, teacher) if it["gold"]]
            model, _ = train_model(train_items, args, args.device)
            chat, cand = predict(model, tokenizer, test_items, test_cands, args.device)
            chat.to_csv(f"{args.out}/extractive_chat_test_all.csv", index=False)
            os.makedirs(f"{args.out}/model_all", exist_ok=True)
            torch.save(model.state_dict(), f"{args.out}/model_all/span_model.pt")
            tokenizer.save_pretrained(f"{args.out}/model_all")
            print("all data model saved", flush=True)
            continue
        k = int(k)
        print(f"fold {k}", flush=True)
        train_items = make_items(data[fold != k], tokenizer, teacher)
        train_items = [it for it in train_items if it["gold"]]  # цена есть, но не нашлась в окне
        print(f"train chats {len(train_items)}", flush=True)
        model, _ = train_model(train_items, args, args.device)

        held = data[fold == k]
        held_cands = cands[cands["chat_id"].isin(held["chat_id"])]
        chat, cand = predict(model, tokenizer, make_items(held, tokenizer), held_cands, args.device)
        chat.to_csv(f"{args.out}/extractive_chat_oof_fold{k}.csv", index=False)
        held_cands[keep].join(cand).to_csv(f"{args.out}/extractive_oof_fold{k}.csv", index=False)

        chat, cand = predict(model, tokenizer, test_items, test_cands, args.device)
        chat.to_csv(f"{args.out}/extractive_chat_test_fold{k}.csv", index=False)
        test_cands[keep].join(cand).to_csv(f"{args.out}/extractive_test_fold{k}.csv", index=False)
        print(f"fold {k} saved", flush=True)

        del model
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
