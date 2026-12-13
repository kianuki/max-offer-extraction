"""Скорость извлекающих моделей на CPU: миллисекунды на чат, вместе с разбором фрагментов.

Два режима: батч 1 (один запрос за раз, как в онлайне) и батч 32 с чатами, отсортированными по длине (офлайн).
Для студента берём настоящие веса продовой модели; для остальных веса голов не важны - замеряем только скорость.

    python experiments/bench_speed.py --student artifacts/student_dl/distill/model_all/span_model.pt
"""
import argparse
import os
import sys
import time

import pandas as pd
import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import extractive
from utils import load_data


def timed(model, tokenizer, items, batch):
    """Миллисекунды на чат: прогон модели и выбор лучшего фрагмента."""
    model.eval()
    start = time.time()
    with torch.no_grad():
        for i in range(0, len(items), batch):
            chunk = items[i:i + batch]
            ids, mask = extractive.collate(chunk, tokenizer.pad_token_id, "cpu")
            start_logits, end_logits = model(ids, mask)
            for b, it in enumerate(chunk):
                n = len(it["input_ids"])
                extractive.text_probas(start_logits[b, :n], end_logits[b, :n], it)
    return 1000 * (time.time() - start) / len(items)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--student", required=True, help="span_model.pt продовой модели студента")
    parser.add_argument("--chats", type=int, default=300)
    parser.add_argument("--threads", type=int, default=0, help="0 - все ядра")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    print("потоков CPU:", torch.get_num_threads())

    test = load_data(f"{args.data}/test.csv").sample(args.chats, random_state=0)
    models = [
        ("студент RuModernBERT-base", "deepvk/RuModernBERT-base", 1024, args.student, "sdpa"),
        ("ruRoberta-large (одна модель учителя)", "ai-forever/ruRoberta-large", 512, None, None),
        ("rubert-tiny2", "cointegrated/rubert-tiny2", 512, None, None),
    ]
    rows = []
    for name, model_name, max_length, weights, attn in models:
        extractive.MAX_LENGTH = max_length
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = extractive.SpanModel(model_name, attn)
        if weights:
            model.load_state_dict(torch.load(weights, map_location="cpu"))
        items = sorted(extractive.make_items(test, tokenizer), key=lambda it: len(it["input_ids"]))
        timed(model, tokenizer, items[::10], 1)  # прогрев
        row = {"модель": name, "параметров, млн": sum(p.numel() for p in model.parameters()) // 10**6,
               "окно": max_length,
               "мс/чат, батч 1": timed(model, tokenizer, items, 1),
               "мс/чат, батч 32": timed(model, tokenizer, items, 32)}
        print(row, flush=True)
        rows.append(row)
    print(pd.DataFrame(rows).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
