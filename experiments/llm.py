"""LLM выбирает кандидата: в промпте диалог, где числа покупателя помечены буквами [A: 12,5к],
модель отвечает одной буквой или 0 ("цены нет"). Softmax по этим токенам даёт вероятность каждого кандидата.

QLoRA, те же 5 фолдов по train+val, что у listwise.py. Выход в том же формате (proba, p_none),
поэтому final.py подхватывает LLM как ещё одну модель ансамбля.

Обучали на Kaggle T4, фолд 0.
Локальная проверка на CPU: python experiments/llm.py --data data --out artifacts/llm_smoke \
    --model Qwen/Qwen2.5-0.5B-Instruct --no-4bit --max-chats 60 --folds-to-run 0 --max-steps 5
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
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from ranker import build_candidates
from utils import fold_of, load_data

LABELS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
NONE_LABEL = "0"
MAX_DIALOG_CHARS = 3000
MAX_MESSAGE_CHARS = 400

INSTRUCTION = (
    "Это переписка покупателя и продавца на Авито. Числа в сообщениях покупателя помечены буквами, "
    "например [A: 12,5к]. Найди максимальную цену, за которую покупатель сам готов купить товар или услугу: "
    "его предложение, бюджет или сумму, которую он считает приемлемой. Цены продавца, сумма скидки, "
    "доставка и доплата при обмене не считаются. Ответь одной буквой нужного числа или 0, если такой цены нет."
)


def mark_message(text, marks):
    """marks: [(start, end, label)] -> текст с пометками [A: число]."""
    for start, end, label in sorted(marks, reverse=True):
        text = text[:start] + f"[{label}: {text[start:end]}]" + text[end:]
    return text


def build_prompt(messages, vertical, chat_cands):
    """Возвращает текст диалога и список (буква, индекс строки кандидата) для кандидатов, попавших в текст."""
    chat_cands = chat_cands.tail(len(LABELS))  # больше 26 кандидатов почти не бывает; берём последние
    marks = {}
    labeled = []
    for label, r in zip(LABELS, chat_cands.itertuples()):
        marks.setdefault(r.msg_index, []).append((r.start, r.end, label))
        labeled.append((label, r.Index))

    lines = []
    for i, m in enumerate(messages):
        text = m["text"]
        if i in marks:
            text = mark_message(text, marks[i])
        else:
            text = text[:MAX_MESSAGE_CHARS]
        lines.append(("Продавец: " if m["side"] else "Покупатель: ") + text)
    dialog = "\n".join(lines)[-MAX_DIALOG_CHARS:]

    present = [(label, idx) for label, idx in labeled if f"[{label}: " in dialog]
    options = ", ".join([NONE_LABEL] + [label for label, _ in present])
    text = f"{INSTRUCTION}\n\nКатегория: {vertical}\n\n{dialog}\n\nВарианты ответа: {options}"
    return text, present


def make_examples(df, cands, tokenizer):
    messages = df.set_index("chat_id")["messages"]
    targets = df.set_index("chat_id")["target"] if "target" in df else None
    examples = []
    for chat_id, c in cands.groupby("chat_id", sort=False):
        text, present = build_prompt(messages[chat_id], c["vertical"].iloc[0], c)
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                               tokenize=False, add_generation_prompt=True)
        labels = [NONE_LABEL] + [label for label, _ in present]
        positives = []
        if targets is not None:
            if targets[chat_id] == "NONE":
                positives = [0]
            else:
                positives = [j + 1 for j, (_, idx) in enumerate(present) if c.loc[idx, "cand"] == targets[chat_id]]
        examples.append({"prompt": prompt, "labels": labels, "rows": [idx for _, idx in present],
                         "positives": positives})
    return examples


def label_logits(model, tokenizer, prompt, label_ids, device):
    batch = tokenizer(prompt, return_tensors="pt").to(device)
    logits = model(**batch).logits[0, -1]
    return logits[label_ids].float()


def load_model(args, device):
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    # T4 не умеет bf16 и flash-attention 2: считаем в fp16 через sdpa
    kwargs = {"torch_dtype": torch.float16 if device.startswith("cuda") else torch.float32,
              "attn_implementation": "sdpa"}
    if not args.no_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(args.model, device_map={"": device}, **kwargs)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    for p in model.parameters():  # обучаемые веса LoRA держим в fp32, иначе fp16-оптимизатор нестабилен
        if p.requires_grad:
            p.data = p.data.float()
    return model, tokenizer


def train_fold(examples, args, device):
    model, tokenizer = load_model(args, device)
    label_id = {x: tokenizer.encode(x, add_special_tokens=False)[0] for x in LABELS + [NONE_LABEL]}

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    steps = len(examples) // args.accumulation
    if args.max_steps:
        steps = min(steps, args.max_steps)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.03 * steps), steps)

    model.train()
    random.shuffle(examples)
    total, bad, start_time = 0.0, 0, time.time()
    for i, ex in enumerate(examples[:steps * args.accumulation]):
        ids = [label_id[x] for x in ex["labels"]]
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
            logits = label_logits(model, tokenizer, ex["prompt"], ids, device)
        loss = torch.logsumexp(logits, 0) - torch.logsumexp(logits[ex["positives"]], 0)
        if torch.isfinite(loss):
            (loss / args.accumulation).backward()
            total += loss.item()
        else:
            bad += 1  # переполнение в fp16: пропускаем пример и считаем такие случаи
        if (i + 1) % args.accumulation == 0:
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step = (i + 1) // args.accumulation
            if step % 25 == 0 or step == steps:
                print(f"  [{device}] step {step}/{steps} loss {total / (i + 1 - bad):.4f} non-finite {bad} "
                      f"{(time.time() - start_time) / 60:.1f} min", flush=True)
    return model, tokenizer, label_id


def predict(model, tokenizer, label_id, examples, device):
    model.eval()
    rows, probas, p_none = [], [], []
    with torch.no_grad():
        for ex in examples:
            ids = [label_id[x] for x in ex["labels"]]
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
                p = torch.softmax(label_logits(model, tokenizer, ex["prompt"], ids, device), 0).cpu().numpy()
            rows += ex["rows"]
            probas += list(p[1:])
            p_none += [p[0]] * len(ex["rows"])
    return pd.DataFrame({"proba": probas, "p_none": p_none}, index=rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=None)
    parser.add_argument("--out", default="/kaggle/working" if os.path.exists("/kaggle") else "artifacts/llm")
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--accumulation", type=int, default=16)
    parser.add_argument("--folds-to-run", default="0,1,2,3,4")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-chats", type=int, default=None, help="только для быстрой проверки")
    parser.add_argument("--max-steps", type=int, default=None, help="только для быстрой проверки")
    parser.add_argument("--train-fraction", type=float, default=1.0, help="доля train фолда, для пилота")
    args = parser.parse_args()
    if args.data is None:
        args.data = os.path.dirname(glob.glob("/kaggle/input/**/train.csv", recursive=True)[0])

    random.seed(0)
    torch.manual_seed(0)
    os.makedirs(args.out, exist_ok=True)
    print("device", args.device, "model", args.model, flush=True)

    data = pd.concat([load_data(f"{args.data}/train.csv"), load_data(f"{args.data}/val.csv")], ignore_index=True)
    test = load_data(f"{args.data}/test.csv")
    if args.max_chats:
        data, test = data.sample(args.max_chats, random_state=0), test.head(args.max_chats // 3)
    cands = build_candidates(data)
    test_cands = build_candidates(test)
    fold = data["chat_id"].map(fold_of)
    keep = ["chat_id", "msg_index", "start", "cand"]

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    test_examples = make_examples(test, test_cands, tokenizer)

    for k in [int(x) for x in args.folds_to_run.split(",")]:
        print(f"fold {k} on {args.device}", flush=True)
        train_part, held_out = data[fold != k], data[fold == k]
        train_examples = make_examples(train_part, cands[cands["chat_id"].isin(train_part["chat_id"])], tokenizer)
        train_examples = [ex for ex in train_examples if ex["positives"]]
        train_examples = train_examples[:int(len(train_examples) * args.train_fraction)]
        print(f"train examples {len(train_examples)}", flush=True)
        model, tokenizer, label_id = train_fold(train_examples, args, args.device)

        held_cands = cands[cands["chat_id"].isin(held_out["chat_id"])]
        held_examples = make_examples(held_out, held_cands, tokenizer)
        oof = held_cands[keep].join(predict(model, tokenizer, label_id, held_examples, args.device))
        # кандидаты, не попавшие в промпт (~1%), остаются NaN: final.py усредняет только по моделям, которые их видели
        oof.to_csv(f"{args.out}/llm_oof_fold{k}.csv", index=False)

        test_pred = test_cands[keep].join(predict(model, tokenizer, label_id, test_examples, args.device))
        test_pred.to_csv(f"{args.out}/llm_test_fold{k}.csv", index=False)
        model.save_pretrained(f"{args.out}/adapter_fold{k}")
        print(f"fold {k} saved", flush=True)

        del model
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
