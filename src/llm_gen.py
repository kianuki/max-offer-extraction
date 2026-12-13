"""LLM генерирует ответ текстом: по диалогу модель пишет цену ровно как в сообщении покупателя или NONE.

QLoRA (4 бита), одна эпоха, лосс только на токенах ответа. Чтобы не считать логиты по всему словарю
(150 тыс. токенов на каждую позицию не помещаются в память T4), lm_head применяем только к позициям ответа.

Уверенность: p_none - вероятность того, что первый токен ответа - начало "NONE"; proba - вероятность
всего сгенерированного ответа. Ответ, которого нет в репликах покупателя, заменяем на NONE.
Выход в формате извлекающей модели (chat_id, span, proba, p_none), те же 5 фолдов по train+val.

Полный запуск: см. run.py (я обучала на Kaggle T4).
Локальная проверка на CPU: python src/llm_gen.py --data data --out artifacts/llm_gen_smoke \
    --model Qwen/Qwen2.5-0.5B-Instruct --no-4bit --max-chats 40 --folds-to-run 0 --max-steps 3
"""
import argparse
import glob
import math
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

from utils import fold_of, load_data

MAX_DIALOG_TOKENS = 1200  # длинный диалог: оставляем треть с начала и остальное с конца
MAX_ANSWER_TOKENS = 20

SYSTEM = (
    "Ты извлекаешь из чата Авито максимальную цену, за которую покупатель готов купить товар или услугу: "
    "его предложение, бюджет или сумму, которую он считает приемлемой. Если цен несколько, бери самую высокую, "
    "из диапазона - верхнюю границу. Предложение покупателя считается, даже если продавец отказал. "
    "Цены продавца, сумма скидки, доставка и доплата при обмене не считаются. Верни цену ровно так, "
    "как она написана в сообщении покупателя (без слов «за», «до», «максимум» и завершающего «?»), "
    "или NONE, если такой цены нет."
)


def dialog_text(messages, tokenizer):
    text = "\n".join(("Продавец: " if m["side"] else "Покупатель: ") + m["text"].strip() for m in messages)
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) > MAX_DIALOG_TOKENS:
        head = MAX_DIALOG_TOKENS // 3
        text = tokenizer.decode(ids[:head]) + "\n...\n" + tokenizer.decode(ids[-(MAX_DIALOG_TOKENS - head):])
    return text


def prompt_ids(messages, vertical, tokenizer):
    chat = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Категория: {vertical}\n\nЧат:\n{dialog_text(messages, tokenizer)}\n\nОтвет:"}]
    text = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def make_examples(df, tokenizer, with_answer):
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    examples = []
    for chat_id, vertical, messages, target in zip(df["chat_id"], df["vertical"], df["messages"],
                                                   df["target"] if with_answer else [None] * len(df)):
        ex = {"chat_id": chat_id, "prompt": prompt_ids(messages, vertical, tokenizer), "messages": messages}
        if with_answer:
            ex["answer"] = tokenizer(target, add_special_tokens=False)["input_ids"] + [end_id]
        examples.append(ex)
    return examples


def base_model(args, device):
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # T4 не умеет bf16 и flash-attention 2: считаем в fp16 через sdpa
    kwargs = {"torch_dtype": torch.float16 if device.startswith("cuda") else torch.float32,
              "attn_implementation": "sdpa"}
    if not args.no_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(args.model, device_map={"": device}, **kwargs)
    return model, tokenizer


def load_model(args, device):
    model, tokenizer = base_model(args, device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    for p in model.parameters():  # обучаемые веса LoRA держим в fp32, иначе fp16-оптимизатор нестабилен
        if p.requires_grad:
            p.data = p.data.float()
    return model, tokenizer


def load_adapter(args, path, device):
    """Базовая модель с готовым адаптером LoRA - для предсказаний без обучения."""
    from peft import PeftModel
    model, tokenizer = base_model(args, device)
    return PeftModel.from_pretrained(model, path), tokenizer


def train_batches(examples, batch_size, pad_id):
    """Батчи из примеров похожей длины (меньше паддинга), порядок батчей случайный."""
    order = sorted(range(len(examples)), key=lambda i: len(examples[i]["prompt"]) + len(examples[i]["answer"]))
    batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    random.shuffle(batches)
    for batch in batches:
        seqs = [examples[i]["prompt"] + examples[i]["answer"] for i in batch]
        n = max(len(s) for s in seqs)
        ids = torch.full((len(batch), n), pad_id)
        labels = torch.full((len(batch), n), -100)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for j, i in enumerate(batch):
            p, a = examples[i]["prompt"], examples[i]["answer"]
            ids[j, :len(p) + len(a)] = torch.tensor(p + a)
            labels[j, len(p):len(p) + len(a)] = torch.tensor(a)
            mask[j, :len(p) + len(a)] = 1
        yield ids, mask, labels


def train_fold(examples, args, device):
    model, tokenizer = load_model(args, device)
    causal_lm = model.base_model.model  # Qwen...ForCausalLM внутри обёртки LoRA
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps = math.ceil(len(examples) / args.batch_size) // args.accumulation
    if args.max_steps:
        steps = min(steps, args.max_steps)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.03 * steps), steps)
    use_fp16 = device.startswith("cuda")
    scaler = torch.amp.GradScaler(enabled=use_fp16)

    model.train()
    start_time, step, running, bad = time.time(), 0, None, 0
    for i, (ids, mask, labels) in enumerate(train_batches(examples, args.batch_size, tokenizer.pad_token_id)):
        ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_fp16):
            hidden = causal_lm.model(input_ids=ids, attention_mask=mask).last_hidden_state
            # позиция t предсказывает токен t+1; берём только позиции, где следующий токен - ответ
            answer = labels[:, 1:] != -100
            logits = causal_lm.lm_head(hidden[:, :-1][answer]).float()
            loss = torch.nn.functional.cross_entropy(logits, labels[:, 1:][answer])
        if not torch.isfinite(loss):
            bad += 1  # переполнение в fp16: пропускаем батч и считаем такие случаи
            continue
        scaler.scale(loss / args.accumulation).backward()
        running = loss.item() if running is None else 0.98 * running + 0.02 * loss.item()

        if (i + 1) % args.accumulation == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()
            step += 1
            hours = (time.time() - start_time) / 3600
            if step % 25 == 0 or step == steps:
                print(f"  [{device}] step {step}/{steps} loss {running:.4f} non-finite {bad} {hours * 60:.0f} min",
                      flush=True)
            if step >= steps:
                break
            if hours > args.train_hours:  # запас времени на предсказания в лимите сессии Kaggle
                print(f"  [{device}] time budget hit at step {step}/{steps}", flush=True)
                break
    return model, tokenizer


def ground(answer, messages):
    """Ответ модели -> точный фрагмент из реплик покупателя или NONE."""
    answer = answer.strip()
    if not answer or answer.upper() == "NONE":
        return "NONE"
    buyer = [m["text"] for m in messages if not m["side"]]
    for variant in [answer, answer.rstrip("?").strip()]:
        if variant and any(variant in text for text in buyer):
            return variant
    return "NONE"  # такого фрагмента у покупателя нет - не выдумываем


def predict(model, tokenizer, examples, device, batch_size=16):
    model.eval()
    model.config.use_cache = True
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    none_id = tokenizer("NONE", add_special_tokens=False)["input_ids"][0]
    order = np.argsort([len(ex["prompt"]) for ex in examples])
    rows = {}
    b, step = 0, 0
    with torch.no_grad():
        while b < len(order):
            # длинные промпты - меньшим батчем: на T4 sdpa строит полную матрицу внимания
            longest = len(examples[order[min(b + batch_size, len(order)) - 1]]["prompt"])
            size = max(1, min(batch_size, batch_size * 600 // longest))
            batch = [examples[i] for i in order[b:b + size]]
            n = max(len(ex["prompt"]) for ex in batch)
            ids = torch.full((len(batch), n), tokenizer.pad_token_id)
            mask = torch.zeros((len(batch), n), dtype=torch.long)
            for j, ex in enumerate(batch):  # для генерации паддинг слева
                ids[j, n - len(ex["prompt"]):] = torch.tensor(ex["prompt"])
                mask[j, n - len(ex["prompt"]):] = 1
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
                out = model.generate(input_ids=ids.to(device), attention_mask=mask.to(device),
                                     max_new_tokens=MAX_ANSWER_TOKENS, do_sample=False, output_scores=True,
                                     return_dict_in_generate=True, eos_token_id=end_id,
                                     pad_token_id=tokenizer.pad_token_id)
            log_probs = [torch.log_softmax(s.float(), -1) for s in out.scores]
            generated = out.sequences[:, n:]
            for j, ex in enumerate(batch):
                tokens, log_p = [], 0.0
                for t in range(generated.shape[1]):
                    token = generated[j, t].item()
                    if token in (end_id, tokenizer.pad_token_id):
                        break
                    tokens.append(token)
                    log_p += log_probs[t][j, token].item()
                generated_text = tokenizer.decode(tokens)
                span = ground(generated_text, ex["messages"])
                rows[ex["chat_id"]] = {"span": span, "proba": math.exp(log_p) if span != "NONE" else 0.0,
                                       "p_none": math.exp(log_probs[0][j, none_id].item()),
                                       "generated": generated_text}  # сырой ответ: видно, сколько выдумано
            if step % 50 == 0:
                print(f"  [{device}] predicted {b + len(batch)}/{len(examples)}", flush=True)
            b += len(batch)
            step += 1
    result = pd.DataFrame.from_dict(rows, orient="index").rename_axis("chat_id").reset_index()
    return result.set_index("chat_id").loc[[ex["chat_id"] for ex in examples]].reset_index()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=None)
    parser.add_argument("--out", default="/kaggle/working" if os.path.exists("/kaggle") else "artifacts/llm_gen")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accumulation", type=int, default=4)
    parser.add_argument("--train-hours", type=float, default=7.0, help="после этого обучение останавливается")
    parser.add_argument("--folds-to-run", default="0,1,2,3,4")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-chats", type=int, default=None, help="только для быстрой проверки")
    parser.add_argument("--max-steps", type=int, default=None, help="только для быстрой проверки")
    parser.add_argument("--adapters", default=None, help="папка с готовыми adapter_fold{k}: без обучения, только предсказания")
    args = parser.parse_args()
    if args.data is None:
        args.data = os.path.dirname(glob.glob("/kaggle/input/**/train.csv", recursive=True)[0])

    os.makedirs(args.out, exist_ok=True)
    print("device", args.device, "model", args.model, flush=True)

    data = pd.concat([load_data(f"{args.data}/train.csv"), load_data(f"{args.data}/val.csv")], ignore_index=True)
    test = load_data(f"{args.data}/test.csv")
    if args.max_chats:
        data, test = data.sample(args.max_chats, random_state=0), test.head(args.max_chats // 3)
    fold = data["chat_id"].map(fold_of)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    test_examples = make_examples(test, tokenizer, with_answer=False)

    for k in [int(x) for x in args.folds_to_run.split(",")]:
        random.seed(args.seed + k)  # свой сид на фолд: результат не зависит от того, какие фолды считались до него
        torch.manual_seed(args.seed + k)
        print(f"fold {k} on {args.device}", flush=True)
        if args.adapters:
            model, tokenizer = load_adapter(args, f"{args.adapters}/adapter_fold{k}", args.device)
        else:
            train_examples = make_examples(data[fold != k], tokenizer, with_answer=True)
            print(f"train examples {len(train_examples)}, mean tokens "
                  f"{np.mean([len(ex['prompt']) + len(ex['answer']) for ex in train_examples]):.0f}", flush=True)
            model, tokenizer = train_fold(train_examples, args, args.device)
            model.save_pretrained(f"{args.out}/adapter_fold{k}")
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()  # освобождаем память после обучения, иначе длинные чаты не влезают

        held_examples = make_examples(data[fold == k], tokenizer, with_answer=False)
        predict(model, tokenizer, held_examples, args.device).to_csv(
            f"{args.out}/llm_gen_chat_oof_fold{k}.csv", index=False)
        predict(model, tokenizer, test_examples, args.device).to_csv(
            f"{args.out}/llm_gen_chat_test_fold{k}.csv", index=False)
        print(f"fold {k} saved", flush=True)

        del model
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
