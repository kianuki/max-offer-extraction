"""Финальная сборка: логрег + модель "есть ли цена" + ранжирующий кросс-энкодер (listwise.py)
+ выбор границ фрагмента (span.py).

Пороги и вес кросс-энкодера для каждой вертикали подбираются на out-of-fold предсказаниях по train+val
(те же 5 фолдов, что в listwise.py). Качество оцениваем вложенно: для фолда k всё подбираем на остальных.

Запуск: python src/final.py --data data --listwise artifacts --out answer.csv
Ансамбль основ: --listwise artifacts artifacts/xlmr (оценки усредняются)
"""
import argparse

import numpy as np
import pandas as pd

from presence import presence_proba, train_presence
from ranker import best_per_chat, build_candidates, predict_proba, train_model
from span import fix_spans, train_span_model
from utils import VERTICALS, f1, fold_of, load_data, save_answer

WEIGHTS = [0, 0.25, 0.5, 0.75, 1]
THRESHOLDS = np.arange(0.05, 0.95, 0.01)


def lr_and_presence(train, df):
    """Вероятность логрега для каждого кандидата df и вероятность "цена есть" для каждого чата df."""
    ranker = train_model(build_candidates(train))
    cands = build_candidates(df)
    cands["lr"] = predict_proba(ranker, cands)
    presence = pd.Series(presence_proba(train_presence(train), df), index=df["chat_id"].values)
    return cands, presence


def add_ce(cands, paths):
    """Оценка кросс-энкодера и его P(NONE); если файлов несколько (ансамбль основ) - среднее."""
    probas, p_nones = [], []
    for path in paths:
        ce = pd.read_csv(path, dtype={"chat_id": str})[["chat_id", "msg_index", "start", "proba", "p_none"]]
        merged = cands.merge(ce, on=["chat_id", "msg_index", "start"], how="left", indicator=True)
        assert (merged["_merge"] == "both").all(), f"кандидаты не совпали с файлом {path}"
        probas.append(merged["proba"].values)
        p_nones.append(merged["p_none"].values)
    # NaN - модель не видела кандидата (LLM обрезает длинные диалоги): усредняем по остальным
    cands = cands.copy()
    cands["ce"] = np.nanmean(probas, axis=0)
    cands["p_none"] = np.nanmean(p_nones, axis=0)
    assert cands["ce"].notna().all()
    return cands


def load_extractive(paths, df, n_models):
    """Ответ извлекающей модели для каждого чата df: лучший фрагмент, его вероятность и P(NONE).
    На test каждый из n_models фолдов дал свой ответ: вероятности фрагментов суммируем по тексту и делим на n_models."""
    ext = pd.concat([pd.read_csv(p, dtype={"chat_id": str}, keep_default_na=False) for p in paths])
    by_text = (ext.groupby(["chat_id", "span"])["proba"].sum() / n_models).reset_index()
    best = by_text.sort_values("proba", ascending=False).drop_duplicates("chat_id").set_index("chat_id")
    p_none = ext.groupby("chat_id")["p_none"].mean()
    result = pd.DataFrame({"span": best["span"], "proba": best["proba"], "p_none": p_none}).loc[df["chat_id"]]
    assert result["p_none"].notna().all(), "у извлекающей модели нет ответа для части чатов"
    return result


def scheme_tables(large, cands, ext, ext_threshold=None):
    """Три схемы ответа для каждого чата:
    large - лучший кандидат кросс-энкодера; ext - свой ответ извлекающей модели;
    comp - P(цена есть) как среднее двух моделей, выбор кандидата от large,
           а фрагмент вне regex-кандидатов от ext, если она в нём увереннее
           (или, если задан ext_threshold, если её вероятность выше этого порога)."""
    p_none_large = large["chat_id"].map(cands.groupby("chat_id")["p_none"].first()).fillna(1.0).values
    cand_texts = cands.groupby("chat_id")["cand"].agg(set)

    ext_table = large[["chat_id", "vertical", "target"]].copy()
    ext_table["cand"] = ext["span"].values
    ext_table["proba"] = ext["proba"].values
    ext_table["score"] = ext_table["proba"]

    comp = large.copy()
    price = ((1 - ext["p_none"].values) + (1 - p_none_large)) / 2
    proba = np.where(large["cand"] == "NONE", 0.0, price * large["proba"] / np.clip(1 - p_none_large, 1e-6, None))
    outside = np.array([s != "NONE" and s not in cand_texts.get(c, set()) for c, s in zip(large["chat_id"], ext["span"])])
    if ext_threshold is None:
        use_ext = outside & (ext["proba"].values > proba)
    else:
        use_ext = outside & (ext["proba"].values > ext_threshold)
    comp["cand"] = np.where(use_ext, ext["span"].values, comp["cand"].values)
    comp["proba"] = np.where(use_ext, ext["proba"].values, proba)
    comp["score"] = comp["proba"]

    return {"large": large, "ext": ext_table, "comp": comp}


def chat_table(cands, presence, df, w):
    c = cands.copy()
    c["proba"] = w * c["ce"] + (1 - w) * c["lr"]
    table = best_per_chat(df, c)
    table["score"] = (table["proba"] + presence.loc[table["chat_id"]].values) / 2
    table["target"] = df["target"].values if "target" in df else "NONE"
    return table.reset_index(drop=True)


def tune(tables, mask, vertical, weights, window=0.0):
    """Лучшие вес и порог для вертикали на строках mask.
    window > 0: F1 каждого порога усредняем по соседним порогам ±window, чтобы не попасть на острый пик."""
    k = int(round(window / 0.01))
    best = (-1, None, None)
    for w in weights:
        part = tables[w][mask & (tables[w]["vertical"] == vertical).values]
        scores = [f1(np.where(part["score"] >= t, part["cand"], "NONE"), part["target"]) for t in THRESHOLDS]
        smooth = [np.mean(scores[max(0, i - k):i + k + 1]) for i in range(len(scores))]
        i = int(np.argmax(smooth))
        if smooth[i] > best[0]:
            best = (smooth[i], w, THRESHOLDS[i])
    return best[1], best[2]


def predict_with(tables, params):
    """params: вертикаль -> (вес, порог)."""
    pred = np.array(["NONE"] * len(next(iter(tables.values()))), dtype=object)
    for v, (w, t) in params.items():
        rows = (tables[w]["vertical"] == v).values
        part = tables[w][rows]
        pred[rows] = np.where(part["score"] >= t, part["cand"], "NONE")
    return pred


def nested_oof(tables, folds, weights, window=0.0):
    """Для каждого фолда вес и порог подбираем на остальных фолдах. Возвращает честные предсказания."""
    pred = np.array(["NONE"] * len(folds), dtype=object)
    for k in sorted(set(folds)):
        params = {v: tune(tables, folds != k, v, weights, window) for v in VERTICALS}
        pred[folds == k] = predict_with(tables, params)[folds == k]
    return pred


def report(name, table, pred):
    scores = {v: f1(pred[(table["vertical"] == v).values], table["target"][table["vertical"] == v]) for v in VERTICALS}
    scores["macro"] = np.mean(list(scores.values()))
    print(f"{name}: " + "  ".join(f"{k}={v:.3f}" for k, v in scores.items()))


def bootstrap_delta(table, pred_a, pred_b, n=2000):
    rng = np.random.default_rng(0)
    deltas = {v: [] for v in VERTICALS + ["macro"]}
    for _ in range(n):
        per = {}
        for v in VERTICALS:
            idx = np.flatnonzero((table["vertical"] == v).values)
            s = rng.choice(idx, len(idx), replace=True)
            target = table["target"].values[s]
            per[v] = f1(pred_b[s], target) - f1(pred_a[s], target)
        per["macro"] = np.mean([per[v] for v in VERTICALS])
        for k in per:
            deltas[k].append(per[k])
    for k, d in deltas.items():
        d = np.array(d)
        print(f"  {k:10s} {d.mean():+.4f}  95% CI [{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}]"
              f"  P(>0)={np.mean(d > 0):.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--listwise", nargs="+", default=["artifacts"],
                        help="папки с listwise_oof.csv и listwise_test.csv; несколько - усредняем")
    parser.add_argument("--extractive", default=None,
                        help="папка с extractive_chat_oof_fold*.csv и extractive_chat_test_fold*.csv")
    parser.add_argument("--window", type=float, default=0.05, help="сглаживание F1 по соседним порогам")
    parser.add_argument("--out", default="answer.csv")
    args = parser.parse_args()

    data = pd.concat([load_data(f"{args.data}/train.csv"), load_data(f"{args.data}/val.csv")], ignore_index=True)
    test = load_data(f"{args.data}/test.csv")
    folds = data["chat_id"].map(fold_of).values

    # out-of-fold логрег и "есть ли цена" по тем же фолдам, что у кросс-энкодера
    cands_parts, presence_parts = [], []
    for k in range(5):
        print(f"fold {k}", flush=True)
        c, p = lr_and_presence(data[folds != k], data[folds == k])
        cands_parts.append(c)
        presence_parts.append(p)
    cands = add_ce(pd.concat(cands_parts, ignore_index=True), [f"{d}/listwise_oof.csv" for d in args.listwise])
    presence = pd.concat(presence_parts)
    tables = {w: chat_table(cands, presence, data, w) for w in WEIGHTS}

    # границы фрагмента: модель для фолда k обучаем на остальных фолдах
    cands["fold"] = cands["chat_id"].map(dict(zip(data["chat_id"], folds)))
    for k in range(5):
        span_model = train_span_model(data[folds != k], cands[cands["fold"] != k])
        for w in WEIGHTS:
            rows = folds == k
            tables[w].loc[rows, "cand"] = fix_spans(span_model, tables[w][rows], data)

    keys = WEIGHTS
    if args.extractive:
        ext = load_extractive([f"{args.extractive}/extractive_chat_oof_fold{k}.csv" for k in range(5)], data, 1)
        tables = scheme_tables(tables[1], cands, ext)
        keys = list(tables)

    print("nested out-of-fold on train+val:")
    # для сравнения: без кросс-энкодера (только логрег), а с извлекающей моделью - только large
    base = tables[0] if 0 in tables else tables["large"]
    pred_base = nested_oof({"base": base}, folds, ["base"], args.window)
    pred = nested_oof(tables, folds, keys, args.window)
    report("  baseline", data, pred_base)
    report("  final   ", data, pred)
    print("paired bootstrap, final minus baseline:")
    bootstrap_delta(data, pred_base, pred)
    oof = data[["chat_id", "vertical", "target"]].assign(pred_base=pred_base, pred=pred)
    oof.to_csv(f"{args.listwise[0]}/final_oof.csv", index=False)

    params = {v: tune(tables, np.ones(len(data), dtype=bool), v, keys, args.window) for v in VERTICALS}
    print("final scheme and threshold by vertical:", {v: (w, round(t, 2)) for v, (w, t) in params.items()})

    test_cands, test_presence = lr_and_presence(data, test)
    test_cands = add_ce(test_cands, [f"{d}/listwise_test.csv" for d in args.listwise])
    test_tables = {w: chat_table(test_cands, test_presence, test, w) for w in WEIGHTS}
    span_model = train_span_model(data, cands)
    for w in WEIGHTS:
        test_tables[w]["cand"] = fix_spans(span_model, test_tables[w], test)
    if args.extractive:
        ext = load_extractive([f"{args.extractive}/extractive_chat_test_fold{k}.csv" for k in range(5)], test, 5)
        test_tables = scheme_tables(test_tables[1], test_cands, ext)
    test["pred"] = predict_with(test_tables, params)
    save_answer(test, "pred", args.out)


if __name__ == "__main__":
    main()
