"""Обучение на прошлых днях, оценка и генерация обоих файлов ответа."""

from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd

from recsys.data import DATA, DAY, groups, prepare
from recsys.recommender import Recommender, lookup
from recsys.validation import evaluate, popularity_baseline, validation_queries

CACHE = Path("outputs/cache")
DAYS = (5, 4, 3, 2, 1)
BATCH_SIZE = 512


def training_data(folder):
    examples, labels, query_ids, sizes, days = [], [], [], [], []
    baseline = np.zeros(2)
    offset = 0
    start = perf_counter()
    for part, (ids, loc, log, _) in enumerate(groups(folder)):
        for day in DAYS:
            cutoff = -day * DAY
            validation = validation_queries(log, len(ids), cutoff)
            if validation is None:
                continue
            users, anchors, targets, counts = validation
            model = Recommender(log[log["time"] < cutoff], loc, cutoff)
            if day == 1:
                row, col = popularity_baseline(model, ids, users, anchors)
                y = np.isin(users[row] * len(ids) + col, targets)
                baseline += np.array(evaluate(y, -np.arange(len(y)), row, counts)) * len(users)

            row, col, x, names = model.features(users, anchors)
            examples.append(x)
            labels.append(np.isin(users[row] * len(ids) + col, targets))
            query_ids.append(row + offset)
            sizes.append(counts)
            days.extend([day] * len(users))
            offset += len(users)
        if part % 250 == 0:
            print(f"Groups {part}, queries {offset}, elapsed {perf_counter() - start:.1f}s", flush=True)

    days = np.asarray(days)
    print("Popularity NDCG@10 %.5f, Recall@100 %.5f" % tuple(baseline / (days == 1).sum()))
    return (np.concatenate(examples), np.concatenate(labels), np.concatenate(query_ids),
            np.concatenate(sizes), days, names)


def fit(x, y, query_ids, names):
    # Кандидаты одного запроса идут подряд. LambdaRank сравнивает пары только внутри него.
    sizes = np.bincount(query_ids)
    data = lgb.Dataset(x, y.astype(np.int32), group=sizes[sizes > 0], feature_name=names)
    params = dict(objective="lambdarank", lambdarank_truncation_level=13,
                  learning_rate=0.07, num_leaves=24, min_data_in_leaf=150, lambda_l2=2,
                  max_bin=127, deterministic=True, force_col_wise=True, seed=42, num_threads=6, verbosity=-1)
    return lgb.train(params, data, num_boost_round=200)


def train_and_validate(x, y, query_ids, counts, days, names):
    train = days[query_ids] > 1
    model = fit(x[train], y[train], query_ids[train], names)
    scores = model.predict(x[~train], num_threads=6)
    valid = days == 1
    local_ids = valid.cumsum()[query_ids[~train]] - 1
    raw_ndcg, _ = evaluate(y[~train], x[~train, 0], local_ids, counts[valid])
    ndcg, recall = evaluate(y[~train], scores, local_ids, counts[valid])
    print(f"Before ranking: NDCG@10 {raw_ndcg:.5f}")
    print(f"Validation ({valid.sum()} queries): NDCG@10 {ndcg:.5f}, Recall@100 {recall:.5f}")
    # При предсказании доступны также метки последнего полного дня.
    return fit(x, y, query_ids, names)


def recommend(model, ranker, ids, users, anchors):
    row, col, x, _ = model.features(users, anchors)
    scores = ranker.predict(x, num_threads=4 if len(x) > 5000 else 1) if len(x) else np.empty(0)
    # При равенстве оценок сохраняем порядок отбора кандидатов, как при валидации.
    order = np.lexsort((-scores, row))
    lengths = np.bincount(row, minlength=len(users))
    starts = lengths.cumsum() - lengths
    top = order[np.arange(len(order)) - np.repeat(starts, lengths) < 10]
    selected = col[top]
    selected_users = users[row[top]]
    if np.any(selected == anchors[row[top]]) or lookup(model.contacts, selected_users, selected).any():
        raise ValueError("В выдаче есть опорное объявление или пара с перепиской")
    available = len(ids) - 1 - np.diff(model.contacts.indptr)[users] + lookup(model.contacts, users, anchors)
    sizes = np.minimum(lengths, 10)
    if not np.array_equal(sizes, np.minimum(available, 10)):
        raise ValueError("Пропущены допустимые объявления")
    result = []
    for items in np.split(ids[selected], sizes.cumsum()[:-1]):
        if len(set(items)) != len(items):
            raise ValueError("Повторяющиеся объявления в ответе")
        result.append(" ".join(map(str, items.tolist())))
    return result


def predict(folder, ranker):
    extra = pd.read_parquet(DATA / "requests_extra.parquet", columns=["request_id"])
    answers = np.full(len(extra), None, dtype=object)
    start = perf_counter()
    for part, (ids, loc, log, queries) in enumerate(groups(folder)):
        if queries.empty:
            continue
        model = Recommender(log, loc, 0)
        for pos in range(0, len(queries), BATCH_SIZE):
            batch = queries.iloc[pos:pos + BATCH_SIZE]
            answers[batch.index] = recommend(model, ranker, ids, batch.user.to_numpy(), batch["item"].to_numpy())
        if part % 250 == 0:
            print(f"Predicted {part} groups in {perf_counter() - start:.1f}s", flush=True)
    extra["item_ids"] = answers
    main = pd.read_parquet(DATA / "requests.parquet", columns=["request_id"])
    main = main.merge(extra, how="left", on="request_id", validate="one_to_one")
    return main, extra


def save(main, extra):
    for frame, name in [(main, "answer.csv"), (extra, "answer_extra.csv")]:
        if frame.isna().any().any() or not frame.request_id.is_unique:
            raise ValueError(f"{name}: пропуски или дубликаты запросов")
        temp = Path("outputs") / name
        frame.to_csv(temp, index=False, encoding="utf-8", lineterminator="\n")
        size = temp.stat().st_size
        if name == "answer.csv" and size > 5_000_000:
            raise ValueError("answer.csv превышает 5 МБ")
        print(f"{name}: {len(frame)} rows, {size} bytes")
    for name in ("answer.csv", "answer_extra.csv"):
        (Path("outputs") / name).replace(name)


def main():
    start = perf_counter()
    prepare(CACHE)
    print(f"Prepared data in {perf_counter() - start:.1f}s")
    ranker = train_and_validate(*training_data(CACHE))
    save(*predict(CACHE, ranker))
    print(f"Done in {perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
