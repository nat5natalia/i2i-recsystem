"""Временная валидация. Все индексы здесь локальны для одной группы каталога."""

import numpy as np

from .data import DAY, MESSAGE, VIEW

DISCOUNT = 1 / np.log2(np.arange(2, 12))
IDCG = np.r_[0, DISCOUNT.cumsum()]


def popularity_baseline(model, ids, buyers, anchors):
    """Ранжируем по популярности и применяем те же фильтры, что в основной модели."""
    best = np.lexsort((ids, -model.baseline))
    rows, items = [], []
    for row, (user, anchor) in enumerate(zip(buyers, anchors)):
        blocked = set(model.contacts[user].indices)
        blocked.add(anchor)
        top = [i for i in best[:100 + len(blocked)] if i not in blocked][:100]
        rows.extend([row] * len(top))
        items.extend(top)
    return np.asarray(rows, dtype=int), np.asarray(items, dtype=int)


def validation_queries(log, n_items, cutoff):
    """По одному последнему просмотру за 6 часов на покупателя в этой группе."""
    u, i, t, e = (log[name] for name in ("user", "item", "time", "event"))
    views = np.flatnonzero((e == VIEW) & (t >= cutoff - DAY // 4) & (t < cutoff))
    messages = np.flatnonzero((e == MESSAGE) & (t >= cutoff) & (t < cutoff + DAY))
    if not len(views) or not len(messages):
        return None

    # При совпадении времён фиксируем порядок по индексу в каталоге.
    order = views[np.lexsort((i[views], -t[views]))]
    users, first = np.unique(u[order], return_index=True)
    anchors = i[order[first]]
    matches = np.isin(u[messages], users)
    rows = messages[matches]
    rows = rows[i[rows] != anchors[np.searchsorted(users, u[rows])]]
    past = (e == MESSAGE) & (t < cutoff)
    blocked = u[past].astype(np.int64) * n_items + i[past]
    targets = np.setdiff1d(u[rows].astype(np.int64) * n_items + i[rows], blocked)
    if not len(targets):
        return None

    # Будущие сообщения дают метки для обучения и оценки на запросах с непустой целью.
    buyers, counts = np.unique(targets // n_items, return_counts=True)
    return buyers, anchors[np.searchsorted(users, buyers)], targets, counts


def evaluate(labels, scores, groups, counts):
    """Макросредние по запросам. В знаменателе все цели, включая потерянные при поиске."""
    order = np.lexsort((-scores, groups))
    lengths = np.bincount(groups, minlength=len(counts))
    positions = np.arange(len(order)) - np.repeat(lengths.cumsum() - lengths, lengths)
    hits = labels[order].astype(bool)
    top = hits & (positions < 10)
    dcg = np.bincount(groups[order[top]], DISCOUNT[positions[top]], minlength=len(counts))
    found = np.bincount(groups[order[hits & (positions < 100)]], minlength=len(counts))
    return (dcg / IDCG[np.minimum(counts, 10)]).mean(), (found / counts).mean()
