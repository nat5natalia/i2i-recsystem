"""Поиск кандидатов и признаки для одной микрокатегории в одном регионе."""

import numpy as np
from scipy.sparse import csr_matrix

from .data import DAY, FAVORITE, MESSAGE, VIEW

CANDIDATE_LIMIT = 100


def view_transitions(past, n_items):
    """Число переходов A → B между соседними просмотрами за полчаса в одной группе."""
    views = past[past["event"] == VIEW]
    views = views[np.lexsort((views["time"], views["user"]))]
    prev, nxt = views[:-1], views[1:]
    gap = nxt["time"] - prev["time"]
    # При совпадении времени порядок двух просмотров неизвестен.
    keep = ((prev["user"] == nxt["user"]) & (prev["item"] != nxt["item"])
            & (gap > 0) & (gap <= 30 * 60))
    return csr_matrix((np.ones(keep.sum(), dtype=np.float32),
                       (prev["item"][keep], nxt["item"][keep])), shape=(n_items, n_items))


def top_k(matrix, k):
    """Индексы положительных элементов с наибольшим весом в каждой строке CSR."""
    selected = []
    sizes = []
    for left, right in zip(matrix.indptr[:-1], matrix.indptr[1:]):
        values = matrix.data[left:right]
        idx = np.flatnonzero(values > 0)
        idx = idx[np.argsort(-values[idx], kind="stable")[:k]]
        selected.append(left + idx)
        sizes.append(len(idx))
    pos = np.concatenate(selected)
    return np.repeat(np.arange(len(sizes)), sizes), matrix.indices[pos], matrix.data[pos]


def normalize(matrix):
    maximum = matrix.max(axis=1).toarray().ravel()
    return matrix.multiply((1 / np.maximum(maximum, 1e-8))[:, None]).tocsr()


def lookup(matrix, row, col):
    return np.asarray(matrix[row, col]).ravel() if len(row) else np.empty(0, dtype=matrix.dtype)


def popularity_pool(score, locations, anchors, limits):
    """Региональный и локальный топы с отдельным лимитом для каждого запроса."""
    def select(queries, ranked):
        sizes = np.minimum(limits[queries], len(ranked))
        rows = np.repeat(queries, sizes)
        # Номер позиции в топе начинается с нуля для каждого запроса.
        positions = np.arange(len(rows)) - np.repeat(sizes.cumsum() - sizes, sizes)
        return rows, ranked[positions]

    n = len(score)
    row, col = select(np.arange(len(anchors)), np.argsort(-score, kind="stable"))
    base = csr_matrix((score[col], (row, col)), shape=(len(anchors), n))
    if locations.min() == locations.max():
        return normalize(base)

    local = []
    for location in np.unique(locations[anchors]):
        items = np.flatnonzero(locations == location)
        items = items[np.argsort(-score[items], kind="stable")]
        queries = np.flatnonzero(locations[anchors] == location)
        local.append(select(queries, items))
    row, col = (np.concatenate(part) for part in zip(*local))
    nearby = csr_matrix((score[col], (row, col)), shape=base.shape)
    return normalize(base) + normalize(nearby)


class Recommender:
    """Индекс строится только по событиям, доступным до общей отсечки."""

    def __init__(self, past, locations, cutoff):
        self.locations = locations
        n = len(locations)
        u, i = past["user"], past["item"]
        event = past["event"]
        age = cutoff - past["time"]
        if np.any(age <= 0):
            raise ValueError("В признаки попали события на границе среза или после неё")
        # Соседние строки одной пары (user, item) объединяем в одно ребро графа.
        starts = np.r_[0, 1 + np.flatnonzero((u[1:] != u[:-1]) | (i[1:] != i[:-1]))]
        buyer, item = u[starts], i[starts]
        counts = np.diff(np.r_[starts, len(i)])
        recent = np.minimum.reduceat(age, starts)
        first = np.maximum.reduceat(age, starts)
        fav = np.add.reduceat(event == FAVORITE, starts)
        msg = np.logical_or.reduceat(event == MESSAGE, starts)
        fav_age = np.minimum.reduceat(np.where(event == FAVORITE, age, 30 * DAY), starts)
        self.pairs = dict(events=counts, favorites=fav, last=recent, first=first, favorite_age=fav_age)
        self.degree = np.bincount(buyer)
        shape = (len(self.degree), n)
        ptr = np.r_[0, self.degree.cumsum()].astype(np.int32)

        def sparse(values):
            return csr_matrix((values, item, ptr), shape=shape)

        self.index = sparse(np.arange(1, len(item) + 1, dtype=np.int32))
        self.contacts = csr_matrix((np.ones(msg.sum(), np.float32), (buyer[msg], item[msg])), shape=shape)

        def freq(mask):
            return np.bincount(i[mask], minlength=n)

        volume = np.bincount(i, minlength=n)
        users = np.bincount(item, minlength=n)
        messages = freq(event == MESSAGE)
        favorites = freq(event == FAVORITE)
        day = freq(age <= DAY)
        week = freq(age <= 7 * DAY)
        fresh = freq((event == MESSAGE) & (age <= 3 * DAY))
        hour = freq(age <= 3600)
        six_hours = freq(age <= DAY // 4)
        daily_messages = freq((event == MESSAGE) & (age <= DAY))
        daily_favorites = freq((event == FAVORITE) & (age <= DAY))
        last = np.full(n, 30 * DAY)
        oldest = np.zeros(n, dtype=np.int32)
        np.minimum.at(last, item, recent)
        np.maximum.at(oldest, item, first)
        self.baseline = volume + 10 * messages
        self.pop = (0.25 + 0.03 * volume + 0.15 * favorites + messages + 0.2 * week
                    + 2 * day + 6 * fresh + 3 * six_hours + 8 * daily_messages).astype(np.float32)
        self.stats = dict(volume=volume, buyers=users, favorites_total=favorites, messages=messages,
                          day=day, week=week, recent_messages=fresh, last_event=last,
                          hour=hour, six_hours=six_hours, daily_messages=daily_messages,
                          daily_favorites=daily_favorites, daily_rate=(daily_messages + 0.1) / (day + 5),
                          age=oldest, conversion=(messages + 0.5) / (users + 20),
                          trend=(day + 1) / (week + 7), popularity=self.pop)

        # Для перехода item -> пользователь -> item уменьшаем вес очень активных покупателей.
        strength = (1 + 0.4 * np.log(counts) + 0.8 * (fav > 0) + 1.5 * msg)
        weight = strength * (0.3 + np.exp(-recent / (12 * DAY)))
        self.graph = sparse((weight / np.sqrt(5 + self.degree[buyer])).astype(np.float32))
        self.reverse = self.graph.T.tocsr()
        self.idf = (1 / np.sqrt(5 + users)).astype(np.float32)
        self.transitions = view_transitions(past, n)

    def neighbors(self, profile, buyers):
        # Для общих объявлений покупатель не должен быть собственным соседом.
        links = (profile @ self.reverse).tocoo()
        links.data[links.col == buyers[links.row]] = 0
        row, col, strength = top_k(links.tocsr(), 120)
        return csr_matrix((strength, (row, col)), shape=links.shape)

    def candidates(self, buyers, anchors):
        history = self.index[buyers]
        idx = history.data - 1
        recent = self.pairs["last"][idx]
        fav = self.pairs["favorites"][idx]
        weight = (0.15 + np.exp(-recent / (3 * DAY))) * (1 + (fav > 0))
        personal = csr_matrix((weight.astype(np.float32), history.indices, history.indptr), shape=history.shape)
        rows = np.arange(len(anchors))
        anchor = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, anchors)), shape=history.shape)
        profile = (personal + 2 * anchor + 1.5 * self.contacts[buyers]).multiply(self.idf).tocsr()
        similar = self.neighbors(profile, buyers)
        related = similar @ self.graph
        written = similar @ self.contacts
        direct = self.neighbors(anchor, buyers) @ self.graph
        # Отдельный сигнал от покупателей, писавших по тем же объявлениям.
        overlap = self.contacts[buyers].multiply(self.idf) @ self.contacts.T
        discount = 1 / np.sqrt(1 + np.diff(self.contacts.indptr))
        common = overlap.multiply(discount.astype(np.float32)) @ self.contacts

        blocked = self.contacts[buyers] + anchor
        # Состав группы валидации зависит от будущих сообщений. Компенсируем
        # только исключения самого покупателя, включая опорное объявление.
        limits = CANDIDATE_LIMIT + np.diff(blocked.indptr)
        popular = popularity_pool(self.pop, self.locations, anchors, limits)
        score = (4 * personal + normalize(related) + 0.5 * normalize(direct)
                 + 0.7 * normalize(written) + 0.8 * normalize(common) + 0.45 * popular)
        score += 0.35 * normalize(self.transitions[anchors])
        score -= score.multiply(blocked.sign())
        row, col, value = top_k(score, CANDIDATE_LIMIT)
        return row, col, dict(retrieval=value, related=lookup(related, row, col),
                              similar_contacts=lookup(written, row, col), coview=lookup(direct, row, col),
                              common_contacts=lookup(common, row, col))

    def recent_activity(self, buyers, row, col):
        """Порядок последних взаимодействий с разными объявлениями внутри группы."""
        history = self.index[buyers]
        age = self.pairs["last"][history.data - 1]
        owner = np.repeat(np.arange(len(buyers)), np.diff(history.indptr))
        order = np.lexsort((age, owner))
        # Интервал до следующего, более свежего взаимодействия с другим объявлением.
        gap = np.diff(age[order], prepend=0)
        gap[history.indptr[:-1]] = -1
        position = np.arange(len(order)) - history.indptr[owner[order]]
        recent = csr_matrix((position + 1, (owner[order], history.indices[order])), shape=history.shape)
        rank = lookup(recent, row, col)
        delay = np.where(rank > 0, gap[history.indptr[row] + rank - 1], -1)
        return rank, delay

    def features(self, buyers, anchors):
        row, col, features = self.candidates(buyers, anchors)
        user, anchor = buyers[row], anchors[row]
        pair = lookup(self.index, user, col) - 1
        anchor_pair = lookup(self.index, buyers, anchors) - 1
        for name, values in self.stats.items():
            features[name] = values[col]
        for name, values in self.pairs.items():
            features[name] = np.where(pair >= 0, values[pair], -1)
        features["recency_rank"], features["next_delay"] = self.recent_activity(buyers, row, col)
        features["same_location"] = self.locations[col] == self.locations[anchor]
        features["user_items"] = self.degree[user]
        features["user_messages"] = np.diff(self.contacts.indptr)[user]
        features["anchor_age"] = self.pairs["last"][anchor_pair[row]]
        features["anchor_buyers"] = self.stats["buyers"][anchor]
        features["time_gap"] = np.where(pair >= 0, abs(features["last"] - features["anchor_age"]), -1)
        features["similarity"] = features["related"] * self.idf[col]
        features["contact_similarity"] = features["similar_contacts"] / (1 + features["messages"])
        features["next_views"] = lookup(self.transitions, anchor, col)
        return row, col, np.column_stack(list(features.values())).astype(np.float32), list(features)
