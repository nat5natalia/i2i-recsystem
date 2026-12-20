"""Подготовка независимых групп (микрокатегория, регион) с ограничением памяти."""

from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

DATA = Path("data")
DAY = 86_400
VIEW, FAVORITE, MESSAGE = range(3)
EVENTS = pa.array(["view", "favorite", "first_text_message"], type=pa.large_string())
HISTORY = np.dtype([("user", "i4"), ("item", "i4"), ("time", "i4"), ("event", "i1")])
PARTS = 32


def prepare(folder: Path) -> None:
    """Заменяем item_id индексом в каталоге и разбиваем лог на части за один проход."""
    folder.mkdir(parents=True, exist_ok=True)
    catalog = pd.read_parquet(DATA / "catalog.parquet").dropna().astype("int32")
    group = catalog.groupby(["microcat_id", "region_id"]).ngroup().to_numpy(np.int32)
    order = np.argsort(group, kind="stable")
    group = group[order]
    ids = pd.Index(catalog.item_id.to_numpy()[order])
    np.savez(folder / "catalog.npz", ids=ids.to_numpy(), locations=catalog.location_id.to_numpy()[order],
             sizes=np.bincount(group))
    del catalog, order

    requests = pd.read_parquet(DATA / "requests_extra.parquet")
    anchors = ids.get_indexer(requests.anchor_item_id)
    if (anchors < 0).any():
        raise ValueError("В каталоге отсутствует опорное объявление")
    requests["item"] = anchors.astype(np.int32)
    requests["group"] = group[anchors]
    requests.to_parquet(folder / "requests.parquet", index=False)

    columns = ["user_id", "item_id", "event_time_offset_us", "event_type"]
    history = pq.ParquetFile(DATA / "history.parquet")
    with ExitStack() as stack:
        files = [stack.enter_context((folder / f"{i}.bin").open("wb")) for i in range(PARTS)]
        for batch in history.iter_batches(batch_size=2_000_000, columns=columns):
            items = ids.get_indexer(batch.column("item_id").to_numpy())
            valid = items >= 0
            rows = np.empty(valid.sum(), dtype=HISTORY)
            rows["item"] = items[valid]
            rows["user"] = batch.column("user_id").to_numpy()[valid]
            # Все времена в исходном логе кратны секунде. Границы окон целочисленные.
            rows["time"] = batch.column("event_time_offset_us").to_numpy()[valid] // 1_000_000
            rows["event"] = pc.index_in(batch.column("event_type"), value_set=EVENTS).to_numpy()[valid]
            parts = group[rows["item"]] % PARTS
            sorted_rows = rows[np.argsort(parts, kind="stable")]
            ends = np.bincount(parts, minlength=PARTS).cumsum()
            for file, chunk in zip(files, np.split(sorted_rows, ends[:-1])):
                chunk.tofile(file)


def groups(folder: Path):
    """Внутри группы объявления нумеруются от 0 до размера группы без пропусков."""
    with np.load(folder / "catalog.npz") as catalog:
        ids, locations, sizes = catalog["ids"], catalog["locations"], catalog["sizes"]
    offsets = np.r_[0, sizes.cumsum()]
    requests = pd.read_parquet(folder / "requests.parquet")
    requests["item"] -= offsets[requests["group"]].astype(np.int32)
    by_group = requests.groupby("group").indices
    for part in range(PARTS):
        rows = np.fromfile(folder / f"{part}.bin", dtype=HISTORY)
        order = np.argsort(rows["item"], kind="stable")
        rows = rows[order]
        boundaries = np.searchsorted(rows["item"], offsets)
        for g in range(part, len(sizes), PARTS):
            items = slice(offsets[g], offsets[g + 1])
            log = rows[boundaries[g]:boundaries[g + 1]]
            log["item"] -= np.int32(offsets[g])
            query = requests.iloc[by_group.get(g, [])].copy()
            # Плотные индексы покупателей позволяют хранить взаимодействия в CSR.
            users, codes = np.unique(log["user"], return_inverse=True)
            log["user"] = codes
            query["user"] = pd.Index(users).get_indexer(query.user_id)
            if (query.user < 0).any():
                raise ValueError("Нет истории покупателя в группе опорного объявления")
            order = np.argsort(log["user"], kind="stable")  # уже упорядочено по item
            yield ids[items], locations[items], log[order], query
