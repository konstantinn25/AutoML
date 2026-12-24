"""Потоковое чтение CSV из отдельных файлов/архивов, без распаковки на диск.

`read_csv_table` — доверенный загрузчик подготовленной train-таблицы для
worker; потоковые функции — диагностика больших файлов. Несколько логических
таблиц никогда не объединяются автоматически.
"""

from collections import Counter
from collections.abc import Hashable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .dataset_analysis import _scalar, profile_dataset
from .dataset_profile import (
    ClassBalance,
    ClassFrequency,
    DatasetProfile,
    ScalarValue,
    Scope,
)


@contextmanager
def _csv_stream(path: str | Path, member: str | None) -> Iterator[Path | IO[bytes]]:
    path = Path(path)
    if path.suffix.casefold() == ".zip":
        with ZipFile(path) as archive:
            members = [
                x.filename
                for x in archive.infolist()
                if not x.is_dir() and x.filename.lower().endswith(".csv")
            ]
            if member is None:
                if len(members) != 1:
                    raise ValueError(
                        "Укажите конкретный CSV внутри ZIP; таблицы не объединяются"
                    )
                member = members[0]
            if member not in members or members.count(member) != 1:
                raise ValueError("CSV отсутствует или имя неоднозначно")
            # ZipExtFile передаёт распакованные байты по мере чтения.
            with archive.open(member) as stream:
                yield stream
    else:
        if member is not None:
            raise ValueError("member используется только для ZIP")
        if not path.name.lower().endswith((".csv", ".csv.gz", ".csv.bz2", ".csv.xz")):
            raise ValueError("Поддерживаются CSV, ZIP с CSV и CSV.gz/bz2/xz")
        yield path


# Только параметры чтения заголовка; dtype/usecols относятся уже к данным.
_HEADER_OPTIONS = {
    "sep",
    "delimiter",
    "encoding",
    "encoding_errors",
    "compression",
    "engine",
    "skiprows",
    "skip_blank_lines",
    "comment",
    "quotechar",
    "quoting",
    "doublequote",
    "escapechar",
    "lineterminator",
    "dialect",
    "skipinitialspace",
}


def _check_csv_header(
    path: str | Path, member: str | None, options: dict[str, Any]
) -> None:
    """Pandas автоматически переименовывает дубли; не скрываем этот дефект CSV."""
    if options.get("names") is not None or options.get("header", "infer") not in (
        0,
        "infer",
    ):
        # При пользовательской схеме Pandas проверит names; не трактуем
        # первую строку данных как заголовок. Многоуровневый header не поддержан.
        return
    parser_options = {
        key: value for key, value in options.items() if key in _HEADER_OPTIONS
    }
    with _csv_stream(path, member) as stream:
        header = pd.read_csv(
            stream,
            header=None,
            nrows=1,
            dtype="string",
            keep_default_na=False,
            na_filter=False,
            **parser_options,
        )
    if header.empty:
        raise ValueError("CSV не содержит заголовка")
    names = header.iloc[0].tolist()
    if len(set(names)) != len(names):
        raise ValueError("CSV содержит дублирующиеся имена столбцов")


def iter_csv_chunks(
    path: str | Path,
    *,
    member: str | None = None,
    chunksize: int = 20_000,
    **read_csv_options: Any,
) -> Iterator[pd.DataFrame]:
    """Читаем ограниченное число строк. dtype/sep задаются по схеме таблицы."""
    if chunksize < 1 or {"chunksize", "iterator", "nrows"} & read_csv_options.keys():
        raise ValueError("Некорректные параметры потокового чтения")
    _check_csv_header(path, member, read_csv_options)
    with (
        _csv_stream(path, member) as stream,
        pd.read_csv(stream, chunksize=chunksize, **read_csv_options) as reader,
    ):
        yield from reader


def profile_csv_sample(
    path: str | Path,
    *,
    member: str | None = None,
    sample_rows: int = 20_000,
    chunksize: int = 20_000,
    dataset_version: str | None = None,
    scope: Scope = "structure",
    max_sample_bytes: int = 256 * 1024**2,
    **read_csv_options: Any,
) -> DatasetProfile:
    """Равномерная воспроизводимая выборка из всего потока; n_rows — размер среза.

    Число прочитанных строк точное. Остальные характеристики относятся к срезу,
    в том числе уникальность и дубликаты. Не используется для финальной конфигурации.
    """
    if sample_rows < 1 or max_sample_bytes < 1:
        raise ValueError("Лимиты должны быть положительными")
    rng = np.random.default_rng(42)
    sample = None
    priorities = np.empty(0)
    n_rows = 0
    dtypes: dict[Hashable, str] | None = None
    for chunk in iter_csv_chunks(
        path, member=member, chunksize=chunksize, **read_csv_options
    ):
        if sample is not None and list(sample.columns) != list(chunk.columns):
            raise ValueError("Схема CSV изменилась")
        # Смешивание 1 (int) и "1" (str) в разных блоках искажает частоты;
        # переход int64 → float64 также может потерять точность больших ID.
        current_types = {name: str(dtype) for name, dtype in chunk.dtypes.items()}
        if dtypes is None:
            dtypes = current_types
        elif current_types != dtypes:
            changed = [
                name for name in dtypes if current_types.get(name) != dtypes[name]
            ]
            raise ValueError(
                f"Типы CSV изменились между блоками: {changed[:10]}. "
                "Укажите стабильный dtype; сначала можно вызвать scan_csv_structure."
            )
        n_rows += len(chunk)
        keys = rng.random(len(chunk))
        # Сохраняем k наименьших случайных ключей; каждый объект имеет
        # одинаковую вероятность включения независимо от номера блока.
        merged_keys = np.concatenate((priorities, keys))
        k = min(sample_rows, len(merged_keys))
        if k == 0:
            continue
        selected = np.sort(np.argpartition(merged_keys, k - 1)[:k])
        old_n = len(priorities)
        old_idx, new_idx = (
            selected[selected < old_n],
            selected[selected >= old_n] - old_n,
        )
        parts = []
        if sample is not None and len(old_idx):
            parts.append(sample.iloc[old_idx])
        if len(new_idx):
            parts.append(chunk.iloc[new_idx])
        sample = (
            pd.concat(parts, ignore_index=True)
            if len(parts) > 1
            else parts[0].reset_index(drop=True)
        )
        priorities = merged_keys[selected]
        if sample.memory_usage(deep=True).sum() > max_sample_bytes:
            raise MemoryError(
                "Выборка превысила бюджет; уменьшите sample_rows/chunksize "
                "или выберите столбцы"
            )
    if sample is None or sample.empty:
        raise ValueError("Таблица не содержит строк")
    profile = profile_dataset(sample, scope=scope, dataset_version=dataset_version)
    return DatasetProfile.model_validate(
        {**profile.model_dump(), "source_n_rows": n_rows}
    )


def scan_csv_structure(
    path: str | Path,
    *,
    member: str | None = None,
    chunksize: int = 20_000,
    **read_csv_options: Any,
) -> dict[str, Any]:
    """Точные размеры и стандартные пропуски по всему CSV, без хранения строк.

    Типы могут различаться между блоками при автоматическом выводе dtype.
    Возвращаем наблюдавшиеся типы, не назначая итоговый тип по одному блоку.
    """
    rows = 0
    missing: dict[Hashable, int] = {}
    types: dict[Hashable, set[str]] = {}
    for chunk in iter_csv_chunks(
        path, member=member, chunksize=chunksize, **read_csv_options
    ):
        rows += len(chunk)
        for name in chunk:
            missing[name] = missing.get(name, 0) + int(chunk[name].isna().sum())
            types.setdefault(name, set()).add(str(chunk[name].dtype))
    if not rows:
        raise ValueError("Таблица не содержит строк")
    return {
        "n_rows": rows,
        "n_columns": len(missing),
        "columns": {
            name: {
                "n_missing": count,
                "missing_share": count / rows,
                "observed_dtypes": sorted(types[name]),
            }
            for name, count in missing.items()
        },
    }


def scan_csv_class_balance(
    path: str | Path,
    target: str,
    *,
    dtype: str,
    member: str | None = None,
    chunksize: int = 20_000,
    scope: Scope = "structure",
    **read_csv_options: Any,
) -> ClassBalance:
    """Точное распределение классов из CSV/ZIP по одному столбцу.

    dtype задаётся явно, чтобы одинаковые метки не меняли тип между блоками.
    Память зависит от числа классов, а не количества строк. Это диагностика;
    без отпечатка полной train-таблицы результат не принимается конфигуратором.
    """
    if "usecols" in read_csv_options:
        raise ValueError("Целевой столбец задаётся через target")
    counts: Counter[ScalarValue] = Counter()
    missing = 0
    for chunk in iter_csv_chunks(
        path,
        member=member,
        chunksize=chunksize,
        usecols=[target],
        dtype={target: dtype},
        **read_csv_options,
    ):
        series = chunk[target]
        missing += int(series.isna().sum())
        for value, count in series.value_counts().items():
            if not count:
                continue
            scalar = _scalar(value)
            if scalar is None:
                raise ValueError("Неподдерживаемая или неконечная метка класса")
            counts[scalar] += int(count)
    labeled = sum(counts.values())
    if not labeled and not missing:
        raise ValueError("Таблица не содержит строк")
    return ClassBalance(
        target=target,
        n_labeled=labeled,
        n_missing=missing,
        n_classes=len(counts),
        classes=[
            ClassFrequency(value=value, count=count, share=count / labeled)
            for value, count in counts.most_common()
        ],
        imbalance_ratio=(
            max(counts.values()) / min(counts.values()) if len(counts) >= 2 else None
        ),
        source_fingerprint=None,
        scope=scope,
        sampled=False,
    )


def read_csv_table(
    path: str | Path, *, member: str | None = None, **read_csv_options: Any
) -> pd.DataFrame:
    """Читает подготовленную таблицу целиком в worker; требуется достаточная RAM."""
    if {"chunksize", "iterator", "nrows"} & read_csv_options.keys():
        raise ValueError("Для полного train нельзя задавать ограничение числа строк")
    _check_csv_header(path, member, read_csv_options)
    with _csv_stream(path, member) as stream:
        table: pd.DataFrame = pd.read_csv(stream, **read_csv_options)
        return table
