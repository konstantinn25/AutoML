"""Общие операции анализа: валидация, ограниченные блоки и числовые типы."""

from hashlib import sha256
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from pandas.api import types as ptypes

if TYPE_CHECKING:
    from .dataset_profile import DatasetProfile


def check_frame(df: pd.DataFrame) -> None:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Ожидается pandas.DataFrame")
    if df.empty or not df.columns.is_unique:
        raise ValueError("Нужна непустая таблица с уникальными именами столбцов")
    if not all(isinstance(c, str) and c.strip() for c in df.columns):
        raise ValueError("Имена столбцов должны быть непустыми строками")


def real_numeric(s: pd.Series) -> bool:
    return (
        ptypes.is_numeric_dtype(s.dtype)
        and not ptypes.is_complex_dtype(s.dtype)
        and not ptypes.is_bool_dtype(s.dtype)
    )


def numeric(s: pd.Series) -> np.ndarray:
    return s.to_numpy(dtype=np.float64, na_value=np.nan)


def column_digest(s: pd.Series) -> bytes:
    # Нормализуем знаковый ноль и NaN только в небольших блоках.
    digest = sha256()
    if isinstance(s.dtype, pd.CategoricalDtype):
        # Порядок категорий и неиспользуемые категории — часть схемы.
        digest.update(str(s.cat.ordered).encode())
        digest.update(column_digest(pd.Series(s.cat.categories)))
    for start in range(0, len(s), 100_000):
        chunk = s.iloc[start : start + 100_000]
        if ptypes.is_object_dtype(chunk.dtype) or isinstance(
            chunk.dtype, pd.CategoricalDtype
        ):
            # Pandas может хешировать 1 и "1" одинаково в object-колонке.
            # Добавляем информацию о типах, не материализуя сырые значения.
            inferred = ptypes.infer_dtype(chunk, skipna=True)
            digest.update(inferred.encode())
            if inferred.startswith("mixed") or inferred in {"decimal", "unknown-array"}:
                tags = (
                    chunk.astype(object)
                    .map(
                        lambda value: (
                            f"{type(value).__module__}.{type(value).__qualname__}"
                        )
                    )
                    .where(chunk.notna(), "<NA>")
                )
                digest.update(
                    pd.util.hash_pandas_object(tags, index=False)
                    .to_numpy(dtype="<u8", copy=False)
                    .tobytes()
                )
        if ptypes.is_float_dtype(chunk.dtype) or ptypes.is_object_dtype(chunk.dtype):
            chunk = chunk.mask(chunk.eq(0), 0.0).mask(chunk.isna(), np.nan)
        hashed = pd.util.hash_pandas_object(chunk, index=False)
        digest.update(hashed.to_numpy(dtype="<u8", copy=False).tobytes())
    return digest.digest()


def frame_fingerprint(df: pd.DataFrame, digests: dict[str, bytes] | None = None) -> str:
    """Порядок строк и столбцов важен, индекс не является признаком."""
    digest = sha256()
    for name in df.columns:
        digest.update(repr((name, str(df[name].dtype))).encode("utf-8"))
        digest.update(digests[name] if digests is not None else column_digest(df[name]))
    return digest.hexdigest()


def check_profile_frame(profile: "DatasetProfile", df: pd.DataFrame) -> None:
    check_frame(df)
    if (
        profile.n_rows != len(df)
        or list(profile.columns) != list(df.columns)
        or profile.fingerprint is None
        or profile.fingerprint != frame_fingerprint(df)
    ):
        raise ValueError("Таблица не соответствует профилю по версии или содержимому")


def integer_origin(series: pd.Series) -> int:
    """Сдвиг для больших целых с узким диапазоном без переполнения."""
    if ptypes.is_integer_dtype(series.dtype):
        low, high = series.min(), series.max()
        if pd.notna(low) and pd.notna(high):
            lo, hi = int(low), int(high)
            if max(abs(lo), abs(hi)) > 2**53 and hi - lo <= 2**63 - 1:
                return lo
    return 0


def correlation_values(series: pd.Series) -> np.ndarray:
    """Сохраняем малые разности больших целых перед переводом в float64."""
    origin = integer_origin(series)
    return numeric(series - origin) if origin else numeric(series)


def count_duplicate_rows(df: pd.DataFrame, cardinalities: dict[str, int]) -> int:
    """Точное число повторов с O(n) рабочей памятью на широких таблицах.

    Сначала проверяем наиболее уникальный столбец. Строки, уже отличимые
    от всех остальных, не могут стать дубликатами при добавлении признаков.
    Оставшиеся группы уточняем по одному столбцу, без матрицы n × p кодов.
    """
    if len(df.columns) == 1:
        return int(df.iloc[:, 0].duplicated().sum())
    ordered = sorted(df.columns, key=cardinalities.__getitem__, reverse=True)
    positions = None
    groups = None
    for name in ordered:
        values = df[name] if positions is None else df[name].iloc[positions]
        # Как и DataFrame.duplicated для нескольких колонок, объединяем NA.
        codes, _ = pd.factorize(values, sort=False)
        codes = codes + 1
        if groups is not None:
            pairs = pd.MultiIndex.from_arrays([groups, codes])
            codes, _ = pd.factorize(pairs, sort=False)
        repeated = np.bincount(codes)[codes] > 1
        if not repeated.any():
            return 0
        positions = (
            np.flatnonzero(repeated) if positions is None else positions[repeated]
        )
        groups = codes[repeated]
    assert groups is not None
    return len(groups) - len(np.unique(groups))
