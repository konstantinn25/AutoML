"""Одномерные статистики и совместные пропуски для сохранения в профиле."""

import heapq
import math

import numpy as np
import pandas as pd
from pandas.api import types as ptypes

from .analysis_utils import integer_origin, numeric
from .dataset_profile import (
    MissingnessPattern,
    MissingPair,
    NumericStatistics,
    OutlierSummary,
)


def _finite(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def _outlier_summary(
    values: np.ndarray,
    lower: float,
    upper: float,
    origin: int = 0,
) -> OutlierSummary | None:
    if not math.isfinite(lower) or not math.isfinite(upper) or lower > upper:
        return None
    outside = values[(values < lower) | (values > upper)]
    return OutlierSummary(
        lower=lower + origin,
        upper=upper + origin,
        count=len(outside),
        share=len(outside) / len(values),
        extreme_min=float(outside.min()) + origin if len(outside) else None,
        extreme_max=float(outside.max()) + origin if len(outside) else None,
    )


def numeric_statistics(series: pd.Series) -> NumericStatistics:
    """Вычисляем квантили и оба метода выбросов за один проход по столбцу."""
    # Для узкого диапазона больших целых сначала вычитаем целый минимум.
    origin = integer_origin(series)
    array = numeric(series - origin) if origin else numeric(series)
    values = array[np.isfinite(array)]
    result = NumericStatistics(
        finite_count=len(values), infinite_count=int(np.isinf(array).sum())
    )
    if not len(values):
        return result
    # Масштабирование снижает риск переполнения при расчёте дисперсии.
    scale = float(np.max(np.abs(values))) or 1.0
    scaled = values / scale
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        mean = float(scaled.mean())
        std = float(scaled.std(ddof=1)) if len(values) > 1 else 0.0
        qs = np.quantile(scaled, [0.01, 0.25, 0.5, 0.75, 0.99]) * scale
        if ptypes.is_integer_dtype(series.dtype):
            result.minimum, result.maximum = int(series.min()), int(series.max())
        else:
            result.minimum, result.maximum = float(values.min()), float(values.max())
        result.mean = _finite(mean * scale + origin)
        result.std = _finite(std * scale)
        if len(values) >= 3 and std > 0:
            # Скорректированный выборочный коэффициент асимметрии.
            n = len(values)
            result.skew = _finite(
                float(np.sum(((scaled - mean) / std) ** 3)) * n / ((n - 1) * (n - 2))
            )
        result.quantiles = {
            key: float(q) + origin
            for key, q in zip(("0.01", "0.25", "0.5", "0.75", "0.99"), qs, strict=True)
            if np.isfinite(q)
        }
        q1, q3 = float(qs[1]), float(qs[3])
        iqr = q3 - q1
        if len(values) >= 30 and values.min() != values.max() and math.isfinite(iqr):
            # Даже при IQR=0 ненулевые отклонения выходят за границы.
            result.iqr = _outlier_summary(
                values, q1 - 1.5 * iqr, q3 + 1.5 * iqr, origin
            )
        if len(values) >= 30 and std > 0:
            result.zscore = _outlier_summary(
                values,
                (mean - 3 * std) * scale,
                (mean + 3 * std) * scale,
                origin,
            )
    return result


def missingness_pattern(
    df: pd.DataFrame,
    names: list[str],
    *,
    max_rows: int | None = 4096,
    top_limit: int = 30,
) -> MissingnessPattern:
    """Топ пар совместных пропусков; точный режим max_rows=None.

    Ограничиваем и число столбцов, и число строк временной матрицы.
    При выборке результат является оценкой, а не точным счётчиком всей таблицы.
    """
    if (max_rows is not None and max_rows < 1) or top_limit < 1:
        raise ValueError("Лимиты анализа должны быть положительными")
    rows = len(df) if max_rows is None else min(len(df), max_rows)
    positions = (
        None
        if rows == len(df)
        else np.sort(
            np.random.default_rng(42).choice(
                len(df), rows, replace=False, shuffle=False
            )
        )
    )
    heap: list[tuple[float, int, str, str]] = []
    blocks = [names[i : i + 64] for i in range(0, len(names), 64)]

    def mask(columns: list[str], start: int, stop: int) -> np.ndarray:
        idx = slice(start, stop) if positions is None else positions[start:stop]
        return np.column_stack(
            [df[c].iloc[idx].isna().to_numpy() for c in columns]
        ).astype(np.float64)

    for i, first in enumerate(blocks):
        for j in range(i, len(blocks)):
            second = blocks[j]
            both = np.zeros((len(first), len(second)))
            sa, sb = np.zeros(len(first)), np.zeros(len(second))
            for start in range(0, rows, 4096):
                stop = min(start + 4096, rows)
                a = mask(first, start, stop)
                b = a if i == j else mask(second, start, stop)
                both += a.T @ b
                sa += a.sum(axis=0)
                sb += b.sum(axis=0)
            union = sa[:, None] + sb[None, :] - both
            ratio = np.divide(both, union, out=np.zeros_like(both), where=union > 0)
            if i == j:
                ratio[np.tril_indices(len(first))] = 0
            # Отбираем top-N внутри блока: остальные не попадут в общий top-N.
            flat = ratio.ravel()
            k = min(top_limit, flat.size)
            for index in np.argpartition(flat, -k)[-k:]:
                x, y = np.unravel_index(index, ratio.shape)
                if ratio[x, y] <= 0:
                    continue
                entry = (float(ratio[x, y]), int(both[x, y]), first[x], second[y])
                if len(heap) < top_limit:
                    heapq.heappush(heap, entry)
                elif entry > heap[0]:
                    heapq.heapreplace(heap, entry)
    return MissingnessPattern(
        rows_checked=rows,
        columns_checked=len(names),
        columns_with_missing=len(names),
        top_limit=top_limit,
        pairs=[
            MissingPair(columns=(a, b), together=n, jaccard=r)
            for r, n, a, b in sorted(heap, reverse=True)
        ],
    )
