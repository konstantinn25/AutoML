"""Юнит-тесты числовых статистик и совместных пропусков."""

import numpy as np
import pandas as pd
import pytest
from data_analysis.profile_statistics import missingness_pattern, numeric_statistics


def test_numeric_statistics_on_uniform_series() -> None:
    """Квантили, среднее и оба метода выбросов считаются за один проход."""
    series = pd.Series([float(i) for i in range(1, 101)])
    stats = numeric_statistics(series)

    assert stats.finite_count == 100
    assert stats.infinite_count == 0
    assert stats.minimum == 1.0
    assert stats.maximum == 100.0
    assert stats.mean == pytest.approx(50.5)
    assert stats.std is not None and stats.std > 0
    assert stats.skew is not None and abs(stats.skew) < 0.1
    assert set(stats.quantiles) == {"0.01", "0.25", "0.5", "0.75", "0.99"}
    assert stats.iqr is not None
    assert stats.zscore is not None


def test_numeric_statistics_handles_infinite_values() -> None:
    """Бесконечности учитываются отдельно и не ломают агрегаты."""
    stats = numeric_statistics(pd.Series([1.0, np.inf]))

    assert stats.finite_count == 1
    assert stats.infinite_count == 1
    assert stats.minimum == 1.0
    assert stats.iqr is None
    assert stats.zscore is None


def test_numeric_statistics_on_empty_values() -> None:
    """Столбец из NaN даёт нулевые счётчики без агрегатов."""
    stats = numeric_statistics(pd.Series([np.nan, np.nan]))

    assert stats.finite_count == 0
    assert stats.minimum is None
    assert stats.quantiles == {}


def test_numeric_statistics_preserves_large_integers() -> None:
    """Узкий диапазон больших целых не теряет точность минимума и максимума."""
    series = pd.Series([2**53 + i for i in range(40)])
    stats = numeric_statistics(series)

    assert stats.minimum == 2**53
    assert stats.maximum == 2**53 + 39
    assert stats.mean is not None and np.isfinite(stats.mean)


def test_missingness_pattern_jaccard() -> None:
    """Совместные пропуски считаются точно на маленькой таблице."""
    frame = pd.DataFrame(
        {
            "a": [np.nan, np.nan, 1.0, 2.0],
            "b": [np.nan, np.nan, np.nan, 3.0],
            "c": [1.0, 2.0, 3.0, 4.0],
        }
    )

    pattern = missingness_pattern(frame, ["a", "b", "c"])
    assert pattern.rows_checked == 4
    assert len(pattern.pairs) == 1

    pair = pattern.pairs[0]
    assert pair.columns == ("a", "b")
    assert pair.together == 2
    assert pair.jaccard == pytest.approx(2 / 3)


def test_missingness_pattern_respects_limits() -> None:
    """Лимиты строк и размера выдачи соблюдаются, выборка воспроизводима."""
    frame = pd.DataFrame(
        {
            "a": [np.nan, 1.0] * 3,
            "b": [np.nan, 2.0] * 3,
            "c": [np.nan, 3.0] * 3,
        }
    )

    limited = missingness_pattern(frame, ["a", "b", "c"], max_rows=4, top_limit=1)
    assert limited.rows_checked == 4
    assert len(limited.pairs) <= 1

    first = missingness_pattern(frame, ["a", "b", "c"], max_rows=4)
    second = missingness_pattern(frame, ["a", "b", "c"], max_rows=4)
    assert first.pairs == second.pairs

    with pytest.raises(ValueError):
        missingness_pattern(frame, ["a"], top_limit=0)

    with pytest.raises(ValueError):
        missingness_pattern(frame, ["a"], max_rows=0)
