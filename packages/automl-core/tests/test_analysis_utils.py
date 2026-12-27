"""Юнит-тесты отпечатков, валидации таблиц и подсчёта дубликатов."""

from typing import cast

import numpy as np
import pandas as pd
import pytest
from data_analysis.analysis_utils import (
    check_frame,
    column_digest,
    count_duplicate_rows,
    frame_fingerprint,
)


def test_check_frame_rejects_invalid_input() -> None:
    """Не-DataFrame, пустая таблица, дубли и плохие имена отклоняются."""
    with pytest.raises(TypeError):
        check_frame(cast(pd.DataFrame, "не таблица"))

    with pytest.raises(ValueError):
        check_frame(pd.DataFrame())

    duplicated = pd.DataFrame(np.zeros((2, 2)), columns=["a", "a"])
    with pytest.raises(ValueError):
        check_frame(duplicated)

    unnamed = pd.DataFrame(np.zeros((2, 2)), columns=[0, 1])
    with pytest.raises(ValueError):
        check_frame(unnamed)

    blank = pd.DataFrame(np.zeros((2, 2)), columns=["a", " "])
    with pytest.raises(ValueError):
        check_frame(blank)


def test_check_frame_accepts_valid_table() -> None:
    """Валидная таблица проходит проверку без исключений."""
    frame = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    check_frame(frame)


def test_fingerprint_is_deterministic() -> None:
    """Повторный вызов даёт тот же отпечаток."""
    frame = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    assert frame_fingerprint(frame) == frame_fingerprint(frame)


def test_fingerprint_is_sensitive_to_content_and_layout() -> None:
    """Меняются порядок строк, столбцов, значение или dtype — меняется отпечаток."""
    base = pd.DataFrame({"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]})
    reordered_columns = base[["b", "a"]]
    shuffled_rows = base.iloc[[2, 1, 0]].reset_index(drop=True)
    changed_value = base.copy()
    changed_value.loc[0, "a"] = 99
    changed_dtype = base.astype({"a": "float64"})
    reference = frame_fingerprint(base)

    assert frame_fingerprint(reordered_columns) != reference
    assert frame_fingerprint(shuffled_rows) != reference
    assert frame_fingerprint(changed_value) != reference
    assert frame_fingerprint(changed_dtype) != reference


def test_column_digest_normalizes_signed_zero() -> None:
    """-0.0 и 0.0 дают одинаковый дайджест."""
    first = column_digest(pd.Series([0.0, -0.0, 1.0]))
    second = column_digest(pd.Series([0.0, 0.0, 1.0]))

    assert first == second


def test_column_digest_distinguishes_value_types() -> None:
    """Число 1 и строка "1" в object-колонке не смешиваются."""
    mixed = column_digest(pd.Series([1, "1"], dtype=object))
    strings = column_digest(pd.Series(["1", "1"], dtype=object))

    assert mixed != strings


def test_column_digest_reflects_category_order() -> None:
    """Порядок категорий — часть схемы, дайджесты различаются."""
    first = column_digest(pd.Series(pd.Categorical(["a", "b"], categories=["a", "b"])))
    second = column_digest(pd.Series(pd.Categorical(["a", "b"], categories=["b", "a"])))

    assert first != second


def test_count_duplicate_rows_matches_reference() -> None:
    """Оптимизированный подсчёт совпадает с DataFrame.duplicated."""
    frame = pd.DataFrame({"a": [1, 1, 2], "b": [3, 3, 4]})
    cardinalities = {"a": 2, "b": 2}

    assert count_duplicate_rows(frame, cardinalities) == int(frame.duplicated().sum())

    with_na = pd.DataFrame({"a": [1, 1, None], "b": [2, 2, None]})
    na_cardinalities = {"a": 1, "b": 1}

    assert count_duplicate_rows(with_na, na_cardinalities) == int(
        with_na.duplicated().sum()
    )

    single = pd.DataFrame({"a": [1, 1, 1, 2]})
    assert count_duplicate_rows(single, {"a": 2}) == 2

    unique = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    assert count_duplicate_rows(unique, {"a": 2, "b": 2}) == 0
