"""Юнит-тесты валидаторов моделей профиля и сериализации."""

from typing import Any

import pytest
from data_analysis.dataset_profile import (
    ColumnProfile,
    DatasetProfile,
    MissingnessPattern,
    NumericStatistics,
    ValueCount,
)
from pydantic import ValidationError


def column_profile(**overrides: object) -> ColumnProfile:
    """Базовый валидный профиль столбца с переопределениями."""
    values: dict[str, Any] = {
        "dtype": "int64",
        "kind": "numeric",
        "n_missing": 0,
        "n_unique": 2,
        "max_frequency": 1,
    }
    values.update(overrides)
    return ColumnProfile.model_validate(values)


def dataset_profile(**overrides: object) -> DatasetProfile:
    """Базовый валидный профиль таблицы с переопределениями."""
    values: dict[str, Any] = {
        "n_rows": 2,
        "n_duplicate_rows": 0,
        "columns": {"a": column_profile(), "b": column_profile()},
    }
    values.update(overrides)
    return DatasetProfile.model_validate(values)


def test_column_profile_accepts_valid_combinations() -> None:
    """Пустой столбец и заполненный валидны."""
    assert column_profile().n_unique == 2
    empty = column_profile(n_unique=0, max_frequency=0, value_counts=None)
    assert empty.max_frequency == 0


def test_column_profile_rejects_contradictions() -> None:
    """Уникальность, частоты, ключи и диапазон дат согласованы."""
    with pytest.raises(ValidationError):
        column_profile(n_unique=2, max_frequency=0)

    with pytest.raises(ValidationError):
        column_profile(
            n_unique=2,
            max_frequency=2,
            value_counts=[
                ValueCount(value=1, count=2),
                ValueCount(value=1, count=1),
            ],
        )

    with pytest.raises(ValidationError):
        column_profile(
            n_unique=1,
            max_frequency=2,
            value_counts=[ValueCount(value=1, count=5)],
        )

    with pytest.raises(ValidationError):
        column_profile(temporal_kind="relative", date_range=("a", "b"))


def test_dataset_profile_rejects_inconsistent_totals() -> None:
    """Счётчики строк, выборки и столбцов согласованы между собой."""
    with pytest.raises(ValidationError):
        dataset_profile(n_duplicate_rows=2)

    with pytest.raises(ValidationError):
        dataset_profile(source_n_rows=1)

    with pytest.raises(ValidationError):
        dataset_profile(columns={"a": column_profile(n_unique=5, max_frequency=5)})

    with pytest.raises(ValidationError):
        dataset_profile(
            n_rows=3,
            columns={
                "a": column_profile(n_unique=2, max_frequency=1),
                "b": column_profile(),
            },
        )

    with pytest.raises(ValidationError):
        dataset_profile(
            columns={
                "a": column_profile(
                    numeric=NumericStatistics(finite_count=1, infinite_count=0)
                )
            }
        )

    with pytest.raises(ValidationError):
        dataset_profile(duplicate_columns=[("a", "a")])

    with pytest.raises(ValidationError):
        dataset_profile(duplicate_columns=[("a", "c")])

    with pytest.raises(ValidationError):
        dataset_profile(
            missingness=MissingnessPattern(
                rows_checked=5,
                columns_checked=2,
                columns_with_missing=2,
                top_limit=30,
            )
        )

    with pytest.raises(ValidationError):
        dataset_profile(
            n_rows=4,
            columns={
                "a": column_profile(
                    n_unique=2,
                    max_frequency=2,
                    value_counts=[
                        ValueCount(value=1, count=2),
                        ValueCount(value=2, count=1),
                    ],
                ),
                "b": column_profile(n_unique=4, max_frequency=1),
            },
        )


def test_dataset_profile_sampled_property() -> None:
    """Выборка отмечается только при превышении исходного размера."""
    assert dataset_profile().sampled is False

    sampled = dataset_profile(source_n_rows=5)
    assert sampled.sampled is True


def test_dataset_profile_serialization_round_trip() -> None:
    """JSON-сериализация обратима: facts.json зависит от этого."""
    profile = dataset_profile()
    restored = DatasetProfile.model_validate_json(profile.model_dump_json())

    assert restored == profile
