"""Юнит-тесты профилирования, ролей колонок и баланса классов."""

import numpy as np
import pandas as pd
import pytest
from data_analysis.analysis_utils import check_profile_frame
from data_analysis.dataset_analysis import (
    get_class_balance,
    prepare_class_balance,
    profile_dataset,
)


@pytest.fixture()
def mixed_frame() -> pd.DataFrame:
    """Небольшая таблица с пропусками и разными типами колонок."""
    return pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "flag": [True, False, True, False],
            "num": [1.0, np.nan, 3.0, 4.0],
            "status": ["ok", "na", "ok", "ok"],
            "when": pd.to_datetime(
                ["2024-01-01", "2024-06-15", "2024-03-01", "2024-09-09"]
            ),
        }
    )


def test_profile_dataset_basics(mixed_frame: pd.DataFrame) -> None:
    """Размеры, типы, пропуски и уникальность соответствуют таблице."""
    profile = profile_dataset(mixed_frame, scope="structure")
    assert profile.n_rows == 4
    assert profile.n_columns == 5
    assert profile.scope == "structure"
    assert profile.n_duplicate_rows == 0

    id_column = profile.columns["id"]
    assert id_column.kind == "numeric"
    assert id_column.n_unique == 4
    assert id_column.candidate_roles["identifier"] == "Название идентификатора"
    assert id_column.value_counts is None

    assert profile.columns["flag"].kind == "boolean"
    flag_counts = profile.columns["flag"].value_counts
    assert flag_counts is not None
    assert {item.value for item in flag_counts} == {True, False}

    num_column = profile.columns["num"]
    assert num_column.n_missing == 1
    assert num_column.numeric is not None
    assert num_column.numeric.finite_count == 3

    status_column = profile.columns["status"]
    assert status_column.kind == "categorical"
    assert [
        item.value for item in status_column.special_values if item.value == "na"
    ] == ["na"]

    status_counts = status_column.value_counts
    assert status_counts is not None and len(status_counts) == 2

    when_column = profile.columns["when"]
    assert when_column.kind == "datetime"
    assert when_column.temporal_kind == "calendar"
    assert when_column.date_range is not None
    assert when_column.date_range[0].startswith("2024-01-01")
    assert when_column.candidate_roles["datetime"] == "Тип datetime"


def test_profile_dataset_detects_duplicates() -> None:
    """Повторные строки и столбцы попадают в профиль."""
    frame = pd.DataFrame({"a": [1, 2, 1], "b": [1, 2, 1], "c": [5, 5, 5]})
    profile = profile_dataset(frame, scope="structure")
    assert profile.duplicate_columns == [("a", "b")]
    assert profile.n_duplicate_rows == 1


def test_value_counts_policy() -> None:
    """Полные частоты для низкокардинальных колонок, top-10 для остальных."""
    frame = pd.DataFrame({"category": [f"v{i}" for i in range(150)] + ["v0"] * 50})
    profile = profile_dataset(frame, scope="structure")
    column = profile.columns["category"]
    assert column.kind == "categorical"
    assert column.n_unique == 150
    counts = column.value_counts
    assert counts is not None and len(counts) == 10
    assert counts[0].value == "v0" and counts[0].count == 51


def test_roles_and_date_heuristics() -> None:
    """Кандидаты в таргет и временная природа определяются эвристиками."""
    frame = pd.DataFrame(
        {
            "target": [0, 1, 0, 1],
            "date": [20240101, 20240615, 20240301, 20240909],
            "ambiguous": ["01/02/2024", "03/04/2024", "05/06/2024", "07/08/2024"],
            "score": [3, 4, 5, 6],
        }
    )
    profile = profile_dataset(frame, scope="structure")
    assert (
        profile.columns["target"].candidate_roles["target"]
        == "Название характерно для целевой переменной"
    )
    assert (
        profile.columns["score"].candidate_roles["target"]
        == "Последний столбец; слабая эвристика, требует сопоставления с запросом"
    )
    assert profile.columns["date"].temporal_kind == "calendar"
    assert profile.columns["date"].kind == "datetime"
    ambiguous = profile.columns["ambiguous"]
    assert ambiguous.temporal_kind is None
    assert (
        ambiguous.candidate_roles["datetime"]
        == "Возможная дата; порядок дня и месяца требует уточнения"
    )


def test_check_profile_frame(mixed_frame: pd.DataFrame) -> None:
    """Профиль соответствует своей таблице и отвергает изменённую."""
    profile = profile_dataset(mixed_frame, scope="structure")
    check_profile_frame(profile, mixed_frame)
    mutated = mixed_frame.copy()
    mutated.loc[0, "num"] = 99.0
    with pytest.raises(ValueError):
        check_profile_frame(profile, mutated)


def test_get_class_balance_full_distribution(mixed_frame: pd.DataFrame) -> None:
    """Полное сохранённое распределение даёт точный баланс."""
    _ = mixed_frame

    frame = pd.DataFrame({"label": [0, 1] * 3, "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    profile = profile_dataset(frame, scope="train")
    balance = get_class_balance(profile, "label")

    assert balance.target == "label"
    assert balance.n_labeled == 6
    assert balance.n_classes == 2
    assert balance.imbalance_ratio == 1.0
    assert balance.scope == "train"
    assert balance.source_fingerprint == profile.fingerprint
    assert sum(item.share for item in balance.classes) == pytest.approx(1.0)


def test_get_class_balance_requires_full_counts() -> None:
    """Усечённое распределение не принимается: нужен отдельный расчёт."""
    frame = pd.DataFrame({"class": [f"c{i}" for i in range(150)] + ["c0"] * 50})

    profile = profile_dataset(frame, scope="train")

    with pytest.raises(ValueError):
        get_class_balance(profile, "class")


def test_prepare_class_balance_recomputes_for_id_target() -> None:
    """Для таргета с ролью идентификатора баланс пересчитывается по таблице."""
    frame = pd.DataFrame(
        {"customer_id": [1, 1, 2, 2, 3, 3], "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]}
    )

    profile = profile_dataset(frame, scope="train")
    balance = prepare_class_balance(profile, frame, "customer_id")

    assert balance.n_classes == 3
    assert balance.n_labeled == 6
    assert {item.value for item in balance.classes} == {1, 2, 3}


def test_prepare_class_balance_guards() -> None:
    """Структурный профиль и выборка не принимаются."""
    frame = pd.DataFrame({"label": [0, 1] * 3, "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    structure = profile_dataset(frame, scope="structure")

    with pytest.raises(ValueError):
        prepare_class_balance(structure, frame, "label")


def test_profile_serialization_round_trip(mixed_frame: pd.DataFrame) -> None:
    """Профиль переживает JSON-сериализацию без потерь."""
    profile = profile_dataset(mixed_frame, scope="structure")
    restored = profile.model_validate_json(profile.model_dump_json())

    assert restored == profile
