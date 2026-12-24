"""Юнит-тесты хранилища датасетов с проверкой владельца."""

from pathlib import Path

import pytest
from automl_core.facts import DatasetFacts, prepare_facts
from data_analysis.dataset_profile import ColumnProfile, DatasetProfile
from pandas import DataFrame
from server.storage.datasets import DatasetRecord, InMemoryDatasetStore

_USER = 1
_OTHER = 2


def structure_facts(dataset_id: str = "dataset-1") -> DatasetFacts:
    """Минимальный структурный профиль с признаком и бинарным таргетом."""
    numeric = ColumnProfile(
        dtype="int64", kind="numeric", n_missing=0, n_unique=4, max_frequency=1
    )
    label = ColumnProfile(
        dtype="int64", kind="categorical", n_missing=0, n_unique=2, max_frequency=2
    )

    return DatasetFacts(
        dataset_id=dataset_id,
        structure=DatasetProfile(
            scope="structure",
            n_rows=4,
            n_duplicate_rows=0,
            columns={"a": numeric, "label": label},
        ),
        has_tuning_data=False,
    )


def train_facts(dataset_id: str = "dataset-1") -> DatasetFacts:
    """Полные факты с подготовленным train."""
    df = DataFrame({"a": [1, 2, 3, 4], "label": [0, 1, 0, 1]})

    return prepare_facts(
        dataset_id,
        structure_facts(dataset_id).structure,
        df,
        target="label",
        problem_type="binary",
    )


def make_record(dataset_id: str = "dataset-1", owner_id: int = _USER) -> DatasetRecord:
    """Собирает запись датасета со структурными фактами."""
    return DatasetRecord(
        dataset_id=dataset_id, owner_id=owner_id, facts=structure_facts(dataset_id)
    )


def test_register_and_get_by_owner() -> None:
    """Владелец читает зарегистрированную запись"""
    store = InMemoryDatasetStore()
    record = make_record()

    store.register(None, record)

    loaded = store.get(None, "dataset-1", _USER)

    assert loaded is not None
    assert loaded.dataset_id == "dataset-1"
    assert loaded.owner_id == _USER
    assert loaded.raw_data_path is None


def test_get_denies_foreign_user() -> None:
    """Датасет другого пользователя не виден"""
    store = InMemoryDatasetStore()
    store.register(None, make_record(owner_id=_USER))

    assert store.get(None, "dataset-1", _OTHER) is None


def test_register_duplicate_id_rejected() -> None:
    """Повторная регистрация под тем же ID запрещена"""
    store = InMemoryDatasetStore()
    store.register(None, make_record())

    with pytest.raises(ValueError, match="уже зарегистрирован"):
        store.register(None, make_record(owner_id=_OTHER))


def test_register_accepts_raw_data_path() -> None:
    """Путь к исходной таблице сохраняется в записи"""
    store = InMemoryDatasetStore()
    record = DatasetRecord(
        dataset_id="dataset-1",
        owner_id=_USER,
        facts=structure_facts(),
        raw_data_path=Path("/tmp/data/dataset-1.csv"),
    )

    store.register(None, record)

    loaded = store.get(None, "dataset-1", _USER)
    assert loaded is not None
    assert loaded.raw_data_path == Path("/tmp/data/dataset-1.csv")


def test_update_facts_replaces_facts() -> None:
    """После подготовки train хранилище отдаёт полные факты"""
    store = InMemoryDatasetStore()
    store.register(None, make_record())

    updated = store.update_facts(None, "dataset-1", _USER, train_facts(), split_id=3)

    assert updated.facts.train is not None
    assert updated.split_id == 3

    loaded = store.get(None, "dataset-1", _USER)
    assert loaded is not None
    assert loaded.facts.train is not None
    assert loaded.facts.target == "label"


def test_update_facts_unknown_id_raises() -> None:
    """Обновление фактов незарегистрированного датасета отклоняется"""
    store = InMemoryDatasetStore()

    with pytest.raises(KeyError):
        _ = store.update_facts(None, "absent", _USER, train_facts())
