"""Юнит-тесты регистрации датасетов из исходных таблиц."""

from pathlib import Path

import pytest
from server.service.registration import (
    register_datasets_from_settings,
    register_raw_dataset,
)
from server.settings import Settings
from server.storage.datasets import InMemoryDatasetStore

_CSV = "a,label\n1,0\n2,1\n3,0\n4,1\n"
_USER = 1
_OTHER = 2


def write_csv(tmp_path: Path, name: str = "test-dataset") -> Path:
    """Создаёт временный CSV с бинарным таргетом."""
    path = tmp_path / f"{name}.csv"
    _ = path.write_text(_CSV, encoding="utf-8")

    return path


def test_register_profiles_structure_and_keeps_raw_path(tmp_path: Path) -> None:
    """Регистрация строит структурный профиль и сохраняет путь к таблице"""
    store = InMemoryDatasetStore()

    record = register_raw_dataset(store, write_csv(tmp_path), owner_id=_USER)

    assert record.dataset_id == "test-dataset"
    assert record.owner_id == _USER
    assert record.raw_data_path == write_csv(tmp_path)
    assert record.facts.train is None
    assert set(record.facts.structure.columns) == {"a", "label"}

    loaded = store.get(None, "test-dataset", _USER)

    assert loaded is not None


def test_register_uses_custom_dataset_id(tmp_path: Path) -> None:
    """Явный идентификатор переопределяет имя файла"""
    store = InMemoryDatasetStore()

    record = register_raw_dataset(
        store,
        write_csv(tmp_path),
        owner_id=_USER,
        dataset_id="custom",
    )

    assert record.dataset_id == "custom"
    assert record.facts.structure.dataset_version == "custom"


def test_register_duplicate_id_rejected(tmp_path: Path) -> None:
    """Повторная регистрация того же файла запрещена"""
    store = InMemoryDatasetStore()

    path = write_csv(tmp_path)

    _ = register_raw_dataset(store, path, owner_id=_USER)

    with pytest.raises(ValueError, match="уже зарегистрирован"):
        _ = register_raw_dataset(store, path, owner_id=_OTHER)


def test_register_reads_custom_separator(tmp_path: Path) -> None:
    """Регистрация учитывает разделитель CSV"""
    store = InMemoryDatasetStore()

    path = tmp_path / "semicolons.csv"
    _ = path.write_text("a;label\n1;0\n2;1\n3;0\n4;1\n", encoding="utf-8")

    record = register_raw_dataset(store, path, owner_id=_USER, sep=";")

    assert set(record.facts.structure.columns) == {"a", "label"}


def test_registration_ignores_settings_without_path() -> None:
    """Без пути датасет не регистрируется"""
    store = InMemoryDatasetStore()

    register_datasets_from_settings(
        store, Settings(dataset_data_path=None, dataset_owner_id=_USER)
    )

    assert store.get(None, "anything", _USER) is None


def test_registration_from_settings_uses_owner_setting(tmp_path: Path) -> None:
    """Регистрация из настроек записывает владельца из настроек"""
    store = InMemoryDatasetStore()
    settings = Settings(
        dataset_data_path=str(write_csv(tmp_path)), dataset_owner_id=_USER
    )

    register_datasets_from_settings(store, settings)

    record = store.get(None, "test-dataset", settings.dataset_owner_id)

    assert record is not None
