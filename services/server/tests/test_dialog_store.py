"""Юнит-тесты хранилища сессий диалога."""

import pytest
from server.storage.dialogs import InMemoryDialogStore

_USER = 1
_OTHER = 2


def test_get_missing_session_returns_none() -> None:
    """Несуществующая сессия не возвращается"""
    store = InMemoryDialogStore()

    assert store.get(None, "missing") is None


def test_get_or_create_generates_uuid_session() -> None:
    """Новая сессия создаётся с UUID и заданной фазой"""
    store = InMemoryDialogStore()

    record = store.get_or_create(None, _USER, "dataset-1", status="discussion")

    assert len(record.dialog_id) == 36
    assert record.user_id == _USER
    assert record.dataset_id == "dataset-1"
    assert record.status == "discussion"


def test_get_or_create_returns_existing_session_for_pair() -> None:
    """Повторное создание для пары возвращает ту же сессию: один диалог на датасет"""
    store = InMemoryDialogStore()

    first = store.get_or_create(None, _USER, "dataset-1")
    second = store.get_or_create(None, _USER, "dataset-1")

    assert second.dialog_id == first.dialog_id


def test_same_dataset_for_different_users_is_isolated() -> None:
    """Один датасет у разных пользователей - разные сессии"""
    store = InMemoryDialogStore()

    first = store.get_or_create(None, _USER, "dataset-1")
    second = store.get_or_create(None, _OTHER, "dataset-1")

    assert first.dialog_id != second.dialog_id


def test_update_status_persists() -> None:
    """Смена фазы сохраняется и читается обратно"""
    store = InMemoryDialogStore()
    record = store.get_or_create(None, _USER, "dataset-1")

    updated = store.update_status(None, record.dialog_id, "awaiting_confirmation")

    assert updated.status == "awaiting_confirmation"
    loaded = store.get(None, record.dialog_id)
    assert loaded is not None
    assert loaded.status == "awaiting_confirmation"


def test_update_status_pins_split() -> None:
    """Подтверждение задачи закрепляет версию выборок за сессией"""
    store = InMemoryDialogStore()
    record = store.get_or_create(None, _USER, "dataset-1")

    updated = store.update_status(None, record.dialog_id, "configuring", split_id=7)

    assert updated.split_id == 7
    loaded = store.get(None, record.dialog_id)
    assert loaded is not None
    assert loaded.split_id == 7


def test_update_status_unknown_session_raises() -> None:
    """Смена фазы несуществующей сессии отклоняется"""
    store = InMemoryDialogStore()

    with pytest.raises(KeyError):
        _ = store.update_status(None, "missing", "configuring")


def test_get_returns_copy() -> None:
    """Изменение загруженной записи не портит хранилище"""
    store = InMemoryDialogStore()
    record = store.get_or_create(None, _USER, "dataset-1")

    loaded = store.get(None, record.dialog_id)
    assert loaded is not None

    loaded.status = "configuring"

    stored = store.get(None, record.dialog_id)
    assert stored is not None
    assert stored.status == "discussion"
