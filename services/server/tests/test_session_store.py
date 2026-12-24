"""Юнит-тесты хранилища сессий диалога."""

import pytest
from server.storage.sessions import InMemorySessionStore


def test_get_missing_session_returns_none() -> None:
    """Несуществующая сессия не возвращается"""
    store = InMemorySessionStore()

    assert store.get("missing") is None


def test_get_or_create_generates_uuid_session() -> None:
    """Новая сессия создаётся с UUID и заданной фазой"""
    store = InMemorySessionStore()

    record = store.get_or_create("user-1", "dataset-1", status="discussion")

    assert len(record.session_id) == 36
    assert record.user_id == "user-1"
    assert record.dataset_id == "dataset-1"
    assert record.status == "discussion"


def test_get_or_create_returns_existing_session_for_pair() -> None:
    """Повторное создание для пары возвращает ту же сессию: один диалог на датасет"""
    store = InMemorySessionStore()

    first = store.get_or_create("user-1", "dataset-1")
    second = store.get_or_create("user-1", "dataset-1")

    assert second.session_id == first.session_id


def test_same_dataset_for_different_users_is_isolated() -> None:
    """Один датасет у разных пользователей - разные сессии"""
    store = InMemorySessionStore()

    first = store.get_or_create("user-1", "dataset-1")
    second = store.get_or_create("user-2", "dataset-1")

    assert first.session_id != second.session_id


def test_update_status_persists() -> None:
    """Смена фазы сохраняется и читается обратно"""
    store = InMemorySessionStore()
    record = store.get_or_create("user-1", "dataset-1")

    updated = store.update_status(record.session_id, "awaiting_confirmation")

    assert updated.status == "awaiting_confirmation"
    loaded = store.get(record.session_id)
    assert loaded is not None
    assert loaded.status == "awaiting_confirmation"


def test_update_status_unknown_session_raises() -> None:
    """Смена фазы несуществующей сессии отклоняется"""
    store = InMemorySessionStore()

    with pytest.raises(KeyError):
        _ = store.update_status("missing", "configuring")


def test_get_returns_copy() -> None:
    """Изменение загруженной записи не портит хранилище"""
    store = InMemorySessionStore()
    record = store.get_or_create("user-1", "dataset-1")

    loaded = store.get(record.session_id)
    assert loaded is not None

    loaded.status = "configuring"

    stored = store.get(record.session_id)
    assert stored is not None
    assert stored.status == "discussion"


def test_list_for_user_returns_only_owner_in_order() -> None:
    """Список сессий фильтруется по пользователю и сохраняет порядок создания"""
    store = InMemorySessionStore()

    first = store.get_or_create("user-1", "dataset-1")
    _ = store.get_or_create("user-2", "dataset-2")
    second = store.get_or_create("user-1", "dataset-3")

    sessions = store.list_for_user("user-1")

    assert [record.session_id for record in sessions] == [
        first.session_id,
        second.session_id,
    ]
    assert [record.dataset_id for record in sessions] == ["dataset-1", "dataset-3"]


def test_list_for_user_reflects_status_updates() -> None:
    """Список сессий читает актуальную фазу каждой сессии"""
    store = InMemorySessionStore()
    record = store.get_or_create("user-1", "dataset-1")
    _ = store.update_status(record.session_id, "awaiting_confirmation")

    sessions = store.list_for_user("user-1")

    assert [record.status for record in sessions] == ["awaiting_confirmation"]


def test_list_for_user_returns_copies() -> None:
    """Изменение полученных записей не портит хранилище"""
    store = InMemorySessionStore()
    _ = store.get_or_create("user-1", "dataset-1")

    sessions = store.list_for_user("user-1")
    sessions[0].dataset_id = "changed"

    assert store.list_for_user("user-1")[0].dataset_id == "dataset-1"
