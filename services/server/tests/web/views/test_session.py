"""Юнит-тесты view-модели меню диалогов."""

from server.storage.sessions import InMemorySessionStore
from server.web.views.session import build_session_views


def test_build_session_views_names_dialogs_by_dataset() -> None:
    """Пункты меню называются по датасету; чужие сессии не попадают."""
    store = InMemorySessionStore()
    _ = store.get_or_create("user-1", "dataset1")
    _ = store.get_or_create("user-1", "dataset2")
    _ = store.get_or_create("someone-else", "dataset3")

    views = build_session_views(store.list_for_user("user-1"))

    assert [view.title for view in views] == ["dataset1", "dataset2"]
    assert [view.status for view in views] == ["discussion", "discussion"]


def test_build_session_views_carries_status() -> None:
    """Пункт меню несёт актуальную фазу сессии."""
    store = InMemorySessionStore()
    record = store.get_or_create("user-1", "dataset1")
    _ = store.update_status(record.session_id, "configuring")

    views = build_session_views(store.list_for_user("user-1"))

    assert [view.status for view in views] == ["configuring"]


def test_build_session_views_empty_list_gives_empty_menu() -> None:
    """Без сессий меню пустое."""
    store = InMemorySessionStore()

    assert build_session_views(store.list_for_user("user-1")) == []
