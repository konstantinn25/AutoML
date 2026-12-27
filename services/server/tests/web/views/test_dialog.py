"""Юнит-тесты view-модели меню диалогов."""

from server.storage.dialogs import InMemoryDialogStore
from server.web.views.dialog import build_dialog_views

_USER = 1
_OTHER = 2


def test_build_dialog_views_names_dialogs_by_dataset() -> None:
    """Пункты меню называются по датасету; чужие диалоги не попадают."""
    store = InMemoryDialogStore()
    _ = store.get_or_create(None, _USER, "dataset1")
    _ = store.get_or_create(None, _USER, "dataset2")
    _ = store.get_or_create(None, _OTHER, "dataset3")

    views = build_dialog_views(store.list_for_user(None, _USER))

    assert [view.title for view in views] == ["dataset1", "dataset2"]
    assert [view.status for view in views] == ["discussion", "discussion"]


def test_build_dialog_views_carries_status() -> None:
    """Пункт меню несёт актуальную фазу диалога."""
    store = InMemoryDialogStore()
    record = store.get_or_create(None, _USER, "dataset1")
    _ = store.update_status(None, record.dialog_id, "config_ready")

    views = build_dialog_views(store.list_for_user(None, _USER))

    assert [view.status for view in views] == ["config_ready"]


def test_build_dialog_views_empty_list_gives_empty_menu() -> None:
    """Без диалогов меню пустое."""
    store = InMemoryDialogStore()

    assert build_dialog_views(store.list_for_user(None, _USER)) == []
