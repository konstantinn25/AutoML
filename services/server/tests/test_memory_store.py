from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from server.storage.messages import InMemoryMessagesStore

_USER = 1


def test_load_missing_session_returns_empty_list() -> None:
    """История несуществующей сессии - пустой список"""
    store = InMemoryMessagesStore()

    assert store.load_history(None, _USER, "missing") == []


def test_save_and_load_roundtrip() -> None:
    """Сохранённая история читается обратно в исходном порядке"""
    store = InMemoryMessagesStore()

    messages: list[AnyMessage] = [
        HumanMessage(content="Привет"),
        AIMessage(content="Ответ"),
    ]

    _ = store.save(None, _USER, "s1", messages)

    assert store.load_history(None, _USER, "s1") == messages


def test_save_replaces_previous_history() -> None:
    """Повторное сохранение полностью заменяет историю сессии"""
    store = InMemoryMessagesStore()
    _ = store.save(None, _USER, "s1", [HumanMessage(content="Первое")])

    updated: list[AnyMessage] = [
        HumanMessage(content="Первое"),
        AIMessage(content="Второе"),
    ]

    _ = store.save(None, _USER, "s1", updated)

    assert store.load_history(None, _USER, "s1") == updated


def test_save_ignores_draft_without_split() -> None:
    """Локальное хранилище не сохраняет черновики настроек"""
    store = InMemoryMessagesStore()

    assert store.save(None, _USER, "s1", []) is None


def test_sessions_are_isolated() -> None:
    """Истории разных сессий не пересекаются"""
    store = InMemoryMessagesStore()

    store.save(None, _USER, "s1", [HumanMessage(content="А")])
    store.save(None, _USER, "s2", [HumanMessage(content="Б")])

    assert store.load_history(None, _USER, "s1") == [HumanMessage(content="А")]
    assert store.load_history(None, _USER, "s2") == [HumanMessage(content="Б")]


def test_load_returns_copy() -> None:
    """Изменение загруженного списка не портит сохранённую историю"""
    store = InMemoryMessagesStore()
    store.save(None, _USER, "s1", [HumanMessage(content="А")])

    loaded = store.load_history(None, _USER, "s1")
    loaded.append(AIMessage(content="Лишнее"))

    assert len(store.load_history(None, _USER, "s1")) == 1
