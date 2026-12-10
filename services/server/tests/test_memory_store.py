from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from server.storage.memory import InMemoryChatStore


def test_load_missing_session_returns_empty_list() -> None:
    """История несуществующей сессии - пустой список"""
    store = InMemoryChatStore()

    assert store.load_history("missing") == []


def test_save_and_load_roundtrip() -> None:
    """Сохранённая история читается обратно в исходном порядке"""
    store = InMemoryChatStore()

    messages: list[AnyMessage] = [
        HumanMessage(content="Привет"),
        AIMessage(content="Ответ"),
    ]

    store.save("s1", messages)

    assert store.load_history("s1") == messages


def test_save_replaces_previous_history() -> None:
    """Повторное сохранение полностью заменяет историю сессии"""
    store = InMemoryChatStore()
    store.save("s1", [HumanMessage(content="Первое")])

    updated: list[AnyMessage] = [
        HumanMessage(content="Первое"),
        AIMessage(content="Второе"),
    ]

    store.save("s1", updated)

    assert store.load_history("s1") == updated


def test_sessions_are_isolated() -> None:
    """Истории разных сессий не пересекаются"""
    store = InMemoryChatStore()

    store.save("s1", [HumanMessage(content="А")])
    store.save("s2", [HumanMessage(content="Б")])

    assert store.load_history("s1") == [HumanMessage(content="А")]
    assert store.load_history("s2") == [HumanMessage(content="Б")]


def test_load_returns_copy() -> None:
    """Изменение загруженного списка не портит сохранённую историю"""
    store = InMemoryChatStore()
    store.save("s1", [HumanMessage(content="А")])

    loaded = store.load_history("s1")
    loaded.append(AIMessage(content="Лишнее"))

    assert len(store.load_history("s1")) == 1
