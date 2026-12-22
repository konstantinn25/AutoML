"""Проверки алгоритма контекста без реального LLM и сетевых вызовов."""

from dataclasses import dataclass, field, replace
from typing import Any

import pytest
from automl_core.paging import json_bytes, page
from server.agent.context import (
    ContextTooLarge,
    bounded_history,
    history_groups,
    message_payload,
    submitted_group_projection,
    user_clarifications,
)


@dataclass
class Message:
    """Минимальный структурный эквивалент полей сообщения LangChain."""
    type: str
    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_call_id: str = ""
    artifact: dict[str, Any] | None = None
    name: str | None = None
    additional_kwargs: dict[str, Any] = field(default_factory=dict)
    invalid_tool_calls: list[dict[str, Any]] = field(default_factory=list)

    def model_copy(self, *, update: dict[str, Any]) -> "Message":
        return replace(self, **update)


def tool_group(i: int, content: str) -> list[Message]:
    """Группа вызова с ответом и отдельным внутренним артефактом."""
    return [Message("ai", "", [{"name": "search_columns", "id": str(i), "args": {"offset": i}}]),
            Message("tool", content, tool_call_id=str(i), artifact={"secret": "X" * 100_000})]


def test_long_history_budget_and_atomic_groups() -> None:
    """300 вызовов не увеличивают проекцию сверх бюджета; ни один ответ не осиротел."""
    history = [Message("human", "Предскажи отток")]
    for i in range(300):
        history.extend(tool_group(i, "агрегат" * 250))
    last = Message("human", "Используй ROC AUC")
    history.append(last)
    selected, trimmed, size = bounded_history(history, system="Система", schemas=[{"name": "tool"}], max_bytes=24_000)
    assert trimmed and size <= 24_000
    assert selected[0] is history[0] and selected[-1] is last
    assert len(history) == 602  # Полная история не удалена.
    assert sum(map(len, history_groups(selected))) == len(selected)
    assert all("artifact" not in message_payload(m) for m in selected)
    assert json_bytes([message_payload(m) for m in selected]) < 24_000


def test_multi_tool_group_atomic() -> None:
    """Параллельные вызовы остаются целой группой или исключаются целиком."""
    messages = [Message("human", "Задача"), Message("ai", "", [
        {"id": "1", "name": "x", "args": {}}, {"id": "2", "name": "y", "args": {}}]),
        Message("tool", "а" * 3000, tool_call_id="1"), Message("tool", "б" * 3000, tool_call_id="2"),
        Message("human", "Продолжи")]
    selected, trimmed, _ = bounded_history(messages, system="s", schemas=[], max_bytes=8000)
    assert trimmed and selected == [messages[0], messages[-1]]


def test_does_not_forward_orphan_tool_message() -> None:
    """Некорректная старая история не превращается в запрос провайдеру."""
    messages = [Message("human", "Задача"), Message("tool", "orphan", tool_call_id="x"),
                Message("human", "Следующий вопрос")]
    selected, _, _ = bounded_history(messages, system="s", schemas=[], max_bytes=8000)
    assert selected == [messages[0], messages[-1]]
    with pytest.raises(ContextTooLarge):
        bounded_history(messages[:-1], system="s", schemas=[], max_bytes=8000)


def test_mandatory_input_and_schemas_counted() -> None:
    """Обязательный запрос или слишком большая схема отклоняются до вызова LLM."""
    with pytest.raises(ContextTooLarge):
        bounded_history([Message("human", "x" * 30_000)], system="s", schemas=[], max_bytes=8000)
    with pytest.raises(ContextTooLarge):
        bounded_history([Message("human", "hi")], system="s", schemas=[{"description": "x" * 20_000}], max_bytes=8000)


def test_old_user_clarification_retrievable() -> None:
    """Старое подтверждение извлекается даже после удаления из проекции."""
    history = [Message("human", "Исходная задача"), Message("ai", "", [
        {"id": "ask", "name": "ask_user", "args": {"question": "Какая метрика?"}}]),
        Message("tool", "ROC AUC", tool_call_id="ask")]
    for i in range(100):
        history.extend(tool_group(i, "факты" * 100))
    history.append(Message("human", "Продолжи"))
    selected, _, _ = bounded_history(history, system="s", schemas=[], max_bytes=8000)
    assert history[2] not in selected
    result = page(user_clarifications(history, "метрика"))
    assert result["items"] == [{"question": "Какая метрика?", "answer": "ROC AUC"}]


def test_successful_submit_projection_does_not_repeat_large_arguments() -> None:
    """Полная конфигурация остаётся в истории; LLM видит только статус."""
    submit = {"name": "submit_config", "id": "submit", "args": {"excluded_columns": ["field" + str(i) for i in range(5000)]}}
    messages = [Message("human", "Задача"), Message("ai", "", [submit]),
                Message("tool", "ok", tool_call_id="submit", name="submit_config", artifact={"config": submit["args"]})]
    projected = submitted_group_projection(messages)
    selected, _, size = bounded_history(projected, system="s", schemas=[], max_bytes=8000)
    assert len(selected) == 2 and size < 8000
    assert "Конфигурация проверена" in selected[-1].content
    assert len(messages[1].tool_calls[0]["args"]["excluded_columns"]) == 5000
    assert messages[-1].artifact is not None


def test_submit_mixed_with_regular_tool_stays_protocol_valid() -> None:
    """Обычные вызовы при смешанном submit остаются парными."""
    messages = [Message("human", "Задача"), Message("ai", "", [
        {"id": "submit", "name": "submit_config", "args": {}},
        {"id": "read", "name": "search_columns", "args": {}}]),
        Message("tool", "ok", tool_call_id="submit", name="submit_config", artifact={"config": {}}),
        Message("tool", "columns", tool_call_id="read", name="search_columns")]
    projected = submitted_group_projection(messages)
    assert sum(map(len, history_groups(projected))) == len(projected)
    assert projected[1].tool_calls[0]["id"] == "read"
    assert projected[2].tool_call_id == "read"
