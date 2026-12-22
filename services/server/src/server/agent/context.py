"""Проекция истории для LLM; атомарные группы вызовов не разрываются."""

from collections.abc import Sequence
from typing import Any

from automl_core.paging import json_bytes


class ContextTooLarge(ValueError):
    """Обязательная часть контекста не помещается в бюджет."""


def message_payload(message: Any) -> dict[str, Any]:
    """Содержимое сообщения без артефактов и метаданных вычислений."""
    result = {"type": message.type, "content": message.content}
    if message.type == "ai" and message.tool_calls:
        result["tool_calls"] = message.tool_calls
    if message.type == "tool":
        result["tool_call_id"] = message.tool_call_id
    if getattr(message, "name", None):
        result["name"] = message.name
    return result


def history_groups(messages: Sequence[Any]) -> list[list[Any]]:
    """Собирает целые группы AI tool-call + все соответствующие ToolMessage."""
    groups: list[list[Any]] = []
    i = 0
    while i < len(messages):
        message = messages[i]
        i += 1
        if message.type == "tool":
            continue  # Осиротевшие результаты старой истории не передаются.
        calls = message.tool_calls if message.type == "ai" else []
        if not calls:
            groups.append([message])
            continue
        expected = {call["id"] for call in calls}
        results = []
        while i < len(messages) and messages[i].type == "tool":
            results.append(messages[i])
            i += 1
        actual = [result.tool_call_id for result in results]
        if (
            len(actual) == len(calls)
            and set(actual) == expected
            and len(expected) == len(calls)
        ):
            groups.append([message, *results])
    return groups


def bounded_history(
    messages: Sequence[Any],
    *,
    system: str,
    schemas: list[dict[str, Any]],
    max_bytes: int,
) -> tuple[list[Any], bool, int]:
    """Сохраняет исходную задачу и последние полные группы в пределах бюджета."""
    groups = history_groups(messages)
    if not groups or groups[-1][-1] is not messages[-1]:
        raise ContextTooLarge("Нет валидного последнего сообщения для модели")
    # Первая постановка и последнее сообщение/ответ на тул обязательны.
    first = next((i for i, g in enumerate(groups) if g[0].type == "human"), 0)
    selected = {first, len(groups) - 1}

    def flatten(indices: set[int]) -> list[Any]:
        return [m for i in sorted(indices) for m in groups[i]]

    def size(indices: set[int]) -> int:
        # Резерв на обрамление provider и служебные поля протокола.
        return 1024 + json_bytes(
            {
                "system": system,
                "tools": schemas,
                "messages": [message_payload(m) for m in flatten(indices)],
            }
        )

    if size(selected) > max_bytes:
        raise ContextTooLarge(
            "Исходный запрос, последнее сообщение или схемы инструментов слишком велики"
        )
    # Не разрываем недавний непрерывный суффикс.
    for i in range(len(groups) - 2, -1, -1):
        if i in selected:
            continue
        if size(selected | {i}) > max_bytes:
            break
        selected.add(i)
    result = flatten(selected)
    return result, len(result) != len(messages), size(selected)


def user_clarifications(
    messages: Sequence[Any], query: str = ""
) -> list[dict[str, Any]]:
    """Исходные сообщения и пары вопрос/ответ, без вычислительных тулов."""
    records: list[dict[str, Any]] = []
    for group in history_groups(messages):
        first = group[0]
        if first.type == "human":
            records.append({"message": first.content})
        elif first.type == "ai" and len(group) > 1:
            answers = {answer.tool_call_id: answer for answer in group[1:]}
            for call in first.tool_calls:
                if call["name"] == "ask_user":
                    records.append(
                        {
                            "question": call["args"].get("question"),
                            "answer": answers[call["id"]].content,
                        }
                    )
    return [
        record
        for record in reversed(records)
        if query.casefold() in str(record).casefold()
    ]


def submitted_group_projection(messages: Sequence[Any]) -> list[Any]:
    """Заменяет уже выполненный submit кратким сообщением в проекции.

    Полный call и артефакт остаются в хранилище. Остальные вызовы в том же
    сообщении сохраняются вместе со своими результатами. Не меняет историю.
    """
    projected: list[Any] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        if message.type != "ai" or not message.tool_calls:
            projected.append(message)
            index += 1
            continue
        end = index + 1
        while end < len(messages) and messages[end].type == "tool":
            end += 1
        results = list(messages[index + 1 : end])
        calls = message.tool_calls
        expected = {call["id"] for call in calls}
        actual = {result.tool_call_id for result in results}
        if (
            len(results) != len(calls)
            or expected != actual
            or len(expected) != len(calls)
        ):
            projected.extend(messages[index:end])
            index = end
            continue
        submitted = {
            result.tool_call_id
            for result in results
            if result.name == "submit_config" and result.artifact is not None
        }
        if not submitted:
            projected.extend(messages[index:end])
        else:
            remaining = [call for call in calls if call["id"] not in submitted]
            if remaining:
                projected.append(
                    message.model_copy(
                        update={
                            "tool_calls": remaining,
                            "additional_kwargs": {},
                            "invalid_tool_calls": [],
                        }
                    )
                )
                projected.extend(
                    result for result in results if result.tool_call_id not in submitted
                )
            projected.append(
                message.model_copy(
                    update={
                        "content": "Конфигурация проверена и сохранена. Полные параметры доступны через get_previous_config. Обучение ещё не запущено.",
                        "tool_calls": [],
                        "additional_kwargs": {},
                        "invalid_tool_calls": [],
                    }
                )
            )
        index = end
    return projected
