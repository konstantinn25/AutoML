"""Проверка передачи предупреждений из конфигуратора в диалог."""

import pandas as pd
import pytest
from automl_core.facts import prepare_facts
from server.agent.chat import extract_reply, extract_worker_payload
from server.agent.tool_node import _execute_call
from server.agent.tools.dataset.submit_config import make_submit_config_tool


@pytest.mark.parametrize(
    ("count", "exclude_copy", "expected"),
    [(10, True, 0), (10, False, 1), (100, False, 2), (100, True, 1)],
)
def test_submit_config_warnings(count: int, exclude_copy: bool, expected: int) -> None:
    """Сводка и артефакт согласованы, параметры обучения остаются в артефакте."""
    labels = [0] * count + [1] * 10
    train = pd.DataFrame(
        {
            "feature": [i % 7 for i in range(len(labels))],
            "copy": labels,
            "label": labels,
        }
    )
    facts = prepare_facts(
        "private-id", None, train, target="label", problem_type="binary"
    )
    tool = make_submit_config_tool(facts)
    message = _execute_call(
        {tool.name: tool},
        {
            "name": tool.name,
            "args": {
                "task_type": "binary",
                "target": "label",
                "excluded_columns": ["copy"] if exclude_copy else [],
            },
            "id": "submit",
            "type": "tool_call",
        },
    )
    payload = extract_worker_payload([message])
    assert payload is not None
    assert len(payload.warnings) == expected
    reply, awaiting = extract_reply(message)
    assert not awaiting
    assert "Обучение ещё не запущено" in reply
    assert reply.count("Предупреждения:") == int(expected > 0)
    assert [
        line[2:] for line in reply.splitlines() if line.startswith("- ")
    ] == payload.warnings
    assert payload.dataset_id not in reply
    assert payload.train_fingerprint not in reply
    assert "ignored_columns" not in reply
