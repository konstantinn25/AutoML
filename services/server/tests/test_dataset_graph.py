"""Интеграция тулов с настоящим LangGraph на детерминированной модели."""

import json
from typing import Any

import pandas as pd
from automl_core.facts import DatasetFacts, prepare_facts
from automl_core.paging import TOOL_BYTES
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatResult
from pydantic import PrivateAttr
from server.agent.chat import append_user_message, extract_worker_payload
from server.agent.graph import build_graph
from server.agent.tools.dataset import dataset_tools
from server.main import create_app
from server.settings import Settings
from server.storage.datasets import InMemoryDatasetStore

from tests.conftest import ScriptedChatModel


def facts_for_test() -> DatasetFacts:
    """Подготовленная обучающая таблица без доступа к тестовым ответам."""
    train = pd.DataFrame({"id": range(80), "label": [0, 1] * 40,
                          "copy": [0, 1] * 40, "category": ["private-value"] * 80})
    return prepare_facts("dataset1", None, train, target="label", problem_type="binary",
                         approved_labels=[0, 1])


def call(name: str, args: dict[str, Any], call_id: str) -> AIMessage:
    """Возвращает ответ модели с одним вызовом инструмента."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


class RecordingModel(ScriptedChatModel):
    """Запоминает фактический вход модели для проверки артефактов."""
    _seen: list[list[BaseMessage]] = PrivateAttr(default_factory=list)

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
        self._seen.append(messages)
        return super()._generate(messages, *args, **kwargs)


def test_real_graph_from_dataset_to_worker_payload() -> None:
    """LangGraph читает факты, уточняет параметры и формирует payload worker."""
    datasets = InMemoryDatasetStore()
    datasets.register(facts_for_test())
    llm = RecordingModel(responses=[
        call("profile_dataset", {}, "summary"),
        call("search_columns", {"role": "target", "limit": 10}, "search"),
        call("check_leakage", {}, "leakage"),
        call("ask_user", {"question": "Исключаем copy?"}, "ask"),
        call("submit_config", {"target": "label", "task_type": "binary", "excluded_columns": ["id", "copy"], "positive_class": 1}, "submit"),
        AIMessage(content="Конфигурация готова"),
    ])
    graph = build_graph(llm, 8, datasets=datasets)
    first = graph.invoke({"messages": [HumanMessage(content="Поставь задачу")], "iterations": 0, "dataset_id": "dataset1"})
    assert first["messages"][-1].tool_calls[0]["name"] == "ask_user"
    second = graph.invoke({"messages": append_user_message(first["messages"], "Да"),
                           "iterations": 0, "dataset_id": "dataset1"})
    payload = extract_worker_payload(second["messages"])
    assert payload is not None
    assert payload.config["label"] == "label"
    assert payload.config["eval_metric"] == "roc_auc"
    assert payload.config["ignored_columns"] == ["id", "copy"]
    assert second["messages"][-1].content == "Конфигурация готова"
    for seen in llm._seen:
        for message in seen:
            assert "private-value" not in str(message.content)
            if isinstance(message, ToolMessage):
                assert message.artifact is None
                assert len(str(message.content).encode()) <= TOOL_BYTES
    assert not any(isinstance(m, ToolMessage) and m.name == "submit_config" for m in llm._seen[-1])


def test_tool_contract_and_idempotency() -> None:
    """Тулы имеют стабильные схемы и ограниченные read-only ответы."""
    facts = facts_for_test()
    tools = {tool.name: tool for tool in dataset_tools(facts)}
    assert "submit_config" in tools
    search = tools["search_columns"]
    a = str(search.invoke({"limit": 2}))
    b = str(search.invoke({"limit": 2}))
    assert a == b and len(a.encode()) <= TOOL_BYTES
    assert json.loads(a)["next_offset"] == 2
    structure = DatasetFacts(dataset_id="only", structure=facts.structure)
    assert "submit_config" not in {tool.name for tool in dataset_tools(structure)}


def test_interrupt_mixed_calls_keeps_provider_history_valid() -> None:
    """При вопросе сохраняется только call, на который придёт ответ человека."""
    model = ScriptedChatModel(responses=[AIMessage(content="", tool_calls=[
        {"name": "submit_config", "args": {"task_type": "binary", "target": "x"}, "id": "submit"},
        {"name": "ask_user", "args": {"question": "Какой таргет?"}, "id": "ask"},
    ]), AIMessage(content="Понял")])
    graph = build_graph(model, 8)
    first = graph.invoke({"messages": [HumanMessage(content="ML")], "iterations": 0})
    assert len(first["messages"][-1].tool_calls) == 1
    updated = append_user_message(first["messages"], "label")
    last_message = updated[-1]
    assert isinstance(last_message, ToolMessage)
    assert last_message.tool_call_id == "ask"
    second = graph.invoke({"messages": updated, "iterations": 0})
    assert second["messages"][-1].content == "Понял"


def test_api_dataset_binding_and_worker_config() -> None:
    """API фиксирует датасет сессии, выдаёт payload только при успешном submit."""
    store = InMemoryDatasetStore()
    facts = facts_for_test()
    store.register(facts)
    other = facts.model_copy(update={"dataset_id": "other"})
    store.register(other)
    llm = ScriptedChatModel(responses=[call("submit_config", {"target": "label", "task_type": "binary"}, "submit"), AIMessage(content="Готово")])
    app = create_app(settings=Settings(dataset_facts_path=None), llm=llm, datasets=store)
    client = TestClient(app)
    first = client.post("/api/v1/chat", json={"session_id": "s1", "message": "Собери", "dataset_id": "dataset1"})
    assert first.status_code == 200
    assert first.json()["config"]["dataset_id"] == "dataset1"
    assert first.json()["config"]["config"]["label"] == "label"
    switch = client.post("/api/v1/chat", json={"session_id": "s1", "message": "Смени", "dataset_id": "other"})
    assert switch.status_code == 409
    unknown = client.post("/api/v1/chat", json={"session_id": "s2", "message": "Собери", "dataset_id": "absent"})
    assert unknown.status_code == 404
