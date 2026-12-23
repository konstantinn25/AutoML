"""Чат с закреплёнными фактами и сохранением в PostgreSQL."""

from automl_core.agent_config import TrainingRequest
from automl_db import chats, configurations, datasets
from automl_db.errors import Conflict
from fastapi import APIRouter, HTTPException, Request
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from pydantic import Field, TypeAdapter

from server.agent.chat import append_user_message, extract_reply, extract_worker_payload
from server.agent.graph import build_graph
from server.agent.state import AgentState
from server.api.chat import ChatRequest, ChatResponse
from server.api.database import Db, Owner, get_factory
from server.settings import Settings
from server.storage.datasets import InMemoryDatasetStore

router = APIRouter(tags=["Чат с сохранением в БД"])
codec = TypeAdapter(list[AnyMessage])


class StoredRequest(ChatRequest):
    """Явная привязка чата к подготовленной версии."""

    split_id: int | None = Field(
        None, gt=0, description="Номер разбиения в этой загрузке"
    )


class StoredResponse(ChatResponse):
    """Ссылка на черновик, проверенный по сохранённому профилю."""

    configuration_id: int | None = Field(
        None, description="ID созданной версии параметров"
    )


def _submitted(messages: list[AnyMessage]) -> TrainingRequest | None:
    """Находит аргументы именно того вызова, который вернул артефакт."""
    for result in reversed(messages):
        if (
            isinstance(result, ToolMessage)
            and result.name == "submit_config"
            and result.artifact is not None
        ):
            for msg in reversed(messages):
                if isinstance(msg, AIMessage):
                    for call in msg.tool_calls:
                        if (
                            call["id"] == result.tool_call_id
                            and call["name"] == "submit_config"
                        ):
                            return TrainingRequest.model_validate(call["args"])
            raise Conflict("Не удалось восстановить параметры конфигурации")
    return None


@router.post("/api/v1/chat", response_model_exclude_none=True)
def chat(body: StoredRequest, request: Request, owner: Owner) -> StoredResponse:
    """Загружает один снимок, отпускает соединение до вызова LLM и сохраняет ход."""
    llm: BaseChatModel | None = request.app.state.db_chat_llm
    if llm is None:
        raise HTTPException(503, "Не настроена модель для чата")
    factory = get_factory(request)
    store = InMemoryDatasetStore()
    with factory.begin() as db:
        session = chats.open_chat(
            db, owner, body.session_id, body.dataset_id, body.split_id
        )
        previous = codec.validate_python(chats.load_messages(db, owner, session.id))
        if session.dataset_id:
            store.register(
                datasets.get_facts(db, owner, session.dataset_id, session.split_id)
            )
    settings: Settings = request.app.state.db_chat_settings
    graph = build_graph(
        llm,
        settings.agent_max_iterations,
        datasets=store,
        max_context_bytes=settings.agent_context_bytes,
    )
    messages = append_user_message(previous, body.message)
    initial: AgentState = {"messages": messages, "iterations": 0}
    if session.dataset_id:
        initial["dataset_id"] = session.dataset_id
    all_messages = graph.invoke(initial)["messages"]
    new = all_messages[len(messages) :]
    reply, awaiting = extract_reply(all_messages[-1])
    payload = extract_worker_payload(new)
    draft = _submitted(new)
    config_id = None
    with factory.begin() as db:
        chats.save_messages(
            db,
            owner,
            session.id,
            session.revision,
            [m.model_dump(mode="json") for m in all_messages],
        )
        if draft is not None:
            config_id = configurations.save_draft(db, owner, session.id, draft)
    return StoredResponse(
        reply=reply, awaiting_user=awaiting, config=payload, configuration_id=config_id
    )


@router.post("/configurations/{configuration_id}/confirm", status_code=204)
def confirm(configuration_id: int, owner: Owner, db: Db) -> None:
    """Подтверждает одну версию. Отправкой в очередь управляет модуль обучения."""
    configurations.confirm_configuration(db, owner, configuration_id)
