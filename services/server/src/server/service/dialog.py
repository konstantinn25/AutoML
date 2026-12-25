"""Двухфазный цикл диалога агента: постановка задачи, подтверждение, конфигурация."""

from automl_core.task_definition import TaskDefinition
from automl_core.worker_payload import WorkerPayload
from pydantic import BaseModel, Field
from typeguard import check_type

from server.agent.chat import (
    append_user_message,
    extract_reply,
    extract_task_definition,
    extract_worker_payload,
)
from server.agent.state import AgentState
from server.agent.tool_events import ToolEventCallback, ToolUsageEvent
from server.service.errors import (
    DialogError,
    FactPreparationError,
    InvalidSessionStateError,
    SessionOwnershipError,
    UnknownDatasetError,
    UnknownSessionError,
)
from server.service.graphs import Graph, GraphRegistry
from server.service.prepare import TrainPreparer
from server.storage.datasets import DatasetRecord, DatasetStore
from server.storage.interface import ChatStore
from server.storage.sessions import SessionRecord, SessionStatus, SessionStore

_EMPTY_REPLY = "(агент вернул пустой ответ)"


class TurnResult(BaseModel):
    """Итог одного хода диалога."""

    reply: str = Field(description="Текст ответа агента либо заданный им вопрос")
    awaiting_user: bool = Field(
        description="True, если агент задал вопрос и ждёт ответа пользователя",
    )
    task: TaskDefinition | None = Field(
        default=None,
        description="Постановка задачи, ожидающая подтверждения пользователя",
    )
    config: WorkerPayload | None = Field(
        default=None,
        description="Проверенный payload worker, если отправлен в текущем ходе",
    )
    tool_events: list[ToolUsageEvent] = Field(
        default_factory=list,
        description="События исполнения тулов за ход в порядке исполнения",
    )

    # @model_serializer
    # def _serialize(self) -> dict[str, Any]:
    #     """Готовит JSON хода: события тулов полные, пустые task/config опускаются."""
    #     payload: dict[str, Any] = {
    #         "reply": self.reply,
    #         "awaiting_user": self.awaiting_user,
    #         "tool_events": [
    #             event.model_dump(mode="json") for event in self.tool_events
    #         ],
    #     }
    #
    #     if self.task is not None:
    #         payload["task"] = self.task.model_dump(mode="json")
    #
    #     if self.config is not None:
    #         payload["config"] = self.config.model_dump(mode="json")
    #
    #     return payload


class DialogService:
    """Проводит ходы диалога и переключение фаз; используется API и CLI."""

    _chats: ChatStore
    _sessions: SessionStore
    _datasets: DatasetStore
    _graphs: GraphRegistry
    _preparer: TrainPreparer

    def __init__(
        self,
        *,
        chats: ChatStore,
        sessions: SessionStore,
        datasets: DatasetStore,
        graphs: GraphRegistry,
        preparer: TrainPreparer,
    ) -> None:
        """Принимает хранилища, реестр графов и подготовитель train."""
        self._chats = chats
        self._sessions = sessions
        self._datasets = datasets
        self._graphs = graphs
        self._preparer = preparer

    def start_session(self, user_id: str, dataset_id: str) -> SessionRecord:
        """Создаёт или возвращает единственную сессию пары (пользователь, датасет)."""
        record = self._dataset(dataset_id, user_id)
        status: SessionStatus = (
            "configuring" if record.facts.train is not None else "discussion"
        )

        return self._sessions.get_or_create(user_id, dataset_id, status=status)

    def get_session(self, session_id: str, user_id: str) -> SessionRecord:
        """Возвращает сессию после проверки владельца."""
        return self._session(session_id, user_id)

    async def run_turn(
        self,
        session_id: str,
        user_id: str,
        message: str,
        on_tool_event: ToolEventCallback | None = None,
    ) -> TurnResult:
        """Проводит один ход цикла агента, обновляет историю и фазу сессии."""
        session = self._session(session_id, user_id)
        record = self._dataset(session.dataset_id, user_id)
        graph = self._graphs.get(record.facts)

        messages = append_user_message(self._chats.load_history(session_id), message)

        initial: AgentState = {"messages": messages, "iterations": 0}

        state, tool_events = await _run_graph(graph, initial, on_tool_event)

        self._chats.save(session_id, state["messages"])

        reply, awaiting_user = extract_reply(state["messages"][-1])

        new_messages = state["messages"][len(messages) :]

        task = extract_task_definition(new_messages)
        config = extract_worker_payload(new_messages)

        if task is not None and record.facts.train is None:
            _ = self._sessions.update_status(session_id, "awaiting_confirmation")

        return TurnResult(
            reply=reply if reply else _EMPTY_REPLY,
            awaiting_user=awaiting_user,
            task=task,
            config=config,
            tool_events=tool_events,
        )

    async def confirm_task(self, session_id: str, user_id: str) -> SessionRecord:
        """Готовит train по подтверждённой постановке вне графа агента."""
        session = self._session(session_id, user_id)
        record = self._dataset(session.dataset_id, user_id)

        if session.status != "awaiting_confirmation":
            raise InvalidSessionStateError(
                "Нет постановки задачи, ожидающей подтверждения"
            )

        task = extract_task_definition(self._chats.load_history(session_id))
        if task is None:
            raise InvalidSessionStateError(
                "Постановка задачи не найдена в истории сессии"
            )

        try:
            facts = await self._preparer(record, task)
        except DialogError:
            raise
        except (ValueError, KeyError) as error:
            raise FactPreparationError(
                f"Подготовка train не выполнена: {error}"
            ) from error

        _ = self._datasets.update_facts(record.dataset_id, facts)
        self._graphs.invalidate(record.dataset_id)

        return self._sessions.update_status(session_id, "configuring")

    def _session(self, session_id: str, user_id: str) -> SessionRecord:
        """Читает сессию и проверяет владельца."""
        record = self._sessions.get(session_id)
        if record is None:
            raise UnknownSessionError()

        if record.user_id != user_id:
            raise SessionOwnershipError()

        return record

    def _dataset(self, dataset_id: str, user_id: str) -> DatasetRecord:
        """Читает датасет владельца."""
        record = self._datasets.get(dataset_id, user_id)
        if record is None:
            raise UnknownDatasetError()

        return record


async def _run_graph(
    graph: Graph,
    initial: AgentState,
    on_tool_event: ToolEventCallback | None,
) -> tuple[AgentState, list[ToolUsageEvent]]:
    """Запускает граф асинхронно и доставляет события тулов подписчику на лету."""
    tool_events: list[ToolUsageEvent] = []
    final: AgentState | None = None

    async for mode, payload in graph.astream(initial, stream_mode=["values", "custom"]):
        if mode == "custom" and isinstance(payload, dict):
            if payload.get("type") == "tool_usage":
                event = ToolUsageEvent.model_validate(payload)
                tool_events.append(event)

                if on_tool_event is not None:
                    await on_tool_event(event)

        elif mode == "values":
            final = check_type(payload, AgentState)

    # поток values всегда содержит финальное состояние
    assert final is not None

    return final, tool_events
