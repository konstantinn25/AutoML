"""Двухфазный цикл диалога агента: постановка задачи, подтверждение, конфигурация."""

from collections.abc import Iterator
from contextlib import contextmanager

from automl_core.task_definition import TaskDefinition
from automl_core.worker_payload import WorkerPayload
from automl_db.errors import Conflict
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session, sessionmaker
from typeguard import check_type

from server.agent.chat import (
    append_user_message,
    extract_reply,
    extract_task_definition,
    extract_training_request,
    extract_worker_payload,
)
from server.agent.state import AgentState
from server.agent.tool_events import ToolEventCallback, ToolUsageEvent
from server.service.errors import (
    DatasetNotReadyError,
    DialogError,
    FactPreparationError,
    InvalidSessionStateError,
    SessionOwnershipError,
    UnknownDatasetError,
    UnknownSessionError,
)
from server.service.graphs import Graph, GraphBuilder
from server.service.prepare import TrainPreparer
from server.storage.datasets import DatasetRecord, DatasetStore
from server.storage.dialogs import DialogRecord, DialogStatus, DialogStore
from server.storage.messages import MessagesStore

_EMPTY_REPLY = "(агент вернул пустой ответ)"

# Фабрика транзакций режима PostgreSQL; None - локальный режим без БД.
type DialogFactory = sessionmaker[Session] | None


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
    configuration_id: int | None = Field(
        default=None,
        description="Номер сохранённой версии настроек; только режим PostgreSQL",
    )
    tool_events: list[ToolUsageEvent] = Field(
        default_factory=list,
        description="События исполнения тулов за ход в порядке исполнения",
    )


class DialogService:
    """Проводит ходы диалога и переключение фаз; используется API и CLI."""

    _messages: MessagesStore
    _dialogs: DialogStore
    _datasets: DatasetStore
    _graphs: GraphBuilder
    _preparer: TrainPreparer

    def __init__(
        self,
        *,
        messages: MessagesStore,
        dialogs: DialogStore,
        datasets: DatasetStore,
        graphs: GraphBuilder,
        preparer: TrainPreparer,
    ) -> None:
        """Принимает хранилища, реестр графов и подготовитель train."""
        self._messages = messages
        self._dialogs = dialogs
        self._datasets = datasets
        self._graphs = graphs
        self._preparer = preparer

    def start_dialog_session(
        self,
        db: Session | None,
        user_id: int,
        dataset_id: str,
        *,
        split_id: int | None = None,
    ) -> DialogRecord:
        """Создаёт или возвращает единственную сессию пары (пользователь, датасет)."""
        record = self._dataset(db, dataset_id, user_id, split_id=split_id)

        status: DialogStatus = (
            "configuring" if record.facts.train is not None else "discussion"
        )

        return self._dialogs.get_or_create(
            db, user_id, dataset_id, status=status, split_id=split_id
        )

    def get_session(
        self, db: Session | None, session_id: str, user_id: int
    ) -> DialogRecord:
        """Возвращает сессию после проверки владельца."""
        return self._session(db, session_id, user_id)

    async def run_turn(
        self,
        factory: DialogFactory,
        dialog_id: str,
        user_id: int,
        message: str,
        on_tool_event: ToolEventCallback | None = None,
    ) -> TurnResult:
        """
        Проводит один ход цикла агента, обновляет историю и фазу сессии.

        Чтение выполняется до вызова LLM, запись - после; соединение не
        удерживается на время работы модели.
        """
        with _transaction(factory) as db:
            session = self._session(db, dialog_id, user_id)
            record = self._dataset(
                db, session.dataset_id, user_id, split_id=session.split_id
            )
            graph = self._graphs.get(record.facts)
            history = self._messages.load_history(db, user_id, dialog_id)

        messages = append_user_message(history, message)

        initial: AgentState = {"messages": messages, "iterations": 0}

        state, tool_events = await _run_graph(graph, initial, on_tool_event)

        reply, awaiting_user = extract_reply(state["messages"][-1])

        new_messages = state["messages"][len(messages) :]

        task = extract_task_definition(new_messages)
        config = extract_worker_payload(new_messages)
        draft = extract_training_request(new_messages)

        if draft is not None and session.split_id is None:
            # черновик настроек требует закреплённой версии выборок
            draft = None

        with _transaction(factory) as db:
            configuration_id = self._messages.save(
                db, user_id, dialog_id, state["messages"], draft=draft
            )

            if task is not None and record.facts.train is None:
                _ = self._dialogs.update_status(db, dialog_id, "awaiting_confirmation")

        return TurnResult(
            reply=reply if reply else _EMPTY_REPLY,
            awaiting_user=awaiting_user,
            task=task,
            config=config,
            configuration_id=configuration_id,
            tool_events=tool_events,
        )

    async def confirm_task(
        self, factory: DialogFactory, session_id: str, user_id: int
    ) -> DialogRecord:
        """Готовит train по подтверждённой постановке вне графа агента."""
        with _transaction(factory) as db:
            session = self._session(db, session_id, user_id)
            record = self._dataset(
                db, session.dataset_id, user_id, split_id=session.split_id
            )

            if session.status != "awaiting_confirmation":
                raise InvalidSessionStateError(
                    "Нет постановки задачи, ожидающей подтверждения"
                )

            task = extract_task_definition(
                self._messages.load_history(db, user_id, session_id)
            )

            if task is None:
                raise InvalidSessionStateError(
                    "Постановка задачи не найдена в истории сессии"
                )

        try:
            prepared = await self._preparer(record, task)
        except DialogError:
            raise
        except (ValueError, LookupError) as error:
            raise FactPreparationError(
                f"Подготовка train не выполнена: {error}"
            ) from error

        with _transaction(factory) as db:
            _ = self._datasets.update_facts(
                db,
                record.dataset_id,
                user_id,
                prepared.facts,
                split_id=prepared.split_id,
            )

            self._graphs.invalidate(record.dataset_id)

            return self._dialogs.update_status(
                db, session_id, "configuring", split_id=prepared.split_id
            )

    def _session(
        self, db: Session | None, session_id: str, user_id: int
    ) -> DialogRecord:
        """Читает сессию и проверяет владельца."""
        record = self._dialogs.get(db, session_id)
        if record is None:
            raise UnknownSessionError()

        if record.user_id != user_id:
            raise SessionOwnershipError()

        return record

    def _dataset(
        self,
        db: Session | None,
        dataset_id: str,
        user_id: int,
        *,
        split_id: int | None = None,
    ) -> DatasetRecord:
        """Читает датасет владельца; неподготовленный профиль - ошибка 409."""
        try:
            record = self._datasets.get(db, dataset_id, user_id, split_id=split_id)
        except Conflict as error:
            raise DatasetNotReadyError(str(error)) from error

        if record is None:
            raise UnknownDatasetError()

        return record


@contextmanager
def _transaction(factory: DialogFactory) -> Iterator[Session | None]:
    """Открывает короткую транзакцию БД или передаёт None локальному режиму."""
    if factory is None:
        yield None
    else:
        with factory.begin() as db:
            yield db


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
