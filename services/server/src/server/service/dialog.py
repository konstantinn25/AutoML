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
    DialogOwnershipError,
    FactPreparationError,
    InvalidDialogStateError,
    UnknownDatasetError,
    UnknownDialogError,
)
from server.service.graphs import Graph, GraphBuilder
from server.service.prepare import TrainPreparer
from server.service.worker import WorkerStub, submit_dialog
from server.storage.datasets import DatasetRecord, DatasetStore
from server.storage.dialogs import DialogRecord, DialogStatus, DialogStore
from server.storage.messages import MessagesStore

_EMPTY_REPLY = "(агент вернул пустой ответ)"

_CONTINUE_CONFIGURATION_MESSAGE = (
    "Постановка задачи подтверждена; обучающая часть подготовлена. "
    "Собери конфигурацию обучения."
)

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
    _worker: WorkerStub

    def __init__(
        self,
        *,
        messages: MessagesStore,
        dialogs: DialogStore,
        datasets: DatasetStore,
        graphs: GraphBuilder,
        preparer: TrainPreparer,
        worker: WorkerStub,
        factory: DialogFactory = None,
    ) -> None:
        """Принимает хранилища, реестр графов, подготовитель train и заглушку worker."""
        self._messages = messages
        self._dialogs = dialogs
        self._datasets = datasets
        self._graphs = graphs
        self._preparer = preparer
        self._worker = worker
        self._factory = factory

    def start_dialog(
        self,
        db: Session | None,
        user_id: int,
        dataset_id: str,
        *,
        split_id: int | None = None,
    ) -> DialogRecord:
        """Создаёт или возвращает единственный диалог пары (пользователь, датасет)."""
        record = self._dataset(db, dataset_id, user_id, split_id=split_id)

        status: DialogStatus = (
            "configuring" if record.facts.train is not None else "discussion"
        )

        return self._dialogs.get_or_create(
            db, user_id, dataset_id, status=status, split_id=split_id
        )

    def get_dialog(
        self, db: Session | None, dialog_id: str, user_id: int
    ) -> DialogRecord:
        """Возвращает диалог после проверки владельца."""
        return self._dialog(db, dialog_id, user_id)

    async def run_turn(
        self,
        factory: DialogFactory,
        dialog_id: str,
        user_id: int,
        message: str,
        on_tool_event: ToolEventCallback | None = None,
    ) -> TurnResult:
        """
        Проводит один ход цикла агента, обновляет историю и фазу диалога.

        Чтение выполняется до вызова LLM, запись - после; соединение не
        удерживается на время работы модели.
        """
        with transaction(factory) as db:
            dialog = self._dialog(db, dialog_id, user_id)
            record = self._dataset(
                db, dialog.dataset_id, user_id, split_id=dialog.split_id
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
        draft = extract_training_request(new_messages) if config is not None else None

        if draft is not None and dialog.split_id is None:
            # черновик настроек требует закреплённой версии выборок
            draft = None

        with transaction(factory) as db:
            configuration_id = self._messages.save(
                db, user_id, dialog_id, state["messages"], draft=draft
            )

            if task is not None and record.facts.train is None:
                _ = self._dialogs.update_status(db, dialog_id, "awaiting_confirmation")
            elif config is not None:
                _ = self._dialogs.update_status(db, dialog_id, "config_ready")

        return TurnResult(
            reply=reply if reply else _EMPTY_REPLY,
            awaiting_user=awaiting_user,
            task=task,
            config=config,
            configuration_id=configuration_id,
            tool_events=tool_events,
        )

    async def confirm_task(
        self, factory: DialogFactory, dialog_id: str, user_id: int
    ) -> DialogRecord:
        """Готовит train по подтверждённой постановке вне графа агента."""
        with transaction(factory) as db:
            dialog = self._dialog(db, dialog_id, user_id)
            record = self._dataset(
                db, dialog.dataset_id, user_id, split_id=dialog.split_id
            )

            if dialog.status != "awaiting_confirmation":
                raise InvalidDialogStateError(
                    "Нет постановки задачи, ожидающей подтверждения"
                )

            task = extract_task_definition(
                self._messages.load_history(db, user_id, dialog_id)
            )

            if task is None:
                raise InvalidDialogStateError(
                    "Постановка задачи не найдена в истории диалога"
                )

        try:
            prepared = await self._preparer(record, task)
        except DialogError:
            raise
        except (ValueError, LookupError) as error:
            raise FactPreparationError(
                f"Подготовка train не выполнена: {error}"
            ) from error

        with transaction(factory) as db:
            _ = self._datasets.update_facts(
                db,
                record.dataset_id,
                user_id,
                prepared.facts,
                split_id=prepared.split_id,
            )

            self._graphs.invalidate(record.dataset_id)

            return self._dialogs.update_status(
                db, dialog_id, "configuring", split_id=prepared.split_id
            )

    def launch_training(
        self, db: Session | None, dialog_id: str, user_id: int
    ) -> DialogRecord:
        """Запускает обучение в Celery или сохраняет локальную конфигурацию без БД."""
        dialog = self._dialog(db, dialog_id, user_id)

        if dialog.status != "config_ready":
            raise InvalidDialogStateError("Нет конфигурации, ожидающей запуска")

        payload = extract_worker_payload(
            self._messages.load_history(db, user_id, dialog_id)
        )
        if payload is None:
            raise InvalidDialogStateError("Конфигурация не найдена в истории диалога")

        if db is not None and self._factory is not None:
            job_id = submit_dialog(self._factory, user_id, dialog_id, payload)
            updated = self._dialogs.update_status(db, dialog_id, "training")
            return updated.model_copy(update={"job_id": job_id})

        self._worker.submit(dialog_id, payload)

        return self._dialogs.update_status(db, dialog_id, "training")

    def _dialog(self, db: Session | None, dialog_id: str, user_id: int) -> DialogRecord:
        """Читает диалог и проверяет владельца."""
        record = self._dialogs.get(db, dialog_id)
        if record is None:
            raise UnknownDialogError()

        if record.user_id != user_id:
            raise DialogOwnershipError()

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
def transaction(factory: DialogFactory) -> Iterator[Session | None]:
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
