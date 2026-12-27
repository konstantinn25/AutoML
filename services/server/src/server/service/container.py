"""Составной корень сервиса: настройки, хранилища и цикл диалога."""

from collections.abc import Callable

from automl_db.schemas import ProfileJob
from langchain_core.language_models.chat_models import BaseChatModel
from sqlalchemy import Engine
from worker.profiling import run_profile_job

from server.agent.llm import create_llm
from server.service.dialog import DialogService
from server.service.graphs import (
    CachedGraphBuilder,
    FreshGraphBuilder,
    GraphBuilder,
)
from server.service.prepare import (
    DbSplitPreparer,
    TrainPreparer,
    prepare_facts_from_raw,
)
from server.service.registration import register_datasets_from_settings
from server.service.worker import WorkerStub
from server.settings import Settings
from server.storage.database import Database
from server.storage.datasets import DatasetStore, DbDatasetStore, InMemoryDatasetStore
from server.storage.dialogs import DbDialogStore, DialogStore, InMemoryDialogStore
from server.storage.messages import (
    DbMessagesStore,
    InMemoryMessagesStore,
    MessagesStore,
)


class AppContainer:
    """Единая типизированная точка доступа к зависимостям приложения."""

    settings: Settings
    database: Database | None
    messages: MessagesStore
    dialogs: DialogStore
    datasets: DatasetStore
    dialog_service: DialogService
    worker: WorkerStub

    def __init__(
        self,
        *,
        settings: Settings,
        database: Database | None,
        messages: MessagesStore,
        dialogs: DialogStore,
        datasets: DatasetStore,
        dialog_service: DialogService,
        worker: WorkerStub,
    ) -> None:
        """Хранит настройки, хранилища, сервис диалога и заглушку worker."""
        self.settings = settings
        self.database = database
        self.messages = messages
        self.dialogs = dialogs
        self.datasets = datasets
        self.dialog_service = dialog_service
        self.worker = worker


def build_container(
    settings: Settings,
    *,
    engine: Engine | None = None,
    llm: BaseChatModel | None = None,
    enqueue_profile: Callable[[ProfileJob], None] | None = None,
    messages: MessagesStore | None = None,
    dialogs: DialogStore | None = None,
    datasets: DatasetStore | None = None,
    preparer: TrainPreparer | None = None,
    worker: WorkerStub | None = None,
) -> AppContainer:
    """
    Собирает контейнер; внедрённые хранилища и модель используются как есть.

    При настроенном PostgreSQL применяются хранилища на БД, граф собирается
    на каждый ход, а train готовится пайплайном worker.
    Без БД - хранилища в памяти, регистрация датасетов из настроек и кэш графов.
    Модель создаётся лениво, при первой сборке графа.
    """
    database: Database | None = None

    if engine is not None or settings.database_url is not None:
        database = Database(settings, engine)

        def profile(job: ProfileJob) -> None:
            """Публикует профиль загрузки в общем хранилище."""
            assert database is not None
            run_profile_job(database.factory, database.storage_root, job)

        database.enqueue_profile = enqueue_profile or profile

    llm_factory = _llm_factory(settings, llm)

    if (
        database is not None
        and messages is None
        and dialogs is None
        and datasets is None
    ):
        messages = DbMessagesStore()
        dialogs = DbDialogStore()
        datasets = DbDatasetStore(database.storage_root)
        graphs: GraphBuilder = FreshGraphBuilder(
            llm_factory, settings.agent_max_iterations
        )
        preparer = (
            preparer or DbSplitPreparer(database.factory, database.storage_root).prepare
        )
    else:
        register_from_settings = datasets is None
        messages = messages or InMemoryMessagesStore()
        dialogs = dialogs or InMemoryDialogStore()
        datasets = datasets or InMemoryDatasetStore()

        if register_from_settings:
            register_datasets_from_settings(datasets, settings)

        graphs = CachedGraphBuilder(llm_factory, settings.agent_max_iterations)
        preparer = preparer or prepare_facts_from_raw

    worker = worker or WorkerStub()

    dialog = DialogService(
        messages=messages,
        dialogs=dialogs,
        datasets=datasets,
        graphs=graphs,
        preparer=preparer,
        factory=database.factory if database else None,
        worker=worker,
    )

    return AppContainer(
        settings=settings,
        database=database,
        messages=messages,
        dialogs=dialogs,
        datasets=datasets,
        dialog_service=dialog,
        worker=worker,
    )


def _llm_factory(
    settings: Settings, llm: BaseChatModel | None
) -> Callable[[], BaseChatModel]:
    """Откладывает создание модели до первой сборки графа."""

    def factory() -> BaseChatModel:
        """Возвращает внедрённую модель или создаёт по настройкам."""
        return llm if llm is not None else create_llm(settings)

    return factory
