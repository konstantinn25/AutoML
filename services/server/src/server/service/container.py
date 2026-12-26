"""Составной корень сервиса: настройки, хранилища и цикл диалога."""

from langchain_core.language_models.chat_models import BaseChatModel

from server.agent.llm import create_llm
from server.service.dialog import DialogService
from server.service.graphs import GraphRegistry
from server.service.prepare import TrainPreparer, prepare_facts_from_raw
from server.service.registration import register_datasets_from_settings
from server.service.worker import WorkerStub
from server.settings import Settings
from server.storage.chats import ChatStore, InMemoryChatStore
from server.storage.datasets import DatasetStore, InMemoryDatasetStore
from server.storage.sessions import InMemorySessionStore, SessionStore


class AppContainer:
    """Единая типизированная точка доступа к зависимостям приложения."""

    settings: Settings
    chats: ChatStore
    sessions: SessionStore
    datasets: DatasetStore
    dialog: DialogService
    worker: WorkerStub

    def __init__(
        self,
        *,
        settings: Settings,
        chats: ChatStore,
        sessions: SessionStore,
        datasets: DatasetStore,
        dialog: DialogService,
        worker: WorkerStub,
    ) -> None:
        """Хранит настройки, хранилища, сервис диалога и заглушку worker."""
        self.settings = settings
        self.chats = chats
        self.sessions = sessions
        self.datasets = datasets
        self.dialog = dialog
        self.worker = worker


def build_container(
    settings: Settings,
    *,
    llm: BaseChatModel | None = None,
    chats: ChatStore | None = None,
    sessions: SessionStore | None = None,
    datasets: DatasetStore | None = None,
    preparer: TrainPreparer | None = None,
    worker: WorkerStub | None = None,
) -> AppContainer:
    """
    Собирает контейнер; внедрённые хранилища и модель используются как есть.

    Регистрация датасетов из настроек выполняется только для хранилища по
    умолчанию: явное внедрение означает, что состав датасетов задаёт вызывающий
    код. Модель создаётся лениво, при первой сборке графа.
    """
    register_from_settings = datasets is None

    chats = chats or InMemoryChatStore()
    sessions = sessions or InMemorySessionStore()
    datasets = datasets or InMemoryDatasetStore()
    worker = worker or WorkerStub()

    if register_from_settings:
        register_datasets_from_settings(datasets, settings)

    def llm_factory() -> BaseChatModel:
        """Откладывает создание модели до первого диалога."""
        return llm if llm is not None else create_llm(settings)

    dialog = DialogService(
        chats=chats,
        sessions=sessions,
        datasets=datasets,
        graphs=GraphRegistry(llm_factory, settings.agent_max_iterations),
        preparer=preparer or prepare_facts_from_raw,
        worker=worker,
    )

    return AppContainer(
        settings=settings,
        chats=chats,
        sessions=sessions,
        datasets=datasets,
        dialog=dialog,
        worker=worker,
    )
