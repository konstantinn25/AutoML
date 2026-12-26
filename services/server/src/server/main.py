"""Фабрика сервера; реальная LLM создаётся при запуске приложения."""

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from automl_core.facts import DatasetFacts
from automl_db.schemas import ProfileJob
from fastapi import FastAPI
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy import Engine

from server.agent.graph import build_graph
from server.agent.llm import create_llm
from server.agent.state import AgentState
from server.agent.tools.dataset import dataset_tools
from server.api.chat import router as chat_router
from server.api.database import StorageSettings, mount_database
from server.api.db_chat import router as db_chat_router
from server.api.forward import router as forward_router
from server.api.training import router as training_router
from server.settings import Settings
from server.storage.datasets import InMemoryDatasetStore
from server.storage.interface import ChatStore
from server.storage.memory import InMemoryChatStore


def create_app(
    settings: Settings | None = None,
    llm: BaseChatModel | None = None,
    store: ChatStore | None = None,
    datasets: InMemoryDatasetStore | None = None,
    *,
    storage_settings: StorageSettings | None = None,
    engine: Engine | None = None,
    enqueue_profile: Callable[[ProfileJob], None] | None = None,
) -> FastAPI:
    """Создаёт API с изолированным хранилищем фактов и истории.

    В локальном режиме факты загружаются до цикла. Для каждого зарегистрированного
    датасета граф собирается один раз со своим набором тулов.
    В режиме PostgreSQL чат получает историю и факты владельца из БД перед ходом.
    """
    settings = settings or Settings()
    storage_settings = storage_settings or StorageSettings()
    db_mode = (
        (engine is not None or storage_settings.database_url is not None)
        and datasets is None
        and store is None
    )
    datasets = datasets or InMemoryDatasetStore()
    if not db_mode and settings.dataset_facts_path:
        datasets.register(
            DatasetFacts.model_validate_json(
                Path(settings.dataset_facts_path).read_text(encoding="utf-8")
            )
        )

    def graphs_for() -> dict[
        str, CompiledStateGraph[AgentState, None, AgentState, AgentState]
    ]:
        model = llm or create_llm(settings)
        return {
            facts.dataset_id: build_graph(
                model,
                settings.agent_max_iterations,
                tools=dataset_tools(facts),
            )
            for facts in datasets.all()
        }

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            if db_mode:
                if (
                    llm is None
                    and settings.llm_model
                    and settings.llm_api_key
                    and settings.llm_base_url
                ):
                    app.state.db_chat_llm = create_llm(settings)
            elif llm is None:
                app.state.graphs = graphs_for()
            yield
        finally:
            database.close()

    app = FastAPI(title="AutoML Server", lifespan=lifespan)
    database = mount_database(app, storage_settings, engine)
    database.enqueue_profile = enqueue_profile
    app.include_router(training_router)
    app.include_router(forward_router)
    if db_mode:
        app.state.db_chat_settings = settings
        app.state.db_chat_llm = llm
        app.include_router(db_chat_router)
    else:
        if llm is not None:
            app.state.graphs = graphs_for()
        app.state.store = store or InMemoryChatStore()
        app.state.datasets = datasets
        app.state.session_datasets = {}
        app.include_router(chat_router, prefix="/api/v1")

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
