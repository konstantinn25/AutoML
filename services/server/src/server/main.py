"""Фабрика сервера; реальная LLM создаётся при запуске приложения."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from automl_core.facts import DatasetFacts
from fastapi import FastAPI
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph.state import CompiledStateGraph

from server.agent.graph import build_graph
from server.agent.llm import create_llm
from server.agent.state import AgentState
from server.agent.tools.dataset import dataset_tools
from server.api.chat import router as chat_router
from server.settings import Settings
from server.storage.datasets import InMemoryDatasetStore
from server.storage.interface import ChatStore
from server.storage.memory import InMemoryChatStore


def create_app(
    settings: Settings | None = None,
    llm: BaseChatModel | None = None,
    store: ChatStore | None = None,
    datasets: InMemoryDatasetStore | None = None,
) -> FastAPI:
    """Создаёт API с изолированным хранилищем фактов и истории.

    Факты загружаются до цикла и неизменны, поэтому для каждого
    зарегистрированного датасета граф собирается один раз со своим набором тулов.
    """
    settings = settings or Settings()
    datasets = datasets or InMemoryDatasetStore()

    if settings.dataset_facts_path:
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
        # Модель по настройкам создаётся при старте, когда загружен .env.
        app.state.graphs = graphs_for()
        yield

    app = FastAPI(title="AutoML Server", lifespan=lifespan)
    if llm is not None:
        # Внедрённая модель (тесты): графы собираются сразу, lifespan не активируется.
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
