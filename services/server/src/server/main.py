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
    """Создаёт API с изолированным хранилищем фактов и истории."""
    settings = settings or Settings()
    datasets = datasets or InMemoryDatasetStore()
    if settings.dataset_facts_path:
        datasets.register(
            DatasetFacts.model_validate_json(
                Path(settings.dataset_facts_path).read_text(encoding="utf-8")
            )
        )

    def graph_for(
        model: BaseChatModel,
    ) -> CompiledStateGraph[AgentState, None, AgentState, AgentState]:
        return build_graph(
            model,
            settings.agent_max_iterations,
            datasets=datasets,
            max_context_bytes=settings.agent_context_bytes,
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if llm is None:
            app.state.graph = graph_for(create_llm(settings))
        yield

    app = FastAPI(title="AutoML Server", lifespan=lifespan)
    if llm is not None:
        app.state.graph = graph_for(llm)
    app.state.store = store or InMemoryChatStore()
    app.state.datasets = datasets
    app.state.session_datasets = {}
    app.include_router(chat_router, prefix="/api/v1")

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
