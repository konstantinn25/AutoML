from fastapi import FastAPI
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph.state import CompiledStateGraph

from server.agent.graph import build_graph
from server.agent.llm import create_llm
from server.agent.state import AgentState
from server.api.chat import router as chat_router
from server.settings import Settings
from server.storage.interface import ChatStore
from server.storage.memory import InMemoryChatStore


def create_app(
    settings: Settings | None = None,
    llm: BaseChatModel | None = None,
    store: ChatStore | None = None,
) -> FastAPI:
    """Создаёт FastAPI-приложение"""

    settings = settings or Settings()

    graph: CompiledStateGraph[AgentState, None, AgentState, AgentState] = build_graph(
        llm=llm or create_llm(settings),
        max_iterations=settings.agent_max_iterations,
    )

    app = FastAPI(title="AutoML Server")

    app.state.graph = graph
    app.state.store = store or InMemoryChatStore()

    app.include_router(chat_router, prefix="/api/v1")

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
