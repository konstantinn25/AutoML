"""Ленивая сборка и кэш графов агента по состоянию фактов датасета."""

from collections.abc import Callable
from threading import Lock

from automl_core.facts import DatasetFacts
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph.state import CompiledStateGraph

from server.agent.graph import build_graph
from server.agent.state import AgentState
from server.agent.tools.dataset import dataset_tools

Graph = CompiledStateGraph[AgentState, None, AgentState, AgentState]


class GraphRegistry:
    """Собирает граф при первом обращении и кэширует до смены фазы фактов."""

    _llm_factory: Callable[[], BaseChatModel]
    _llm: BaseChatModel | None
    _graphs: dict[tuple[str, bool], Graph]
    _max_iterations: int
    _lock: Lock

    def __init__(
        self,
        llm_factory: Callable[[], BaseChatModel],
        max_iterations: int,
    ) -> None:
        """Принимает фабрику модели; сама модель и кэш живут в экземпляре."""
        self._llm_factory = llm_factory
        self._llm = None
        self._graphs = {}
        self._max_iterations = max_iterations
        self._lock = Lock()

    def get(self, facts: DatasetFacts) -> Graph:
        """Возвращает кэшированный граф; при отсутствии собирает новый."""
        key = (facts.dataset_id, facts.train is not None)

        with self._lock:
            graph = self._graphs.get(key)
            if graph is None:
                graph = build_graph(
                    self._model(),
                    self._max_iterations,
                    tools=dataset_tools(facts),
                )
                self._graphs[key] = graph

            return graph

    def invalidate(self, dataset_id: str) -> None:
        """Сбрасывает кэш датасета после подготовки train."""
        with self._lock:
            for key in [key for key in self._graphs if key[0] == dataset_id]:
                del self._graphs[key]

    def _model(self) -> BaseChatModel:
        """Создаёт LLM лениво; вызывается под блокировкой."""
        if self._llm is None:
            self._llm = self._llm_factory()

        return self._llm
