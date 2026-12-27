"""Юнит-тесты ленивого реестра графов агента."""

from automl_core.facts import DatasetFacts
from data_analysis.dataset_profile import ColumnProfile, DatasetProfile
from langchain_core.messages import AIMessage
from server.service.graphs import CachedGraphBuilder, FreshGraphBuilder

from tests.conftest import ScriptedChatModel


def structure_facts(dataset_id: str, train_ready: bool) -> DatasetFacts:
    """Факты с флагом готовности train; содержимое профиля не важно для реестра."""
    column = ColumnProfile(
        dtype="int64", kind="numeric", n_missing=0, n_unique=2, max_frequency=1
    )

    facts = DatasetFacts(
        dataset_id=dataset_id,
        structure=DatasetProfile(
            scope="structure", n_rows=2, n_duplicate_rows=0, columns={"a": column}
        ),
        has_tuning_data=False,
    )

    if not train_ready:
        return facts

    return DatasetFacts(
        dataset_id=dataset_id,
        structure=facts.structure,
        train=DatasetProfile(
            scope="train", n_rows=2, n_duplicate_rows=0, columns={"a": column}
        ),
        target="a",
        problem_type="regression",
        has_tuning_data=False,
    )


def test_llm_created_lazily_once() -> None:
    """Модель создаётся при первой сборке графа и переиспользуется"""
    creations: list[int] = []
    graphs: list[object] = []

    def factory() -> ScriptedChatModel:
        """Считает создания модели."""
        creations.append(1)
        return ScriptedChatModel(responses=[AIMessage(content="ok")])

    registry = CachedGraphBuilder(factory, 8)

    graphs.append(registry.get(structure_facts("dataset-1", train_ready=False)))
    graphs.append(registry.get(structure_facts("dataset-2", train_ready=False)))

    assert len(creations) == 1
    assert all(graph is not None for graph in graphs)


def test_fresh_graph_builder_rebuilds_per_turn() -> None:
    """Построитель без кэша собирает граф на каждый ход по свежим фактам"""
    creations: list[int] = []

    def factory() -> ScriptedChatModel:
        """Считает создания модели."""
        creations.append(1)
        return ScriptedChatModel(responses=[AIMessage(content="ok")])

    builder = FreshGraphBuilder(factory, 8)

    first = builder.get(structure_facts("dataset-1", train_ready=False))
    second = builder.get(structure_facts("dataset-1", train_ready=True))

    assert first is not second
    assert len(creations) == 1

    builder.invalidate("dataset-1")
