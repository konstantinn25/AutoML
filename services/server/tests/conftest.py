from collections.abc import Callable
from typing import Any, override

import pandas as pd
import pytest
from automl_core.facts import DatasetFacts, prepare_facts
from data_analysis.dataset_profile import ColumnProfile, DatasetProfile
from fastapi import FastAPI
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from server.main import create_app
from server.storage.datasets import InMemoryDatasetStore
from server.storage.memory import InMemoryChatStore

TEST_DATASET_ID = "test-dataset"


def structure_facts_for_test() -> DatasetFacts:
    """Минимальные структурные факты: механике диалога достаточно базовых тулов."""
    column = ColumnProfile(
        dtype="int64", kind="numeric", n_missing=0, n_unique=2, max_frequency=1
    )

    profile = DatasetProfile(
        scope="structure",
        n_rows=2,
        n_duplicate_rows=0,
        columns={"a": column},
    )

    return DatasetFacts(dataset_id=TEST_DATASET_ID, structure=profile)


def train_facts_for_test(dataset_id: str = TEST_DATASET_ID) -> DatasetFacts:
    """Факты с подготовленной обучающей частью: доступны терминальные submit-тулы."""
    train = pd.DataFrame(
        {
            "id": range(80),
            "label": [0, 1] * 40,
            "feature": [float(value) for value in range(80)],
        }
    )

    return prepare_facts(
        dataset_id,
        None,
        train,
        target="label",
        problem_type="binary",
        approved_labels=[0, 1],
    )


def train_dataset_store(dataset_id: str = TEST_DATASET_ID) -> InMemoryDatasetStore:
    """Хранилище с единственным датасетом, у которого подготовлен train."""
    store = InMemoryDatasetStore()
    store.register(train_facts_for_test(dataset_id))
    return store


class ScriptedChatModel(BaseChatModel):
    """
    Детерминированная фейковая модель: отдаёт заготовленные ответы по очереди.

    Последний ответ повторяется при исчерпании списка, поэтому сценарии
    с несколькими ходами диалога всегда завершаются предсказуемо.
    """

    responses: list[AIMessage]
    _index: int = 0

    @override
    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        """Игнорирует привязку тулов: сценарий ответов задаётся тестом"""
        return self

    @property
    @override
    def _llm_type(self) -> str:
        """Идентификатор типа модели"""
        return "scripted-chat-model"

    @override
    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Возвращает следующий заготовленный ответ"""
        response = self.responses[min(self._index, len(self.responses) - 1)]

        self._index += 1

        return ChatResult(generations=[ChatGeneration(message=response)])


@pytest.fixture()
def make_llm() -> Callable[[list[AIMessage]], ScriptedChatModel]:
    """Фабрика скриптованной модели с заданными ответами"""

    def _make(responses: list[AIMessage]) -> ScriptedChatModel:
        return ScriptedChatModel(responses=responses)

    return _make


@pytest.fixture()
def make_app(
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
) -> Callable[..., FastAPI]:
    """Фабрика приложения с подменённой моделью и чистым in-memory хранилищем

    Без явного хранилища фактов регистрируется минимальный структурный датасет:
    привязка датасета обязательна для любого хода диалога.
    """

    def _make(
        responses: list[AIMessage],
        datasets: InMemoryDatasetStore | None = None,
    ) -> FastAPI:
        if datasets is None:
            datasets = InMemoryDatasetStore()
            datasets.register(structure_facts_for_test())
        return create_app(
            llm=make_llm(responses), store=InMemoryChatStore(), datasets=datasets
        )

    return _make
