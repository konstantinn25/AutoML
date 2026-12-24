from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, override

import pytest
from fastapi import FastAPI
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import SecretStr
from server.auth.jwt import create_access_token
from server.main import create_app
from server.service.container import AppContainer, build_container
from server.service.registration import register_raw_dataset
from server.settings import Settings
from server.storage.datasets import InMemoryDatasetStore
from server.storage.dialogs import InMemoryDialogStore
from server.storage.messages import InMemoryMessagesStore

TEST_DATASET_ID = "test-dataset"

TEST_USERNAME = "tester"
TEST_PASSWORD = "test-password"

TEST_USER_ID = 1

TEST_JWT_SECRET = "test-secret-0123456789abcdef0123456789"
_STREAM_PIECE_SIZE = 8


def _fresh_message(message: BaseMessage) -> BaseMessage:
    """Копия заготовленного ответа без идентификатора сообщения."""
    fresh = message.model_copy(deep=True)
    fresh.id = None

    return fresh


TEST_SETTINGS = Settings(
    jwt_secret=SecretStr(TEST_JWT_SECRET),
    jwt_algorithm="HS256",
    jwt_expire_minutes=30,
    auth_username=TEST_USERNAME,
    auth_password=SecretStr(TEST_PASSWORD),
    database_url=None,
)

DATASET_CSV = "a,label\n1,0\n2,1\n3,0\n4,1\n"

DATASET_CSV_ENCODED = DATASET_CSV.encode("utf-8")


def write_raw_dataset(tmp_path: Path, name: str = TEST_DATASET_ID) -> Path:
    """Создаёт небольшой CSV: числовой признак и бинарный таргет."""
    path = tmp_path / f"{name}.csv"
    _ = path.write_text(DATASET_CSV, encoding="utf-8")

    return path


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

        return ChatResult(
            generations=[ChatGeneration(message=_fresh_message(response))]
        )

    @override
    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        """
        Стримит заготовленный ответ кусками для проверки потоковой обработки.

        Сообщение с вызовом тула отдаётся одним куском вместе с ``tool_calls``:
        при агрегации потока вызов тула терять нельзя.
        Пустой текст всё равно даёт один кусок, иначе поток окажется пустым.
        """
        result = self._generate(messages, stop=stop, run_manager=run_manager)
        message = result.generations[0].message

        if isinstance(message, AIMessage) and message.tool_calls:
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content=message.text,
                    additional_kwargs=message.additional_kwargs,
                    tool_calls=message.tool_calls,
                )
            )
            return

        content = message.text

        pieces = [
            content[start : start + _STREAM_PIECE_SIZE]
            for start in range(0, len(content), _STREAM_PIECE_SIZE)
        ] or [""]

        for piece in pieces:
            yield ChatGenerationChunk(message=AIMessageChunk(content=piece))


@pytest.fixture()
def make_llm() -> Callable[[list[AIMessage]], ScriptedChatModel]:
    """Фабрика скриптованной модели с заданными ответами"""

    def _make(responses: list[AIMessage]) -> ScriptedChatModel:
        return ScriptedChatModel(responses=responses)

    return _make


@pytest.fixture()
def make_container(
    make_llm: Callable[[list[AIMessage]], ScriptedChatModel],
    tmp_path: Path,
) -> Callable[..., AppContainer]:
    """
    Фабрика контейнера со скриптованной моделью и чистыми in-memory хранилищами.

    Единственный датасет регистрируется из временного CSV и принадлежит
    тестовому пользователю; состав датасетов задаёт вызывающий код.
    """

    def _make(
        responses: list[AIMessage],
        dataset_name: str = TEST_DATASET_ID,
    ) -> AppContainer:
        datasets = InMemoryDatasetStore()

        _ = register_raw_dataset(
            datasets,
            write_raw_dataset(tmp_path, dataset_name),
            owner_id=TEST_USER_ID,
        )

        return build_container(
            TEST_SETTINGS,
            llm=make_llm(responses),
            messages=InMemoryMessagesStore(),
            dialogs=InMemoryDialogStore(),
            datasets=datasets,
        )

    return _make


@pytest.fixture()
def make_app(
    make_container: Callable[..., AppContainer],
) -> Callable[..., FastAPI]:
    """Фабрика приложения на контейнере с подменённой моделью"""

    def _make(responses: list[AIMessage], **kwargs: Any) -> FastAPI:
        return create_app(container=make_container(responses, **kwargs))

    return _make


@pytest.fixture()
def auth_headers() -> dict[str, str]:
    """Заголовок Authorization с валидным токеном тестового аккаунта."""
    token = create_access_token(TEST_USER_ID, TEST_USERNAME, TEST_SETTINGS)

    return {"Authorization": f"Bearer {token}"}


@pytest.fixture()
def auth_credentials() -> dict[str, str]:
    """Учётные данные тестового сервисного аккаунта."""
    return {"username": TEST_USERNAME, "password": TEST_PASSWORD}
