"""Фабрика чат-модели из настроек приложения."""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

from server.settings import Settings


def create_llm(settings: Settings) -> BaseChatModel:
    """Создаёт чат-модель по строке из настроек."""

    if not settings.llm_model:
        raise KeyError('Отсутствует переменная среды "AUTOML_LLM_MODEL"')

    if not settings.llm_api_key:
        raise KeyError('Отсутствует переменная среды "AUTOML_LLM_API_KEY"')

    if not settings.llm_base_url:
        raise KeyError('Отсутствует переменная среды "AUTOML_LLM_BASE_URL"')

    return ChatOpenAI(
        model=settings.llm_model.removeprefix("openai:"),
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        timeout=30,
    )
