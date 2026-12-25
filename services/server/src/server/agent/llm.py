"""Фабрика чат-модели из настроек приложения."""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

from server.settings import Settings


def create_llm(settings: Settings) -> BaseChatModel:
    """Создаёт чат-модель по строке из настроек."""

    if settings.llm_model is None:
        raise KeyError('Отсутствует переменная среды "AUTOML_LLM_MODEL"')

    if settings.llm_api_key is None:
        raise KeyError('Отсутствует переменная среды "AUTOML_LLM_API_KEY"')

    if settings.llm_base_url is None:
        raise KeyError('Отсутствует переменная среды "AUTOML_LLM_BASE_URL"')

    return ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        timeout=30,
    )
