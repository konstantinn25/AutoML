"""Тул уточняющего вопроса пользователю."""

from langchain_core.tools import tool
from pydantic import BaseModel, Field


class AskUserArgs(BaseModel):
    question: str = Field(
        description="Уточняющий вопрос пользователю на естественном языке",
        min_length=1,
    )


@tool(
    "ask_user",
    description=(
        "Задать пользователю уточняющий вопрос."
        "Используй, когда для продолжения не хватает информации."
    ),
    args_schema=AskUserArgs,
)
def ask_user(question: str) -> str:
    """
    Прерывает цикл агента и возвращает вопрос пользователю.

    Внутри графа тул не исполняется: маршрутизатор завершает ход при его вызове,
    а ответ пользователя приходит следующим ходом как результат тула.
    """
    return question
