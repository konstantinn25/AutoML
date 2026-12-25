"""Тул submit_task: постановка задачи до подготовки train."""

from typing import Any

from automl_core.facts import DatasetFacts, FactError
from automl_core.task_definition import TaskDefinition, validate_task
from langchain_core.tools import BaseTool, tool


def make_submit_task_tool(facts: DatasetFacts) -> BaseTool:
    """Создаёт тул постановки задачи; проверка идёт по структурному профилю."""

    @tool(
        "submit_task",
        description=(
            "Подтвердить постановку задачи: таргет и тип задачи. "
            "Доступен до подготовки train; после подтверждения пользователь "
            "запускает подготовку обучающей части."
        ),
        args_schema=TaskDefinition,
    )
    def submit_task(**kwargs: Any) -> TaskDefinition:
        """Проверяет постановку задачи против структуры."""
        if facts.train is not None:
            raise FactError(
                "Обучающая часть уже подготовлена; используйте submit_config."
            )

        task = TaskDefinition.model_validate(kwargs)
        validate_task(facts, task)

        return task

    return submit_task
