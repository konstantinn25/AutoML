"""Блок подтверждения постановки задачи, ожидающей решения пользователя."""

from automl_core.task_definition import TaskDefinition
from pydantic import BaseModel, Field


class ConfirmationView(BaseModel):
    """Постановка задачи, ожидающая подтверждения пользователя."""

    target: str = Field(description="Имя колонки таргета")
    problem_type: str = Field(description="Тип задачи: binary, multiclass, regression")


def build_confirmation_view(task: TaskDefinition) -> ConfirmationView:
    """Собирает блок подтверждения из проверенной постановки задачи."""
    return ConfirmationView(target=task.target, problem_type=task.problem_type)
