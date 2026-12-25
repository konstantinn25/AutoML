"""Контракт постановки задачи, согласованной в диалоге до подготовки train."""

from pydantic import BaseModel, ConfigDict, Field

from automl_core.facts import DatasetFacts, FactError, TaskType


class TaskDefinition(BaseModel):
    """
    Подтверждённые таргет и тип задачи; передаётся вне контекста модели.

    Проверяется против структурного профиля тулом ``submit_task``.
    """

    model_config = ConfigDict(extra="forbid")

    target: str = Field(min_length=1, description="Подтверждённое имя таргета")
    problem_type: TaskType = Field(
        description="Тип задачи: binary, multiclass, regression"
    )


def validate_task(facts: DatasetFacts, task: TaskDefinition) -> None:
    """Проверяет таргет и тип задачи по правилам подготовки фактов."""
    column = facts.structure.columns.get(task.target)

    if column is None:
        raise FactError(
            "Колонки таргета нет в датасете; проверьте имя тулом search_columns."
        )

    if task.problem_type == "binary" and column.n_unique != 2:
        raise FactError("Для binary нужен таргет ровно с двумя классами.")

    if task.problem_type in ("multiclass", "regression") and column.n_unique < 3:
        raise FactError(
            "Для multiclass и regression нужно не менее трёх различных значений таргета."
        )
