"""Юнит-тесты view-модели подтверждения постановки задачи."""

from automl_core.task_definition import TaskDefinition
from server.web.views.confirmation import build_confirmation_view


def test_build_confirmation_view_from_task() -> None:
    """Блок подтверждения повторяет постановку задачи."""
    task = TaskDefinition(target="label", problem_type="binary")

    view = build_confirmation_view(task)

    assert view.target == "label"
    assert view.problem_type == "binary"
