"""Юнит-тесты view-модели панели конфигурации."""

from typing import Any

from automl_core.worker_payload import WorkerPayload
from server.web.views.config import build_config_view


def _payload(config: dict[str, Any]) -> WorkerPayload:
    """Собирает payload с заданной конфигурацией обучения."""
    return WorkerPayload(
        dataset_id="test-dataset",
        train_fingerprint="abc123",
        config=config,
        settings={"return_leaderboard": True},
    )


def test_build_config_view_shows_only_config_fields() -> None:
    """Панель содержит параметры обучения, а не прочие поля payload."""
    view = build_config_view(
        _payload(
            {"label": "label", "problem_type": "binary", "presets": "medium_quality"}
        )
    )

    assert [field.name for field in view.fields] == [
        "label",
        "problem_type",
        "presets",
    ]

    values = {field.name: field.value for field in view.fields}

    assert values["label"] == "label"
    assert values["problem_type"] == "binary"
    assert values["presets"] == "medium_quality"


def test_build_config_view_excludes_dataset_and_fingerprint() -> None:
    """Идентификатор датасета и отпечаток train в панель не попадают."""
    view = build_config_view(_payload({"label": "label"}))

    names = [field.name for field in view.fields]

    assert "dataset_id" not in names
    assert "train_fingerprint" not in names
    assert "settings" not in names


def test_build_config_view_formats_lists_as_json() -> None:
    """Списки и словари рендерятся форматированным JSON, скаляры - строками."""
    view = build_config_view(
        _payload({"ignored_columns": ["leak", "id"], "time_limit": 360})
    )

    values = {field.name: field.value for field in view.fields}

    assert values["ignored_columns"] == '[\n  "leak",\n  "id"\n]'
    assert values["time_limit"] == "360"


def test_build_config_view_keeps_unicode() -> None:
    """JSON значений не экранирует кириллицу."""
    view = build_config_view(_payload({"примечание": "исключено в диалоге"}))

    assert "исключено в диалоге" in view.fields[0].value
