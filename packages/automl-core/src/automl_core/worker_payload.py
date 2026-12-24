"""Контракт согласованной конфигурации и адаптер к существующему worker."""

from typing import Any

from data_analysis.dataset_tools import build_configuration_profile
from pydantic import BaseModel

from automl_core.configuration_builder import build_base_config, build_settings
from automl_core.facts import DatasetFacts, FactError, train_profile
from automl_core.training_request import TrainingRequest
from automl_core.validation import get_validation_params


class WorkerPayload(BaseModel):
    """Конфигурация и настройки вывода для worker, хранятся вне контекста LLM."""

    dataset_id: str
    train_fingerprint: str
    config: dict[str, Any]
    settings: dict[str, Any]


def build_worker_payload(
    facts: DatasetFacts, request: TrainingRequest
) -> WorkerPayload:
    """Собирает payload worker из контракта агента; валидацию выполняют модели."""
    train = train_profile(facts)

    if request.target != facts.target or request.task_type != facts.problem_type:
        raise FactError("Таргет или тип задачи не соответствует подготовленному train")

    if not train.fingerprint:
        raise FactError("Отсутствует отпечаток train")

    profile = build_configuration_profile(
        train,
        label=request.target,
        problem_type=request.task_type,
        balance=facts.balance,
        positive_class=request.positive_class,
        approved_exclusions=dict.fromkeys(
            request.excluded_columns, "Согласовано в диалоге"
        ),
        issues=facts.leakage,
    )

    config = build_base_config(request, profile)

    get_validation_params(config)

    return WorkerPayload(
        dataset_id=facts.dataset_id,
        train_fingerprint=train.fingerprint,
        config=config,
        settings=build_settings(request),
    )
