"""Контракт согласованной конфигурации и адаптер к существующему worker."""

from data_analysis.dataset_tools import build_configuration_profile
from pydantic import BaseModel, Field, JsonValue

from automl_core.configuration_builder import build_base_config, build_settings
from automl_core.constants import IMBALANCE_THRESHOLD
from automl_core.facts import DatasetFacts, FactError, train_profile
from automl_core.training_request import TrainingRequest
from automl_core.validation import get_validation_params


class WorkerPayload(BaseModel):
    """Конфигурация и настройки вывода для worker, хранятся вне контекста LLM."""

    dataset_id: str
    train_fingerprint: str
    config: dict[str, JsonValue]
    settings: dict[str, JsonValue]

    warnings: list[str] = Field(
        default_factory=list, description="Предупреждения перед подтверждением обучения"
    )

    @property
    def ignored_columns(self) -> list[str]:
        """Возвращает только имена исключённых признаков."""
        names = self.config.get("ignored_columns", [])
        if not isinstance(names, list):
            raise ValueError("Ожидался список исключённых столбцов")
        result: list[str] = []
        for name in names:
            if not isinstance(name, str):
                raise ValueError("Ожидалось имя столбца")
            result.append(name)
        return result


def build_configuration_warnings(
    facts: DatasetFacts,
    available_features: set[str],
) -> list[str]:
    """Формирует предупреждения на основе профиля данных и конфигурации."""

    warnings: list[str] = []

    # Проверка дисбаланса классов
    if facts.balance is not None:
        ratio = facts.balance.imbalance_ratio

        if ratio is not None and ratio >= IMBALANCE_THRESHOLD:
            warnings.append(
                f"Обнаружен сильный дисбаланс классов ({ratio:.1f}:1). "
                "Рекомендуется проверить выбор метрики качества."
            )

    # Проверка потенциальных утечек данных
    leakage_codes = {
        "target_copy",
        "class_proxy",
        "missingness_proxy",
        "high_target_correlation",
        "target_sum",
    }

    if any(
        issue.status == "suspected"
        and issue.code in leakage_codes
        and issue.columns
        and set(issue.columns).issubset(available_features)
        for issue in facts.leakage
    ):
        warnings.append(
            "Обнаружена потенциальная утечка данных. "
            "Проверьте происхождение признаков и их доступность "
            "на момент предсказания."
        )

    # Проверка доступности признаков
    if any(
        issue.code == "availability_unknown"
        and available_features.intersection(issue.columns)
        for issue in facts.leakage
    ):
        warnings.append(
            "Доступность некоторых признаков на момент предсказания не подтверждена."
        )

    return warnings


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

    available = set(train.columns) - {request.target} - set(profile.columns_to_exclude)
    if not available:
        raise FactError(
            "После исключения столбцов не осталось входных признаков для обучения модели."
        )

    get_validation_params(config)

    return WorkerPayload(
        dataset_id=facts.dataset_id,
        train_fingerprint=train.fingerprint,
        config=config,
        settings=build_settings(request),
        warnings=build_configuration_warnings(facts, available),
    )
