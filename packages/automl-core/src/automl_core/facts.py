"""Подготовленные факты датасета; не содержат исходный DataFrame."""

from collections import Counter
from typing import Any, Literal

import pandas as pd
from data_analysis.analysis_utils import check_frame
from data_analysis.data_quality import (
    DataIssue,
    detect_leakage,
    detect_problematic_features,
)
from data_analysis.dataset_analysis import (
    get_class_balance,
    prepare_class_balance,
    profile_dataset,
)
from data_analysis.dataset_profile import (
    ClassBalance,
    DatasetProfile,
    ScalarValue,
)
from data_analysis.dataset_tools import (
    Correlations,
    class_balance_for_agent,
    detect_outliers,
    get_column_statistics,
    get_correlations,
    get_missingness_pattern,
)
from pydantic import BaseModel, ConfigDict, Field, model_validator

TaskType = Literal["binary", "multiclass", "regression"]
Role = Literal["target", "datetime", "identifier", "group"]


class FactError(ValueError):
    """Отказ чтения подготовленных фактов; текст безопасен для передачи модели."""


class DatasetFacts(BaseModel):
    """Структура и отдельно рассчитанные факты для подтверждённого train."""

    model_config = ConfigDict(extra="forbid")
    dataset_id: str = Field(min_length=1, max_length=128)
    structure: DatasetProfile
    has_tuning_data: bool = Field(
        False, description="Подготовлена отдельная выборка для валидации"
    )
    train: DatasetProfile | None = None
    target: str | None = None
    problem_type: TaskType | None = None
    balance: ClassBalance | None = None
    approved_labels: list[ScalarValue] = Field(default_factory=list)
    quality: list[DataIssue] = Field(default_factory=list)
    leakage: list[DataIssue] = Field(default_factory=list)
    correlations: Correlations | None = None

    @model_validator(mode="after")
    def validate_facts(self) -> "DatasetFacts":
        """Проверяет согласованность структуры и обучающей части."""
        if self.structure.scope != "structure":
            raise ValueError("Нужен структурный профиль")

        if self.train is None:
            if (
                any(
                    x is not None
                    for x in (
                        self.target,
                        self.problem_type,
                        self.balance,
                        self.correlations,
                    )
                )
                or self.quality
                or self.leakage
                or self.approved_labels
            ):
                raise ValueError("Факты настройки требуют train")
            return self

        if self.train.scope != "train" or self.train.sampled:
            raise ValueError("Нужен полный профиль train")

        if self.target not in self.train.columns or self.problem_type is None:
            raise ValueError("Не подтверждены таргет и тип задачи")

        if set(self.train.columns) != set(self.structure.columns):
            raise ValueError("Схемы structure и train различаются")

        if self.structure.dataset_version != self.train.dataset_version:
            raise ValueError("Профили разных версий датасета")

        if self.train.n_rows > (self.structure.source_n_rows or self.structure.n_rows):
            raise ValueError("Train больше исходной таблицы")

        if self.problem_type == "regression" and self.balance is not None:
            raise ValueError("Баланс классов неприменим к регрессии")

        if self.problem_type != "regression" and (
            self.balance is None
            or self.balance.scope != "train"
            or self.balance.sampled
            or self.balance.target != self.target
            or self.balance.source_fingerprint != self.train.fingerprint
        ):
            raise ValueError("Баланс не соответствует train")

        if self.correlations is not None and (
            self.correlations.target != self.target
            or self.correlations.source_rows != self.train.n_rows
        ):
            raise ValueError("Корреляции не соответствуют train")

        return self


def prepare_facts(
    dataset_id: str,
    structure: DatasetProfile | None,
    train_df: pd.DataFrame,
    *,
    target: str,
    problem_type: TaskType,
    has_tuning_data: bool = False,
    approved_labels: list[ScalarValue] | None = None,
    feature_availability: dict[str, bool | None] | None = None,
    correlation_top_n: int = 100,
    correlation_max_rows: int | None = 4096,
    max_pair_columns: int | None = 20,
    missingness_max_rows: int | None = 4096,
) -> DatasetFacts:
    """Выполняется worker после внешнего разбиения, вне графа."""
    check_frame(train_df)
    if target not in train_df or problem_type not in {
        "binary",
        "multiclass",
        "regression",
    }:
        raise ValueError("Нужны подтверждённые таргет и тип задачи")

    # Согласованность типа задачи и таргета: те же правила, что в detect_leakage.
    n_classes = int(train_df[target].nunique(dropna=True))
    if (
        (problem_type == "binary" and n_classes != 2)
        or (problem_type == "multiclass" and n_classes < 3)
        or (problem_type == "regression" and n_classes < 3)
    ):
        raise ValueError("Таргет не соответствует выбранному типу задачи")

    if structure is not None and (
        structure.scope != "structure"
        or set(structure.columns) != set(train_df.columns)
    ):
        raise ValueError("Структурный профиль не соответствует train")

    train = profile_dataset(
        train_df,
        scope="train",
        dataset_version=(structure.dataset_version if structure else dataset_id),
        missingness_max_rows=missingness_max_rows,
    )
    # Без исходного профиля используем схему train, не пересчитывая статистики.
    if structure is None:
        structure = train.model_copy(update={"scope": "structure"})

    balance = None

    if problem_type != "regression":
        try:
            balance = get_class_balance(train, target)
        except ValueError:
            balance = prepare_class_balance(train, train_df, target)

    return DatasetFacts(
        has_tuning_data=has_tuning_data,
        dataset_id=dataset_id,
        structure=structure,
        train=train,
        target=target,
        problem_type=problem_type,
        balance=balance,
        approved_labels=approved_labels or [],
        quality=detect_problematic_features(train, target=target),
        leakage=detect_leakage(
            train_df,
            target,
            problem_type=problem_type,
            feature_availability=feature_availability,
            max_pair_columns=max_pair_columns,
        ),
        correlations=get_correlations(
            train_df,
            target,
            problem_type=problem_type,
            top_n=correlation_top_n,
            max_rows=correlation_max_rows,
        ),
    )


def train_profile(facts: DatasetFacts) -> DatasetProfile:
    """Не подменяет train общим структурным профилем."""
    if facts.train is None:
        raise FactError(
            "Сначала подтвердите таргет и подготовьте обучающую часть вне графа"
        )
    return facts.train


def dataset_summary(facts: DatasetFacts) -> dict[str, Any]:
    """Краткая сводка, размер которой не зависит от числа столбцов."""
    profile = facts.structure
    return {
        "scope": profile.scope,
        "sampled": profile.sampled,
        "n_rows": profile.source_n_rows or profile.n_rows,
        "profile_rows": profile.n_rows,
        "n_columns": profile.n_columns,
        "kinds": dict(Counter(c.kind for c in profile.columns.values())),
        "candidate_roles": dict(
            Counter(r for c in profile.columns.values() for r in c.candidate_roles)
        ),
        "train_ready": facts.train is not None,
        "train_rows": facts.train.n_rows if facts.train else None,
        "target": facts.target,
        "problem_type": facts.problem_type,
        "train_duplicate_rows": facts.train.n_duplicate_rows if facts.train else None,
        "train_high_missing_columns": (
            sum(
                c.n_missing / facts.train.n_rows > 0.5
                for c in facts.train.columns.values()
            )
            if facts.train
            else None
        ),
        "train_constant_columns": (
            sum(c.n_unique == 1 for c in facts.train.columns.values())
            if facts.train
            else None
        ),
    }


def column_records(
    facts: DatasetFacts,
    *,
    query: str = "",
    role: Role | None = None,
    kind: str | None = None,
) -> list[dict[str, Any]]:
    """Поиск по схеме, без исходных категорий или статистик будущего test."""
    return [
        {
            "name": name,
            "kind": col.kind,
            "dtype": col.dtype,
            "roles": sorted(col.candidate_roles),
            "temporal_kind": col.temporal_kind,
        }
        for name, col in facts.structure.columns.items()
        if query.casefold() in name.casefold()
        and (role is None or role in col.candidate_roles)
        and (kind is None or col.kind == kind)
    ]


def statistics(facts: DatasetFacts, column: str) -> dict[str, Any]:
    """Получает агрегаты одного столбца без раскрытия значений."""
    return get_column_statistics(train_profile(facts), column).model_dump(mode="json")


def outliers(facts: DatasetFacts, column: str) -> dict[str, Any]:
    """Получает доли выбросов из сохранённого профиля."""
    return detect_outliers(train_profile(facts), column).model_dump(mode="json")


def missingness(facts: DatasetFacts) -> dict[str, Any]:
    """Возвращает сохранённые факты о пропусках train."""
    return get_missingness_pattern(train_profile(facts), for_agent=True).model_dump(
        mode="json"
    )


def agent_balance(facts: DatasetFacts, target: str) -> dict[str, Any]:
    """Читает сохранённый баланс подтверждённого таргета."""
    train_profile(facts)
    if facts.target != target or facts.balance is None:
        raise FactError("Баланс для указанного таргета не подготовлен")

    return class_balance_for_agent(
        facts.balance, approved_labels=facts.approved_labels
    ).model_dump(mode="json")


def correlations(facts: DatasetFacts) -> dict[str, Any]:
    """Возвращает сохранённые top-N корреляции train."""
    train_profile(facts)
    if facts.correlations is None:
        raise FactError("Корреляции не подготовлены")
    return facts.correlations.model_dump(mode="json")


def issues(
    facts: DatasetFacts,
    *,
    source: Literal["quality", "leakage"],
    code: str | None = None,
    column: str | None = None,
    severity: Literal["info", "warning", "critical"] | None = None,
) -> list[dict[str, Any]]:
    """Фильтрует сохранённые предупреждения; фильтр относится к выдаче, не расчёту."""
    found = facts.quality if source == "quality" else facts.leakage
    return [
        issue.model_dump(mode="json")
        for issue in found
        if (code is None or issue.code == code)
        and (column is None or column in issue.columns)
        and (severity is None or issue.severity == severity)
    ]
