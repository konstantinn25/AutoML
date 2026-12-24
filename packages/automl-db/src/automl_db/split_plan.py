"""Согласованные правила подготовки одной версии выборок."""

from typing import Literal, Self

from automl_core.facts import TaskType
from pydantic import Field, NaiveDatetime, model_validator

from .schemas import Contract, SplitSpec, Text


class Shuffle(Contract):
    """Доли от всех объектов, классов или групп до первого деления."""

    method: Literal["random", "stratified", "group"] = Field(
        description="Случайное, стратифицированное или групповое разбиение"
    )
    seed: int = Field(default=42, ge=0, description="Начальное состояние генератора")
    test: float = Field(default=0.2, gt=0, lt=1, description="Доля теста")
    validation: float = Field(default=0.1, ge=0, lt=1, description="Доля валидации")
    group: Text | None = Field(default=None, description="Идентификатор группы")

    @model_validator(mode="after")
    def check_rule(self) -> Self:
        """Проверяет доли и обязательный ключ группировки."""
        if self.test + self.validation >= 1:
            raise ValueError("Нужно оставить часть данных для обучения")
        if (self.method == "group") != (self.group is not None):
            raise ValueError("Колонка group нужна только для группового разбиения")
        return self


class ByTime(Contract):
    """Границы периодов фиксируются до обучения в локальном времени датасета."""

    method: Literal["time"] = Field(default="time", description="По времени")
    time: Text = Field(description="Момент прогноза или год при указании month")
    month: Text | None = Field(default=None, description="Месяц в отдельной колонке")
    known_at: Text | None = Field(default=None, description="Когда стал известен исход")
    validation_start: NaiveDatetime | None = Field(
        default=None, description="Начало валидации включительно"
    )
    test_start: NaiveDatetime = Field(description="Начало теста включительно")

    @model_validator(mode="after")
    def check_periods(self) -> Self:
        """Запрещает неверный порядок периодов."""
        if self.month and self.month == self.time:
            raise ValueError("Год и месяц задаются разными столбцами")
        if self.validation_start and self.validation_start >= self.test_start:
            raise ValueError("Валидация должна предшествовать тесту")
        return self


class SplitPlan(Contract):
    """Правила чтения и подтверждённый состав входа модели."""

    target: Text = Field(description="Подтверждённый таргет")
    problem_type: TaskType = Field(description="Тип задачи")
    features: list[Text] = Field(min_length=1, description="Доступные признаки")
    rule: Shuffle | ByTime = Field(discriminator="method", description="Разбиение")
    source: Literal["table", "olist"] = Field(default="table", description="Вид входа")
    member: str | None = Field(default=None, min_length=1, description="CSV внутри ZIP")
    sep: str = Field(default=",", pattern=r"^[,;\t]$", description="Разделитель CSV")
    categorical: list[Text] = Field(default_factory=list, description="Коды категорий")
    missing: list[str] | None = Field(default=None, description="Явные коды пропусков")

    @model_validator(mode="after")
    def check_columns(self) -> Self:
        """Служебные поля и таргет не должны стать предикторами."""
        rule = self.rule
        if isinstance(rule, ByTime):
            keys = {rule.time, rule.month, rule.known_at}
        else:
            keys = {rule.group}
            if rule.method == "stratified" and self.problem_type == "regression":
                raise ValueError("Для стратификации нужны классы")
        names = set(self.features)
        if self.target in keys or names.intersection(keys | {self.target}):
            raise ValueError("Разделите предикторы, таргет и служебные колонки")
        if len(names) != len(self.features) or not set(self.categorical) <= names:
            raise ValueError("Проверьте список признаков и категорий")
        if self.source == "olist" and not (
            isinstance(rule, ByTime)
            and rule.time == "order_purchase_timestamp"
            and rule.known_at == "order_delivered_customer_date"
            and rule.month is None
            and self.target == "late_delivery"
            and self.problem_type == "binary"
            and self.member is None
        ):
            raise ValueError("Для Olist нужны даты покупки и появления метки")
        return self

    def spec(self) -> SplitSpec:
        """Упаковывает параметры в существующий контракт БД без новой миграции."""
        return SplitSpec(
            target=self.target,
            problem_type=self.problem_type,
            method=self.rule.method,
            split_params={"plan": self.model_dump(mode="json")},
        )
