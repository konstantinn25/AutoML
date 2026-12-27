"""Модели результатов анализа. Не зависят от LangGraph и хранилища."""

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ColumnKind = Literal["numeric", "categorical", "boolean", "datetime", "text", "unknown"]
CandidateRole = Literal["target", "datetime", "identifier", "group"]
ScalarValue = bool | int | float | str
Scope = Literal["unspecified", "structure", "train"]


class ValueCount(BaseModel):
    """Частота значения; храним отдельно от контекста LLM."""

    model_config = ConfigDict(allow_inf_nan=False)
    value: ScalarValue
    count: int = Field(gt=0)


class ClassFrequency(BaseModel):
    """Частота одного класса таргета."""

    model_config = ConfigDict(allow_inf_nan=False)
    value: ScalarValue
    count: int = Field(gt=0)
    share: float = Field(ge=0, le=1)


class ClassBalance(BaseModel):
    """Полное распределение классов train; сериализуется в составе фактов."""

    model_config = ConfigDict(allow_inf_nan=False)
    target: str
    n_labeled: int = Field(ge=0)
    n_missing: int = Field(ge=0)
    n_classes: int = Field(ge=0)
    classes: list[ClassFrequency]
    imbalance_ratio: float | None = None
    source_fingerprint: str | None = None
    scope: Scope = "train"
    sampled: bool = False

    @model_validator(mode="after")
    def validate_balance(self) -> "ClassBalance":
        """Проверяет согласованность счётчиков, меток и долей."""
        if len(self.classes) != self.n_classes:
            raise ValueError("Число классов не совпадает со списком")
        if sum(x.count for x in self.classes) != self.n_labeled:
            raise ValueError("Сумма частот не совпадает с числом размеченных строк")
        keys = {(type(x.value), x.value) for x in self.classes}
        if len(keys) != len(self.classes):
            raise ValueError("Метки классов повторяются")
        for item in self.classes:
            if not math.isclose(
                item.share, item.count / self.n_labeled, rel_tol=1e-9, abs_tol=0.0
            ):
                raise ValueError("Доля класса не согласована с частотой")
        return self


class OutlierSummary(BaseModel):
    """Границы и доля среди конечных значений; None — метод неприменим."""

    model_config = ConfigDict(allow_inf_nan=False)
    lower: float
    upper: float
    count: int = Field(ge=0)
    share: float = Field(ge=0, le=1)
    extreme_min: float | None = None
    extreme_max: float | None = None


class NumericStatistics(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    finite_count: int = Field(ge=0)
    infinite_count: int = Field(ge=0)
    minimum: int | float | None = None
    maximum: int | float | None = None
    mean: float | None = None
    std: float | None = None
    skew: float | None = None
    quantiles: dict[str, float] = Field(default_factory=dict)
    iqr: OutlierSummary | None = None
    zscore: OutlierSummary | None = None


class MissingPair(BaseModel):
    columns: tuple[str, str]
    together: int = Field(gt=0)
    jaccard: float = Field(gt=0, le=1)


class MissingnessPattern(BaseModel):
    """Совместные пропуски на явно указанном числе проверенных строк."""

    rows_checked: int = Field(gt=0)
    columns_checked: int = Field(ge=0)
    columns_with_missing: int = Field(ge=0)
    pairs: list[MissingPair] = Field(default_factory=list)
    top_limit: int = Field(gt=0)


class ColumnProfile(BaseModel):
    """Факты и возможные роли, а не окончательные решения агента."""

    dtype: str
    kind: ColumnKind
    n_missing: int = Field(ge=0)
    n_unique: int = Field(ge=0)
    max_frequency: int = Field(ge=0)
    candidate_roles: dict[CandidateRole, str] = Field(default_factory=dict)
    value_counts: list[ValueCount] | None = None
    special_values: list[ValueCount] = Field(default_factory=list)
    temporal_kind: Literal["calendar", "relative", "component"] | None = None
    date_range: tuple[str, str] | None = None
    numeric: NumericStatistics | None = None

    @model_validator(mode="after")
    def validate_counts(self) -> "ColumnProfile":
        if (self.n_unique == 0) != (self.max_frequency == 0):
            raise ValueError(
                "Уникальность и максимальная частота противоречат друг другу"
            )
        if self.value_counts is not None:
            counts = self.value_counts
            keys = {(type(x.value), x.value) for x in counts}
            if len(keys) != len(counts) or len(counts) > self.n_unique:
                raise ValueError("Некорректное распределение значений")
            if counts and max(x.count for x in counts) > self.max_frequency:
                raise ValueError("Частота превышает максимальную")
        if self.date_range and self.temporal_kind != "calendar":
            raise ValueError("Диапазон дат допустим только для календарного времени")
        return self


class DatasetProfile(BaseModel):
    """Профиль конкретной неизменной таблицы или явно обозначенной выборки."""

    n_rows: int = Field(gt=0)
    n_duplicate_rows: int = Field(ge=0)
    columns: dict[str, ColumnProfile] = Field(min_length=1)
    scope: Scope = "unspecified"
    # Версия задаётся хранилищем, отпечаток проверяет содержимое DataFrame.
    dataset_version: str | None = None
    fingerprint: str | None = None
    source_n_rows: int | None = Field(default=None, gt=0)
    missingness: MissingnessPattern | None = None
    duplicate_columns: list[tuple[str, str]] = Field(default_factory=list)

    @property
    def n_columns(self) -> int:
        return len(self.columns)

    @property
    def sampled(self) -> bool:
        return self.source_n_rows is not None and self.source_n_rows > self.n_rows

    @model_validator(mode="after")
    def validate_totals(self) -> "DatasetProfile":
        if self.n_duplicate_rows >= self.n_rows:
            raise ValueError("Количество повторных строк превышает допустимое")
        if self.source_n_rows is not None and self.source_n_rows < self.n_rows:
            raise ValueError("Выборка больше исходной таблицы")
        for name, col in self.columns.items():
            n = self.n_rows - col.n_missing
            if not name.strip() or not 0 <= col.n_unique <= n:
                raise ValueError(f"Некорректные счётчики столбца {name!r}")
            if n and (
                not col.n_unique
                or not 1 <= col.max_frequency <= n - col.n_unique + 1
                or col.max_frequency * col.n_unique < n
            ):
                raise ValueError(f"Некорректная максимальная частота {name!r}")
            if col.value_counts is not None:
                total = sum(v.count for v in col.value_counts)
                if total > n or (len(col.value_counts) == col.n_unique and total != n):
                    raise ValueError(f"Несогласованное распределение {name!r}")
            if sum(v.count for v in col.special_values) > n:
                raise ValueError(f"Некорректные специальные значения {name!r}")
            if (
                col.numeric
                and col.numeric.finite_count + col.numeric.infinite_count != n
            ):
                raise ValueError(f"Некорректные числовые счётчики {name!r}")
        for a, b in self.duplicate_columns:
            if a == b or a not in self.columns or b not in self.columns:
                raise ValueError("Некорректная пара дублирующихся столбцов")
        if self.missingness and (
            self.missingness.rows_checked > self.n_rows
            or self.missingness.columns_checked > self.n_columns
        ):
            raise ValueError("Некорректный профиль совместных пропусков")
        return self
