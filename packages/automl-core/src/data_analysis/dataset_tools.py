"""Читаемые инструменты агента и подготовка фактов для конфигуратора.

Стадии 1–2 работают с сохранённым профилем. Стадия 3 использует только train.
Значения категорий доступны внутри сервиса, но по умолчанию не уходят в LLM.
"""

import heapq
from collections.abc import Collection, Mapping
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from .analysis_utils import check_frame, correlation_values, real_numeric
from .data_quality import DataIssue
from .dataset_profile import (
    ClassBalance,
    DatasetProfile,
    MissingnessPattern,
    OutlierSummary,
    ScalarValue,
    Scope,
    ValueCount,
)


class PublicNumericStatistics(BaseModel):
    """Числовые агрегаты для LLM; экстремумы раскрываются только доверенному коду."""

    model_config = ConfigDict(allow_inf_nan=False)
    finite_count: int = Field(ge=0)
    infinite_count: int = Field(ge=0)
    mean: float | None = None
    std: float | None = None
    skew: float | None = None
    quantiles: dict[str, float] = Field(default_factory=dict)
    minimum: int | float | None = None
    maximum: int | float | None = None


class ColumnStatistics(BaseModel):
    """Публичные агрегаты столбца; исходные значения не раскрываются."""

    model_config = ConfigDict(allow_inf_nan=False)
    dtype: str
    kind: str
    n_unique: int
    n_missing: int
    missing_share: float
    max_frequency: int
    sampled: bool
    numeric: PublicNumericStatistics | None = None
    top_counts: list[int] | None = None
    top_values: list[ValueCount] | None = None


class MissingnessOverview(BaseModel):
    """Сохранённые факты о пропусках; для агента — только профиль train."""

    model_config = ConfigDict(allow_inf_nan=False)
    scope: Scope
    sampled: bool
    n_rows: int
    source_n_rows: int | None = None
    high_missingness: dict[str, float]
    pattern: MissingnessPattern | None = None


class OutlierShare(BaseModel):
    """Доля выбросов без границ и экстремумов."""

    model_config = ConfigDict(allow_inf_nan=False)
    count: int = Field(ge=0)
    share: float = Field(ge=0, le=1)


class OutlierReport(BaseModel):
    """Итоги выбросов; полные границы раскрываются только доверенному коду."""

    model_config = ConfigDict(allow_inf_nan=False)
    column: str
    sampled: bool
    finite_count: int = Field(ge=0)
    iqr: OutlierShare | None = None
    zscore: OutlierShare | None = None
    iqr_details: OutlierSummary | None = None
    zscore_details: OutlierSummary | None = None


class AgentClassFrequency(BaseModel):
    """Класс для агента; неразрешённая метка скрыта за порядковым индексом."""

    model_config = ConfigDict(allow_inf_nan=False)
    class_index: int = Field(ge=0)
    count: int = Field(gt=0)
    share: float = Field(ge=0, le=1)
    value: ScalarValue | None = None


class AgentClassBalance(BaseModel):
    """Баланс train без исходных меток, кроме явно разрешённых."""

    model_config = ConfigDict(allow_inf_nan=False)
    target: str
    n_labeled: int
    n_missing: int
    n_classes: int
    classes: list[AgentClassFrequency]
    imbalance_ratio: float | None = None
    scope: Scope
    sampled: bool


class ConfigurationProfile(BaseModel):
    """Подтверждённые решения для build_base_config; исключения уже согласованы."""

    model_config = ConfigDict(allow_inf_nan=False)
    columns: list[str]
    target_issue: str | None = None
    target_mapping: dict[str, str] = Field(default_factory=dict)
    target_classes: list[ScalarValue] | None = None
    positive_class: ScalarValue | None = None
    columns_to_exclude: list[str] = Field(default_factory=list)
    exclusion_reasons: dict[str, str] = Field(default_factory=dict)


class Correlation(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    columns: tuple[str, str]
    pearson_r: float = Field(ge=-1, le=1)
    compared_rows: int = Field(ge=2)


class Correlations(BaseModel):
    rows_checked: int
    source_rows: int
    numeric_columns: int
    target: str | None
    pairs: list[Correlation]
    target_pairs: list[Correlation]
    top_limit: int
    target_encoding: str | None = None


def get_missingness_pattern(
    profile: DatasetProfile, *, for_agent: bool = False
) -> MissingnessOverview:
    """Совместные пропуски; for_agent=True защищает контур настройки от test.

    Локальная диагностика до разбиения по-прежнему доступна. Сервис должен
    включить for_agent при передаче результата в контекст настройки модели.
    """
    if for_agent and profile.scope != "train":
        raise ValueError("Для статистик настройки агента нужен профиль train")
    return MissingnessOverview(
        scope=profile.scope,
        sampled=profile.sampled,
        n_rows=profile.n_rows,
        source_n_rows=profile.source_n_rows,
        high_missingness={
            name: col.n_missing / profile.n_rows
            for name, col in profile.columns.items()
            if col.n_missing / profile.n_rows > 0.5
        },
        pattern=profile.missingness,
    )


def get_column_statistics(
    profile: DatasetProfile, column: str, *, include_values: bool = False
) -> ColumnStatistics:
    """Читаем сохранённые факты. Значения раскрываются только доверенному коду."""
    if profile.scope != "train" and not include_values:
        raise ValueError(
            "Для статистик агента нужен профиль train; "
            "для локального анализа укажите include_values=True"
        )
    col = profile.columns[column]
    numeric: PublicNumericStatistics | None = None
    if col.numeric and (
        include_values or not col.candidate_roles.keys() & {"identifier", "group"}
    ):
        stats = col.numeric
        numeric = PublicNumericStatistics(
            finite_count=stats.finite_count,
            infinite_count=stats.infinite_count,
            mean=stats.mean,
            std=stats.std,
            skew=stats.skew,
            quantiles=stats.quantiles,
            minimum=stats.minimum if include_values else None,
            maximum=stats.maximum if include_values else None,
        )
        if not include_values and stats.finite_count < 20:
            # Малая выборка: даже агрегаты могут указывать на отдельные строки.
            numeric = PublicNumericStatistics(
                finite_count=stats.finite_count,
                infinite_count=stats.infinite_count,
            )
    return ColumnStatistics(
        dtype=col.dtype,
        kind=col.kind,
        n_unique=col.n_unique,
        n_missing=col.n_missing,
        missing_share=col.n_missing / profile.n_rows,
        max_frequency=col.max_frequency,
        sampled=profile.sampled,
        numeric=numeric,
        top_counts=(
            [x.count for x in col.value_counts[:10]]
            if col.value_counts is not None
            else None
        ),
        top_values=(
            col.value_counts[:10]
            if include_values and col.value_counts is not None
            else None
        ),
    )


def _share(summary: OutlierSummary | None) -> OutlierShare | None:
    """Проекция итога выбросов без границ и экстремумов."""
    if summary is None:
        return None
    return OutlierShare(count=summary.count, share=summary.share)


def detect_outliers(
    profile: DatasetProfile, column: str, *, include_values: bool = False
) -> OutlierReport:
    """Читаем сохранённые результаты IQR и z-score, без повторного анализа."""
    if profile.scope != "train" and not include_values:
        raise ValueError("Для анализа выбросов агентом нужен профиль train")
    stats = profile.columns[column].numeric
    return OutlierReport(
        column=column,
        sampled=profile.sampled,
        finite_count=stats.finite_count if stats else 0,
        iqr=_share(stats.iqr if stats else None),
        zscore=_share(stats.zscore if stats else None),
        iqr_details=stats.iqr if stats and include_values else None,
        zscore_details=stats.zscore if stats and include_values else None,
    )


def _standard_matrix(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = np.isfinite(values)
    # Масштабируем и центрируем столбцы перед матричными произведениями.
    values = np.where(valid, values, 0.0)
    scale = np.max(np.abs(values), axis=0)
    values /= np.where(scale > 0, scale, 1.0)
    means = values.sum(axis=0) / np.maximum(valid.sum(axis=0), 1)
    values = np.where(valid, values - means, 0.0)
    return values, valid.astype(np.float64)


def _matrix(
    df: pd.DataFrame,
    names: list[str],
    positions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.column_stack(
        [correlation_values(df[name].iloc[positions]) for name in names]
    )
    return _standard_matrix(values)


def _target_values(
    series: pd.Series, problem_type: str
) -> tuple[np.ndarray | None, str]:
    if (
        real_numeric(series)
        and np.isinf(series.to_numpy(dtype=np.float64, na_value=np.nan)).any()
    ):
        raise ValueError("Целевой столбец содержит бесконечные значения")
    if problem_type == "multiclass":
        if series.nunique() < 3:
            raise ValueError("Для многоклассового таргета требуются минимум три класса")
        # Пирсон по произвольным числовым кодам классов не имеет смысла.
        return None, "not_applicable_multiclass"
    if problem_type == "binary":
        codes, classes = pd.factorize(series, sort=False)
        if len(classes) != 2:
            raise ValueError("Для бинарного таргета требуются два класса")
        values = codes.astype(np.float64)
        values[codes < 0] = np.nan
        return values, "binary_first_seen_0_1"
    if not real_numeric(series):
        raise ValueError("Для корреляции регрессионный таргет должен быть числовым")
    return correlation_values(series), "numeric"


def _stable_pair_pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Корреляция с локальным масштабированием по общим конечным строкам."""
    valid = np.isfinite(a) & np.isfinite(b)
    x, y = a[valid], b[valid]
    if len(x) < 30 or x.min() == x.max() or y.min() == y.max():
        return float("nan")
    x /= np.max(np.abs(x)) or 1.0
    y /= np.max(np.abs(y)) or 1.0
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        r = float(np.corrcoef(x, y)[0, 1])
    return float(np.clip(r, -1, 1))


def _correlation_block(
    a: np.ndarray, am: np.ndarray, b: np.ndarray, bm: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Для каждой пары используем только строки, где известны оба значения.
    n = am.T @ bm
    safe = np.maximum(n, 1)
    sa, sb = a.T @ bm, am.T @ b
    cov = a.T @ b - sa * sb / safe
    va = (a * a).T @ bm - sa * sa / safe
    vb = am.T @ (b * b) - sb * sb / safe
    den = np.sqrt(np.maximum(va, 0) * np.maximum(vb, 0))
    r = np.divide(cov, den, out=np.zeros_like(cov), where=den > 0)
    r[(n < 30) | (den <= 0)] = np.nan
    # При разреженных данных глобальное центрирование может приводить
    # к вычитанию почти равных чисел на пересечении двух колонок.
    # Такие пары пересчитываем отдельно по исходным значениям.
    tolerance = 64 * np.finfo(np.float64).eps * safe
    unstable = (n >= 30) & ((va <= tolerance) | (vb <= tolerance))
    return np.clip(r, -1, 1), n, unstable


def get_correlations(
    train_df: pd.DataFrame,
    target: str | None = None,
    *,
    top_n: int = 20,
    max_rows: int | None = 4096,
    columns: Collection[str] | None = None,
    problem_type: Literal["binary", "multiclass", "regression"] | None = None,
) -> Correlations:
    """Топ пар Пирсона на train, с воспроизводимым срезом или полным расчётом.

    При указанном таргете нужен подтверждённый тип задачи. Для multiclass
    таргет исключается из пар признаков, а корреляция Пирсона не вычисляется.
    """
    check_frame(train_df)
    if top_n < 1 or (max_rows is not None and max_rows < 30):
        raise ValueError("Некорректный лимит корреляций")
    if target is not None and target not in train_df:
        raise ValueError("Таргет отсутствует")
    target_values, target_encoding = None, None
    if target is not None:
        if problem_type not in {"binary", "multiclass", "regression"}:
            raise ValueError(
                "Для корреляций с таргетом укажите подтверждённый тип задачи"
            )
        target_values, target_encoding = _target_values(train_df[target], problem_type)
    names = [
        name
        for name in train_df
        if isinstance(name, str) and name != target and real_numeric(train_df[name])
    ]
    if columns is not None:
        requested = set(columns)
        if requested - set(names):
            raise ValueError("Выбранные столбцы должны быть числовыми признаками")
        names = [name for name in names if name in requested]
    rows = len(train_df) if max_rows is None else min(len(train_df), max_rows)
    # При точном анализе больших таблиц не создаём матрицу n × 32 × 2.
    if rows == len(train_df) and rows > 50_000:
        return _full_correlations(
            train_df, names, target, top_n, target_values, target_encoding
        )
    positions = np.sort(
        np.random.default_rng(42).choice(
            len(train_df),
            rows,
            replace=False,
            shuffle=False,
        )
    )
    heaps: list[list[tuple[float, str, str, float, int]]] = [[], []]
    blocks = [names[i : i + 32] for i in range(0, len(names), 32)]

    def collect(
        a: np.ndarray,
        am: np.ndarray,
        b: np.ndarray,
        bm: np.ndarray,
        first: list[str],
        second: list[str],
        heap: list[tuple[float, str, str, float, int]],
        same: bool = False,
    ) -> None:
        r, n, unstable = _correlation_block(a, am, b, bm)
        # Константные/пустые колонки не имеют корреляции ни с одной парой.
        varying_a = np.any(a != 0, axis=0)
        varying_b = np.any(b != 0, axis=0)
        unstable &= varying_a[:, None] & varying_b[None, :]
        if same:
            unstable[np.tril_indices(len(first))] = False
        for x, y in np.argwhere(unstable):
            left = correlation_values(train_df[first[x]].iloc[positions])
            right = (
                target_values[positions]
                if target_values is not None and second[y] == target
                else correlation_values(train_df[second[y]].iloc[positions])
            )
            r[x, y] = _stable_pair_pearson(left, right)
        score = np.where(np.isfinite(r), np.abs(r), -1.0)
        if same:
            score[np.tril_indices(len(first))] = -1
        flat = score.ravel()
        k = min(top_n, len(flat))
        for idx in np.argpartition(flat, -k)[-k:]:
            x, y = np.unravel_index(idx, score.shape)
            if score[x, y] < 0:
                continue
            item = (
                float(score[x, y]),
                first[x],
                second[y],
                float(r[x, y]),
                int(n[x, y]),
            )
            if len(heap) < top_n:
                heapq.heappush(heap, item)
            elif item > heap[0]:
                heapq.heapreplace(heap, item)

    target_matrix = (
        _standard_matrix(target_values[positions, None])
        if target_values is not None
        else None
    )
    for i, first in enumerate(blocks):
        a, am = _matrix(train_df, first, positions)
        for j in range(i, len(blocks)):
            second = blocks[j]
            b, bm = (a, am) if j == i else _matrix(train_df, second, positions)
            collect(a, am, b, bm, first, second, heaps[0], same=j == i)
        if target_matrix is not None and target is not None:
            collect(a, am, *target_matrix, first, [target], heaps[1])

    def records(heap: list[tuple[float, str, str, float, int]]) -> list[Correlation]:
        return [
            Correlation(columns=(a, b), pearson_r=r, compared_rows=n)
            for _, a, b, r, n in sorted(heap, reverse=True)
        ]

    return Correlations(
        rows_checked=rows,
        source_rows=len(train_df),
        numeric_columns=len(names),
        target=target,
        pairs=records(heaps[0]),
        target_pairs=records(heaps[1]),
        top_limit=top_n,
        target_encoding=target_encoding,
    )


def _full_correlations(
    df: pd.DataFrame,
    names: list[str],
    target: str | None,
    top_n: int,
    target_values: np.ndarray | None,
    target_encoding: str | None,
) -> Correlations:
    """Полный режим: O(n) временной памяти на пару вместо O(n × блок)."""
    pair_heap: list[tuple[float, str, str, float, int]] = []
    target_heap: list[tuple[float, str, str, float, int]] = []

    def compare(
        a: np.ndarray,
        b: np.ndarray,
        first: str,
        second: str,
        heap: list[tuple[float, str, str, float, int]],
    ) -> None:
        valid = np.isfinite(a) & np.isfinite(b)
        n = int(valid.sum())
        if n < 30:
            return
        r = _stable_pair_pearson(a, b)
        if not np.isfinite(r):
            return
        r = float(np.clip(r, -1, 1))
        item = (abs(r), first, second, r, n)
        if len(heap) < top_n:
            heapq.heappush(heap, item)
        elif item > heap[0]:
            heapq.heapreplace(heap, item)

    for i, first in enumerate(names):
        a = correlation_values(df[first])
        for second in names[i + 1 :]:
            compare(a, correlation_values(df[second]), first, second, pair_heap)
        if target_values is not None and target is not None:
            compare(a, target_values, first, target, target_heap)

    def records(heap: list[tuple[float, str, str, float, int]]) -> list[Correlation]:
        return [
            Correlation(columns=(a, b), pearson_r=r, compared_rows=n)
            for _, a, b, r, n in sorted(heap, reverse=True)
        ]

    return Correlations(
        rows_checked=len(df),
        source_rows=len(df),
        numeric_columns=len(names),
        target=target,
        pairs=records(pair_heap),
        target_pairs=records(target_heap),
        top_limit=top_n,
        target_encoding=target_encoding,
    )


def class_balance_for_agent(
    balance: ClassBalance,
    *,
    approved_labels: Collection[ScalarValue] = (),
) -> AgentClassBalance:
    """Метки без явного разрешения заменяем локальными порядковыми кодами."""
    if balance.scope != "train" or balance.sampled:
        raise ValueError("Агенту нужен баланс полной обучающей части")
    classes = []
    for i, item in enumerate(balance.classes):
        approved = any(
            type(x) is type(item.value) and x == item.value for x in approved_labels
        )
        classes.append(
            AgentClassFrequency(
                class_index=i,
                count=item.count,
                share=item.share,
                value=item.value if approved else None,
            )
        )
    return AgentClassBalance(
        target=balance.target,
        n_labeled=balance.n_labeled,
        n_missing=balance.n_missing,
        n_classes=balance.n_classes,
        classes=classes,
        imbalance_ratio=balance.imbalance_ratio,
        scope=balance.scope,
        sampled=balance.sampled,
    )


def build_configuration_profile(
    profile: DatasetProfile,
    *,
    label: str,
    problem_type: str,
    balance: ClassBalance | None = None,
    target_mapping: Mapping[str, str] | None = None,
    positive_class: ScalarValue | None = None,
    approved_exclusions: Mapping[str, str] | None = None,
    issues: Collection[DataIssue] = (),
) -> ConfigurationProfile:
    """Адаптер к build_base_config; решения о таргете и исключениях уже согласованы.

    Не принимает общий профиль загруженного датасета вместо train.
    Согласованность баланса с профилем проверяет DatasetFacts; здесь
    проверяется только семантика конфигурации.
    """
    if profile.scope != "train" or profile.sampled:
        raise ValueError("Для конфигурации нужен профиль полной обучающей части")
    if label not in profile.columns or problem_type not in {
        "binary",
        "multiclass",
        "regression",
    }:
        raise ValueError("Не подтверждён таргет или тип задачи")
    target_col = profile.columns[label]
    if target_col.n_unique < 2 or (
        target_col.numeric and target_col.numeric.infinite_count
    ):
        raise ValueError("Таргет должен иметь минимум два корректных исхода")
    if target_col.n_missing:
        raise ValueError(
            "Обучающая часть содержит неизвестные метки; нужна подготовка train"
        )
    if problem_type == "regression" and target_col.kind != "numeric":
        raise ValueError("Регрессия требует числового таргета")
    classes = None
    if problem_type != "regression":
        if balance is None or balance.target != label:
            raise ValueError("Нет согласованного баланса классов train")
        classes = [item.value for item in balance.classes]
        if (
            problem_type == "binary"
            and len(classes) != 2
            or problem_type == "multiclass"
            and len(classes) < 3
        ):
            raise ValueError("Число классов не соответствует задаче")
    if positive_class is not None:
        # 1 и 1.0 — одна числовая метка, но True и 1 не смешиваем.
        valid_positive = any(
            value == positive_class
            and (
                type(value) is type(positive_class)
                or (
                    type(value) in (int, float) and type(positive_class) in (int, float)
                )
            )
            for value in classes or []
        )
        if problem_type != "binary" or not valid_positive:
            raise ValueError("Некорректный положительный класс")
    mapping = dict(target_mapping or {})
    if any(v != label for v in mapping.values()):
        raise ValueError("Сопоставление не соответствует подтверждённому таргету")
    reasons = dict(approved_exclusions or {})
    for issue in issues:
        if issue.code == "unavailable_at_prediction" and issue.status == "confirmed":
            for name in issue.columns:
                reasons[name] = issue.reason
    if label in reasons or set(reasons) - profile.columns.keys():
        raise ValueError("Некорректные исключения признаков")
    return ConfigurationProfile(
        columns=list(profile.columns),
        target_issue=None,
        target_mapping=mapping,
        target_classes=classes,
        positive_class=positive_class,
        columns_to_exclude=list(reasons),
        exclusion_reasons=reasons,
    )
