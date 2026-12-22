"""Читаемые инструменты агента и подготовка фактов для конфигуратора.

Стадии 1–2 работают с сохранённым профилем. Стадия 3 использует только train.
Значения категорий доступны внутри сервиса, но по умолчанию не уходят в LLM.
"""

import heapq
import math
from collections.abc import Collection, Mapping
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from .analysis_utils import check_frame, correlation_values, real_numeric
from .data_quality import DataIssue
from .dataset_profile import ClassBalance, DatasetProfile, ScalarValue


class ColumnStatistics(BaseModel):
    dtype: str
    kind: str
    n_unique: int
    n_missing: int
    missing_share: float
    max_frequency: int
    numeric: dict[str, Any] | None = None
    top_counts: list[int] | None = None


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
) -> dict[str, Any]:
    """Совместные пропуски; for_agent=True защищает контур настройки от test.

    Локальная диагностика до разбиения по-прежнему доступна. Сервис должен
    включить for_agent при передаче результата в контекст настройки модели.
    """
    if for_agent and profile.scope != "train":
        raise ValueError("Для статистик настройки агента нужен профиль train")
    return {
        "scope": profile.scope,
        "sampled": profile.sampled,
        "n_rows": profile.n_rows,
        "source_n_rows": profile.source_n_rows,
        "high_missingness": {
            name: col.n_missing / profile.n_rows
            for name, col in profile.columns.items()
            if col.n_missing / profile.n_rows > 0.5
        },
        "pattern": profile.missingness.model_dump(mode="json")
        if profile.missingness
        else None,
    }


def get_column_statistics(
    profile: DatasetProfile, column: str, *, include_values: bool = False
) -> dict[str, Any]:
    """Читаем сохранённые факты. Значения раскрываются только доверенному коду."""
    if profile.scope != "train" and not include_values:
        raise ValueError(
            "Для статистик агента нужен профиль train; "
            "для локального анализа укажите include_values=True"
        )
    col = profile.columns[column]
    result = ColumnStatistics(
        dtype=col.dtype,
        kind=col.kind,
        n_unique=col.n_unique,
        n_missing=col.n_missing,
        missing_share=col.n_missing / profile.n_rows,
        max_frequency=col.max_frequency,
        top_counts=(
            [x.count for x in col.value_counts[:10]]
            if col.value_counts is not None
            else None
        ),
    ).model_dump()
    if col.numeric and (
        include_values or not col.candidate_roles.keys() & {"identifier", "group"}
    ):
        stats = col.numeric.model_dump(exclude={"iqr", "zscore"})
        if not include_values:
            # Экстремумы могут содержать значения единичного наблюдения.
            stats.pop("minimum")
            stats.pop("maximum")
            if col.numeric.finite_count < 20:
                stats = {
                    "finite_count": col.numeric.finite_count,
                    "infinite_count": col.numeric.infinite_count,
                }
        result["numeric"] = stats
    if include_values:
        result["top_values"] = (
            [x.model_dump() for x in col.value_counts[:10]]
            if col.value_counts is not None
            else None
        )
    result["sampled"] = profile.sampled
    return result


def detect_outliers(
    profile: DatasetProfile, column: str, *, include_values: bool = False
) -> dict[str, Any]:
    """Читаем сохранённые результаты IQR и z-score, без повторного анализа."""
    if profile.scope != "train" and not include_values:
        raise ValueError("Для анализа выбросов агентом нужен профиль train")
    stats = profile.columns[column].numeric
    result: dict[str, Any] = {
        "column": column,
        "sampled": profile.sampled,
        "finite_count": stats.finite_count if stats else 0,
    }
    for method in ("iqr", "zscore"):
        summary = getattr(stats, method) if stats else None
        result[method] = (
            (
                summary.model_dump()
                if include_values
                else summary.model_dump(include={"count", "share"})
            )
            if summary
            else None
        )
    return result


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


def profile_for_agent(profile: DatasetProfile) -> dict[str, Any]:
    """Полное локальное представление; не передавать напрямую в LLM.

    Сервер использует automl_core.facts.dataset_summary и страницы search_columns.
    До split — только схема. После split — агрегаты без исходных категорий.

    Имена колонок передаются для сопоставления запроса: сервис должен
    санитизировать имена, если они сами содержат персональные данные.
    """
    columns: dict[str, dict[str, Any]] = {}
    for name, col in profile.columns.items():
        item: dict[str, Any] = {
            "dtype": col.dtype,
            "kind": col.kind,
            "candidate_roles": col.candidate_roles,
            "temporal_kind": col.temporal_kind,
        }
        if profile.scope == "train":
            item.update(
                n_missing=col.n_missing,
                n_unique=col.n_unique,
                max_frequency=col.max_frequency,
                special_value_count=sum(v.count for v in col.special_values),
            )
        columns[name] = item
    return {
        "scope": profile.scope,
        "n_rows": profile.n_rows,
        "n_columns": profile.n_columns,
        "source_n_rows": profile.source_n_rows,
        "sampled": profile.sampled,
        "columns": columns,
    }


def class_balance_for_agent(
    balance: ClassBalance,
    *,
    approved_labels: Collection[ScalarValue] = (),
) -> dict[str, Any]:
    """Метки без явного разрешения заменяем локальными порядковыми кодами."""
    if balance["scope"] != "train" or balance["sampled"]:
        raise ValueError("Агенту нужен баланс полной обучающей части")
    result = {
        key: value for key, value in balance.items() if key != "source_fingerprint"
    }
    classes = []
    for i, item in enumerate(balance["classes"]):
        record: dict[str, ScalarValue] = {
            "class_index": i,
            "count": item["count"],
            "share": item["share"],
        }
        if any(
            type(x) is type(item["value"]) and x == item["value"]
            for x in approved_labels
        ):
            record["value"] = item["value"]
        classes.append(record)
    result["classes"] = classes
    return result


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
) -> dict[str, Any]:
    """Адаптер к build_base_config; решения о таргете и исключениях уже согласованы.

    Не принимает общий профиль загруженного датасета вместо train и не
    исключает признаки лишь на основании корреляции или эвристик.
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
        if (
            balance is None
            or balance["target"] != label
            or balance["scope"] != "train"
            or balance["sampled"]
            or not profile.fingerprint
            or balance["source_fingerprint"] != profile.fingerprint
            or balance["n_labeled"] + balance["n_missing"] != profile.n_rows
        ):
            raise ValueError("Нет согласованного баланса классов train")
        col = profile.columns[label]
        if (
            balance["n_missing"] != col.n_missing
            or balance["n_classes"] != col.n_unique
            or len(balance["classes"]) != col.n_unique
            or sum(c["count"] for c in balance["classes"]) != balance["n_labeled"]
        ):
            raise ValueError("Баланс не согласуется с профилем train")
        classes = [item["value"] for item in balance["classes"]]
        frequencies = {
            (type(item["value"]), item["value"]): item["count"]
            for item in balance["classes"]
        }
        if len(frequencies) != len(classes) or any(
            type(item["count"]) is not int
            or item["count"] <= 0
            or not math.isclose(
                item["share"],
                item["count"] / balance["n_labeled"],
                rel_tol=1e-12,
                abs_tol=0,
            )
            for item in balance["classes"]
        ):
            raise ValueError("Некорректные метки, частоты или доли классов")
        # Даже усечённый профиль позволяет проверить сохранённые частоты.
        if any(
            frequencies.get((type(item.value), item.value)) != item.count
            for item in col.value_counts or []
        ):
            raise ValueError("Частоты классов не соответствуют сохранённому профилю")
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
    return {
        "columns": list(profile.columns),
        "target_issue": None,
        "target_mapping": mapping,
        "target_classes": classes,
        "positive_class": positive_class,
        "columns_to_exclude": list(reasons),
        "exclusion_reasons": reasons,
    }
