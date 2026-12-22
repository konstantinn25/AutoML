"""Проверки качества признаков и потенциальных утечек без изменения данных."""

from collections.abc import Mapping
from typing import Literal

import numpy as np
import pandas as pd
from pandas.api import types as ptypes
from pydantic import BaseModel, ConfigDict, Field

from .analysis_utils import check_frame as _check_frame
from .analysis_utils import check_profile_frame, correlation_values
from .analysis_utils import numeric as _numeric
from .analysis_utils import real_numeric as _real_numeric
from .dataset_profile import DatasetProfile

# Пороги MVP: это правила выявления кандидатов, а не критерии удаления.
MISSING_THRESHOLD = 0.50
DOMINANT_THRESHOLD = 0.99
MIN_PAIRS = 30
MIN_COVERAGE = 0.80
MIN_GROUP_SIZE = 5
MAX_PROXY_GROUPS = 100
CORRELATION_THRESHOLD = 0.98
PROXY_THRESHOLD = 0.98
PAIR_SCREEN_SIZE = 2048
MAX_PAIR_COLUMNS = 20
OUTLIER_SHARE = 0.01


class DataIssue(BaseModel):
    """Структурированное предупреждение; значения исходных строк не передаются."""

    model_config = ConfigDict(allow_inf_nan=False)
    code: str
    columns: list[str] = Field(default_factory=list)
    status: Literal["observed", "suspected", "confirmed"]
    severity: Literal["info", "warning", "critical"]
    reason: str
    evidence: dict[str, int | float | str] = Field(default_factory=dict)
    recommendation: str


def _issue(
    code: str,
    columns: list[str],
    reason: str,
    recommendation: str,
    *,
    status: Literal["observed", "suspected", "confirmed"] = "observed",
    severity: Literal["info", "warning", "critical"] = "warning",
    **evidence: int | float | str,
) -> DataIssue:
    return DataIssue(
        code=code,
        columns=columns,
        status=status,
        severity=severity,
        reason=reason,
        evidence=evidence,
        recommendation=recommendation,
    )


def detect_problematic_features(
    profile: DatasetProfile,
    df: pd.DataFrame | None = None,
    *,
    target: str | None = None,
) -> list[DataIssue]:
    """Базовые проверки читают профиль; дополнительные требуют той же таблицы.

    df передаётся при первичной обработке (до сохранения результатов), а не
    при каждом обращении к инструменту агента. Таргет исключается из проверок
    признаков. Профиль должен относиться к той же неизменённой версии данных.
    """
    if target is not None and target not in profile.columns:
        raise ValueError("Таргет отсутствует в профиле")
    if df is not None:
        check_profile_frame(profile, df)
    issues: list[DataIssue] = []
    for name, col in profile.columns.items():
        if name == target:
            continue
        n = profile.n_rows - col.n_missing
        if n == 0:
            issues.append(
                _issue(
                    "all_missing",
                    [name],
                    "Все значения отсутствуют",
                    "Рассмотреть исключение признака",
                    missing_count=col.n_missing,
                )
            )
            continue
        if col.n_missing / profile.n_rows > MISSING_THRESHOLD:
            issues.append(
                _issue(
                    "high_missingness",
                    [name],
                    "Более половины значений отсутствует",
                    "Проверить смысл пропусков; не удалять автоматически",
                    missing_share=col.n_missing / profile.n_rows,
                )
            )
        if col.n_unique == 1:
            issues.append(
                _issue(
                    "constant",
                    [name],
                    "Одно уникальное непустое значение",
                    "Проверить информативность; пропуски могут иметь смысл",
                    non_null_count=n,
                )
            )
        elif col.max_frequency / n >= DOMINANT_THRESHOLD:
            issues.append(
                _issue(
                    "near_constant",
                    [name],
                    "Почти все непустые значения одинаковы",
                    "Проверить редкие значения и их смысл",
                    dominant_share=col.max_frequency / n,
                )
            )
        if "identifier" in col.candidate_roles:
            issues.append(
                _issue(
                    "identifier_candidate",
                    [name],
                    col.candidate_roles["identifier"],
                    "Подтвердить роль идентификатора до исключения",
                    status="suspected",
                    unique_share=col.n_unique / n,
                )
            )
        if "group" in col.candidate_roles:
            issues.append(
                _issue(
                    "group_candidate",
                    [name],
                    col.candidate_roles["group"],
                    "Проверить необходимость группового разбиения",
                    status="suspected",
                    group_count=col.n_unique,
                    max_group_size=col.max_frequency,
                )
            )
        if (
            col.kind == "categorical"
            and col.n_unique > 100
            and (col.n_unique / n >= 0.5 or col.n_unique >= 1000)
        ):
            issues.append(
                _issue(
                    "high_cardinality",
                    [name],
                    "Много уникальных категорий",
                    "Проверить роль столбца и риск переобучения",
                    unique_count=col.n_unique,
                    unique_share=col.n_unique / n,
                )
            )
        if col.special_values:
            issues.append(
                _issue(
                    "special_values",
                    [name],
                    "Найдены возможные специальные коды",
                    "Уточнить смысл кодов; не заменять автоматически",
                    status="suspected",
                    candidate_count=sum(x.count for x in col.special_values),
                    distinct_candidate_count=len(col.special_values),
                )
            )
    if profile.n_duplicate_rows:
        issues.append(
            _issue(
                "duplicate_rows",
                [],
                "Найдены повторные строки",
                "Проверить происхождение повторов и риск пересечения выборок",
                duplicate_count=profile.n_duplicate_rows,
            )
        )
    # Числовые статистики уже посчитаны во время профилирования.
    for name, col in profile.columns.items():
        if name == target or col.numeric is None:
            continue
        stats = col.numeric
        if stats.infinite_count:
            issues.append(
                _issue(
                    "infinite_values",
                    [name],
                    "Присутствуют бесконечные значения",
                    "Проверить причину и правила обработки",
                    count=stats.infinite_count,
                )
            )
        if (
            col.candidate_roles.keys() & {"identifier", "group", "datetime"}
            or col.n_unique <= 10
        ):
            continue
        if stats.iqr and stats.iqr.share >= OUTLIER_SHARE:
            issues.append(
                _issue(
                    "iqr_outliers",
                    [name],
                    "Часть значений за пределами 1,5 IQR",
                    "Проверить распределение; не удалять автоматически",
                    status="suspected",
                    count=stats.iqr.count,
                    share=stats.iqr.share,
                )
            )
    # Дубликаты вычислены при профилировании. Если передан df, его содержимое
    # уже проверено по отпечатку. При исключении таргета сохраняем связи группы.
    groups: dict[str, list[str]] = {}
    for first, second in profile.duplicate_columns:
        groups.setdefault(first, [first]).append(second)
    for group in groups.values():
        features = [name for name in group if name != target]
        for name in features[1:]:
            issues.append(
                _issue(
                    "duplicate_features",
                    [features[0], name],
                    "Столбцы одного типа совпадают, включая позиции пропусков",
                    "Проверить смысл и оставить подходящий признак",
                )
            )
    return issues


def _correlation(x: np.ndarray, y: np.ndarray) -> tuple[float | None, int]:
    mask = np.isfinite(x) & np.isfinite(y)
    n = int(mask.sum())
    if n < MIN_PAIRS or n / len(y) < MIN_COVERAGE:
        return None, n
    a, b = x[mask], y[mask]
    if np.min(a) == np.max(a) or np.min(b) == np.max(b):
        return None, n
    # Корреляция не меняется при положительном масштабировании.
    a /= np.max(np.abs(a)) or 1.0
    b /= np.max(np.abs(b)) or 1.0
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        r = float(np.corrcoef(a, b)[0, 1])
    return (r if np.isfinite(r) else None), n


def _proxy(x: pd.Series, y: pd.Series) -> tuple[float, float, int] | None:
    """Проверяем почти однозначное восстановление класса по категории.

    Высокая точность на редких категориях или за счёт класса большинства
    сама по себе не считается сигналом утечки.
    """
    mask = x.notna() & y.notna()
    n = int(mask.sum())
    if n < MIN_PAIRS or n / len(y) < MIN_COVERAGE:
        return None
    a, b = x[mask], y[mask]
    if (
        not 2 <= a.nunique() <= MAX_PROXY_GROUPS
        or not 2 <= b.nunique() <= MAX_PROXY_GROUPS
    ):
        return None
    # Считаем полноту относительно всех размеченных строк, в том числе
    # тех, где значение признака отсутствует или класс целиком потерян.
    all_classes = y.value_counts()
    all_classes = all_classes[all_classes > 0]
    if not 2 <= len(all_classes) <= MAX_PROXY_GROUPS:
        return None
    table = pd.crosstab(a, b).reindex(columns=all_classes.index, fill_value=0)
    if int(table.sum(axis=1).min()) < MIN_GROUP_SIZE:
        return None
    counts = all_classes.to_numpy()
    if int(counts.min()) < MIN_GROUP_SIZE:
        return None
    arr = table.to_numpy()
    winners = arr.argmax(axis=1)
    correct = np.bincount(
        winners, weights=arr[np.arange(len(arr)), winners], minlength=len(counts)
    )
    purity = float(correct.sum() / len(y))
    min_recall = float(np.min(correct / counts))
    return purity, min_recall, n


def _missingness_proxy(x: pd.Series, y: pd.Series) -> tuple[float, int] | None:
    """Проверяем, не раскрывает ли сам факт пропуска один из классов."""
    if not x.isna().any() or not x.notna().any():
        return None
    if not 2 <= y.nunique() <= MAX_PROXY_GROUPS:
        return None
    table = pd.crosstab(x.isna(), y)
    if table.shape[0] != 2 or not 2 <= table.shape[1] <= MAX_PROXY_GROUPS:
        return None
    a = table.to_numpy()
    total = int(a.sum())
    if (
        total < MIN_PAIRS
        or total / len(y) < MIN_COVERAGE
        or a.sum(axis=1).min() < MIN_GROUP_SIZE
    ):
        return None
    best = 0.0
    for j in range(a.shape[1]):
        positives = a[:, j]
        negatives = a.sum(axis=1) - positives
        if min(positives.sum(), negatives.sum()) < MIN_GROUP_SIZE:
            continue
        for i in (0, 1):
            # Требуем одновременно высокую чувствительность и специфичность.
            sensitivity = float(positives[i] / positives.sum())
            specificity = float(negatives[1 - i] / negatives.sum())
            best = max(best, min(sensitivity, specificity))
    return best, total


def detect_leakage(
    train_df: pd.DataFrame,
    target: str,
    *,
    problem_type: Literal["binary", "multiclass", "regression"],
    feature_availability: Mapping[str, bool | None] | None = None,
    pair_columns: list[str] | None = None,
    max_pair_columns: int | None = MAX_PAIR_COLUMNS,
) -> list[DataIssue]:
    """Ищет сигналы утечки только на обучающей части после внешнего разбиения.

    feature_availability — подтверждённая вызывающей стороной доступность
    признаков на момент прогноза: False — недоступен, None — неизвестно.
    Статистическая связь не доказывает утечку; окончательное решение требует
    понимания происхождения признака. Не проводит обучение моделей.
    """
    _check_frame(train_df)
    if max_pair_columns is not None and max_pair_columns < 2:
        raise ValueError("Лимит парных проверок должен быть не меньше двух")
    if pair_columns is not None and (
        len(set(pair_columns)) != len(pair_columns)
        or any(
            name == target or name not in train_df or not _real_numeric(train_df[name])
            for name in pair_columns
        )
    ):
        raise ValueError("Парные проверки требуют уникальных числовых признаков")
    if target not in train_df:
        raise ValueError("Таргет отсутствует в обучающей таблице")
    if problem_type not in {"binary", "multiclass", "regression"}:
        raise ValueError("Неподдерживаемый тип задачи")
    availability = dict(feature_availability or {})
    invalid_names = set(availability) - (set(train_df.columns) - {target})
    invalid_values = any(
        v is not None and type(v) is not bool for v in availability.values()
    )
    if invalid_names or invalid_values:
        raise ValueError(
            "Доступность должна описывать существующие признаки значениями True, False или None"
        )
    y = train_df[target]
    if problem_type == "regression" and not _real_numeric(y):
        raise ValueError("Для регрессии нужен числовой таргет")
    labeled = y.notna().to_numpy()
    if _real_numeric(y) and np.isinf(_numeric(y)).any():
        raise ValueError("Целевой столбец содержит бесконечные значения")
    positions = None if labeled.all() else np.flatnonzero(labeled)
    y = (y if positions is None else y.iloc[positions]).reset_index(drop=True)
    n_classes = y.nunique()
    if (
        n_classes < 2
        or (problem_type == "binary" and n_classes != 2)
        or (problem_type == "multiclass" and n_classes < 3)
    ):
        raise ValueError(
            "Таргет не соответствует выбранному типу задачи или не содержит двух разных исходов"
        )
    # Для бинарных текстовых и булевых меток знак корреляции зависит от
    # кодирования, а её абсолютная величина — нет.
    y_num = correlation_values(y) if _real_numeric(y) else None
    encoded_binary = problem_type == "binary" and y_num is None
    if encoded_binary:
        y_num = pd.factorize(y, sort=False)[0].astype(np.float64)
    issues: list[DataIssue] = []
    pair_candidates: list[tuple[float, str]] = []
    sample_idx = np.random.default_rng(42).choice(
        len(y),
        size=min(len(y), PAIR_SCREEN_SIZE),
        replace=False,
        shuffle=False,
    )
    for name in train_df.columns:
        if name == target:
            continue
        if name in availability and availability[name] is not True:
            unavailable = availability[name] is False
            issues.append(
                _issue(
                    "unavailable_at_prediction"
                    if unavailable
                    else "availability_unknown",
                    [name],
                    (
                        "Признак недоступен на момент прогноза по переданному контексту"
                        if unavailable
                        else "Доступность признака на момент прогноза не подтверждена"
                    ),
                    (
                        "Исключить из прогнозных признаков"
                        if unavailable
                        else "Уточнить момент появления признака"
                    ),
                    status="confirmed" if unavailable else "suspected",
                    severity="critical" if unavailable else "warning",
                )
            )
        source = train_df[name]
        x = (source if positions is None else source.iloc[positions]).reset_index(
            drop=True
        )
        mask = x.notna() & y.notna()
        if _real_numeric(x):
            mask &= np.isfinite(_numeric(x))
        n = int(mask.sum())
        # Сравниваем значения без преобразования строк в числа и без
        # округления идентификаторов. Категории приводим к object для сравнения.
        if n >= 2 and n / len(y) >= MIN_COVERAGE and y[mask].nunique() > 1:
            a, b = x[mask], y[mask]
            covers_classes = problem_type == "regression" or b.nunique() == n_classes
            # Нативное сравнение одинаковых типов не создаёт массив Python-объектов.
            # Для смешанных типов сохраняем точность больших целых.
            if a.dtype == b.dtype:
                equal = bool(a.eq(b).all())
            else:
                equal = bool(a.astype(object).eq(b.astype(object)).all())
            if covers_classes and equal:
                issues.append(
                    _issue(
                        "target_copy",
                        [name],
                        "Признак совпадает с таргетом на всех проверенных парах",
                        "Проверить происхождение; не использовать копию таргета",
                        status="suspected",
                        severity="critical",
                        compared_rows=n,
                        coverage=n / len(y),
                    )
                )
                continue
        if problem_type != "regression":
            proxy = _proxy(x, y)
            if proxy is not None and min(proxy[:2]) >= PROXY_THRESHOLD:
                issues.append(
                    _issue(
                        "class_proxy",
                        [name],
                        "Категория почти однозначно восстанавливает все классы",
                        "Проверить происхождение и доступность; высокая связь не доказывает утечку",
                        status="suspected",
                        purity=proxy[0],
                        min_class_recall=proxy[1],
                        compared_rows=proxy[2],
                    )
                )
            missing_proxy = _missingness_proxy(x, y)
            if missing_proxy is not None and missing_proxy[0] >= PROXY_THRESHOLD:
                issues.append(
                    _issue(
                        "missingness_proxy",
                        [name],
                        "Наличие или отсутствие значения почти раскрывает один из классов",
                        "Проверить механизм возникновения пропусков",
                        status="suspected",
                        min_sensitivity_specificity=missing_proxy[0],
                        compared_rows=missing_proxy[1],
                    )
                )
        if y_num is not None and problem_type != "multiclass" and _real_numeric(x):
            x_num = correlation_values(x)
            r, count = _correlation(x_num, y_num)
            if r is not None and abs(r) >= CORRELATION_THRESHOLD:
                issues.append(
                    _issue(
                        "high_target_correlation",
                        [name],
                        "Сильная линейная связь с числовым таргетом или его бинарным кодом",
                        "Проверить происхождение; корреляция сама по себе не доказывает утечку",
                        status="suspected",
                        pearson_r=abs(r) if encoded_binary else r,
                        compared_rows=count,
                    )
                )
            if problem_type == "regression" and r is not None:
                pair_candidates.append((abs(r), name))
    # Не считаем отсутствие контекста подтверждением доступности. Один
    # агрегированный результат вместо тысяч однотипных предупреждений.
    unchecked = [
        name for name in train_df.columns if name != target and name not in availability
    ]
    if unchecked:
        issues.append(
            _issue(
                "availability_unchecked",
                unchecked,
                "Для признаков не передан контекст доступности",
                "Проверить происхождение и момент получения признаков",
                status="suspected",
                severity="info",
                count=len(unchecked),
            )
        )
    # Ограничиваем число пар по умолчанию; полный/целевой режим доступен явно.
    if problem_type == "regression":
        numeric_names = [
            name
            for name in train_df.columns
            if name != target and _real_numeric(train_df[name])
        ]
        ranked = [
            name for _, name in sorted(pair_candidates, key=lambda a: (-a[0], a[1]))
        ]
        # Не исключаем точную проверку из-за невычислимой корреляции,
        # например когда большие int64 сливаются после приведения к float64.
        names = list(dict.fromkeys(ranked + numeric_names))
        if pair_columns is not None:
            # Явный список задаёт проверяемые признаки без скрытого усечения.
            names = pair_columns
        elif max_pair_columns is not None:
            names = names[:max_pair_columns]
        if len(names) < len(numeric_names):
            issues.append(
                _issue(
                    "pair_screen_limited",
                    [],
                    "Не все числовые признаки проверены в парных комбинациях",
                    "При необходимости выполнить целевые проверки",
                    severity="info",
                    checked_columns=len(names),
                    total_numeric_columns=len(numeric_names),
                )
            )
        # Берём исходные позиции без создания полной копии всех столбцов.
        sample_positions = sample_idx if positions is None else positions[sample_idx]
        samples = {
            name: train_df[name].iloc[sample_positions].reset_index(drop=True)
            for name in names
        }
        ys = y.iloc[sample_idx].reset_index(drop=True)
        for i, first in enumerate(names):
            for second in names[i + 1 :]:
                if _sum_match(samples[first], samples[second], ys) is None:
                    continue
                a, b = train_df[first], train_df[second]
                if positions is not None:
                    a, b = a.iloc[positions], b.iloc[positions]
                matched_rows = _sum_match(
                    a.reset_index(drop=True), b.reset_index(drop=True), y
                )
                if matched_rows is not None:
                    issues.append(
                        _issue(
                            "target_sum",
                            [first, second],
                            "Сумма двух признаков совпадает с таргетом на проверенных строках",
                            "Проверить, не являются ли признаки составляющими целевой переменной",
                            status="suspected",
                            severity="critical",
                            compared_rows=matched_rows,
                            coverage=matched_rows / len(y),
                        )
                    )
    return issues


def _sum_match(a: pd.Series, b: pd.Series, y: pd.Series) -> int | None:
    """Точное сравнение целых без переполнения; для float — абсолютный допуск."""
    valid = a.notna() & b.notna() & y.notna()
    for series in (a, b, y):
        valid &= np.isfinite(_numeric(series))
    n = int(valid.sum())
    if n < 2 or n / len(y) < MIN_COVERAGE or y[valid].nunique() < 2:
        return None
    a, b, y = a[valid], b[valid], y[valid]
    if all(ptypes.is_integer_dtype(s.dtype) for s in (a, b, y)):
        # Python int не переполняется. Сначала проверяем небольшой образец;
        # полная проверка выполняется только для совпавших кандидатов.
        matched = all(
            int(x) + int(z) == int(t) for x, z, t in zip(a, b, y, strict=True)
        )
    else:
        # Не округляем большие целые в смешанной паре до float64.
        if any(
            ptypes.is_integer_dtype(s.dtype) and (s.min() < -(2**53) or s.max() > 2**53)
            for s in (a, b, y)
        ):
            from fractions import Fraction

            matched = all(
                abs(Fraction(x) + Fraction(z) - Fraction(t)) <= Fraction(1, 10**8)
                for x, z, t in zip(a.tolist(), b.tolist(), y.tolist(), strict=True)
            )
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                matched = bool(
                    np.isclose(
                        _numeric(a) + _numeric(b),
                        _numeric(y),
                        rtol=0,
                        atol=1e-8,
                    ).all()
                )
                # Для трёх float32-столбцов проверяем также арифметику
                # исходной точности: float64 не воспроизводит округление суммы.
                if not matched and all(
                    str(s.dtype).lower() == "float32" for s in (a, b, y)
                ):
                    left = a.to_numpy(dtype=np.float32) + b.to_numpy(dtype=np.float32)
                    matched = bool(np.array_equal(left, y.to_numpy(dtype=np.float32)))
    return n if matched else None


# Имя инструмента из agent-architecture.md. Обёртка LangGraph добавляется
# при интеграции; здесь остаётся обычная функция без инфраструктурных зависимостей.
check_leakage = detect_leakage
