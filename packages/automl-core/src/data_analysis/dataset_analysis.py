"""Первичное профилирование табличных данных без изменения исходной таблицы."""

import math
import re
from datetime import datetime
from typing import Literal

import numpy as np
import pandas as pd
from pandas.api import types as ptypes

from .analysis_utils import (
    check_frame,
    check_profile_frame,
    column_digest,
    count_duplicate_rows,
    frame_fingerprint,
    real_numeric,
)
from .dataset_profile import (
    CandidateRole,
    ClassBalance,
    ClassFrequency,
    ColumnKind,
    ColumnProfile,
    DatasetProfile,
    ScalarValue,
    Scope,
    ValueCount,
)
from .profile_statistics import missingness_pattern, numeric_statistics

# Эвристики MVP: корректируются по результатам проверки на новых данных.
MAX_FULL_VALUES = 100
TOP_VALUES = 10
DATE_SAMPLE_SIZE = 200
DATE_PARSE_RATIO = 0.95
ID_UNIQUE_RATIO = 0.95
TARGET_WORDS = {
    "target",
    "label",
    "outcome",
    "response",
    "class",
    "y",
    "result",
    "цель",
    "таргет",
    "метка",
}
ID_WORDS = {"id", "uuid", "identifier", "nbr", "идентификатор"}
CATEGORY_ID_WORDS = {
    "type",
    "category",
    "status",
    "source",
    "disposition",
    "class",
    "level",
    "kind",
    "code",
}
GROUP_WORDS = {
    "group",
    "store",
    "patient",
    "customer",
    "client",
    "user",
    "session",
    "account",
    "device",
    "группа",
    "клиент",
    "пациент",
}
DATE_WORDS = {"date", "datetime", "timestamp", "time", "дата", "время"}
COMPONENT_RANGES = {
    "year": (1900, 2200),
    "yr": (0, 2200),
    "month": (1, 12),
    "mnth": (1, 12),
    "day": (1, 31),
    "hour": (0, 23),
    "hr": (0, 23),
    "weekday": (0, 7),
    "minute": (0, 59),
    "second": (0, 59),
}
SPECIAL_STRINGS = {
    "",
    "?",
    "na",
    "n/a",
    "null",
    "none",
    "nan",
    "unknown",
    "missing",
    "неизвестно",
}
SPECIAL_NUMBERS = {-9999, -999, -99, -1, 999, 9999, 365243}
UUID_PATTERN = re.compile(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", re.I)
# Не передаём произвольные числа или строки в to_datetime: это даёт ложные даты.
ISO_DATE_PATTERN = re.compile(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[T ].*)?$")
SLASH_DATE_PATTERN = re.compile(r"\d{1,2}[./-]\d{1,2}[./-]\d{4}(?:[T ].*)?$")


def _tokens(name: str) -> set[str]:
    """Разбиваем snake_case, CamelCase и названия с пробелами."""
    name = re.sub(r"([a-zа-я0-9])([A-ZА-Я])", r"\1 \2", name)
    return set(re.findall(r"[^\W_]+", name.casefold()))


def _scalar(value: object) -> ScalarValue | None:
    """Приводим скаляры Pandas/NumPy к безопасным для JSON типам."""
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (ValueError, TypeError):
            return None
    if isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    return None


def _frequency_records(counts: pd.Series) -> list[ValueCount] | None:
    records = []
    for value, count in counts.items():
        scalar = _scalar(value)
        if scalar is None:
            # Не подменяем бесконечность, дату или иной неподдерживаемый тип
            # строкой: это исказило бы распределение исходных меток.
            return None
        records.append(ValueCount(value=scalar, count=int(count)))
    return records


def _sample(series: pd.Series) -> pd.Series:
    """Воспроизводимая выборка для проверок формата, не для подсчётов."""
    if len(series) <= DATE_SAMPLE_SIZE:
        return series
    positions = np.random.default_rng(42).choice(
        len(series),
        DATE_SAMPLE_SIZE,
        replace=False,
        shuffle=False,
    )
    return series.iloc[positions]


def _date_information(
    series: pd.Series, tokens: set[str]
) -> tuple[
    Literal["calendar", "relative", "component"] | None,
    tuple[str, str] | None,
    str | None,
]:
    """Возвращаем тип времени, диапазон и основание для кандидата."""
    if ptypes.is_datetime64_any_dtype(series.dtype):
        bounds = (
            None
            if series.empty
            else (series.min().isoformat(), series.max().isoformat())
        )
        return "calendar", bounds, "Тип datetime"
    if series.empty:
        return None, None, None
    if ptypes.is_timedelta64_dtype(series.dtype):
        return "relative", None, "Тип timedelta"
    if real_numeric(series):
        for token in sorted(tokens & COMPONENT_RANGES.keys()):
            lo, hi = COMPONENT_RANGES[token]
            if series.between(lo, hi).all() and (series % 1 == 0).all():
                return "component", None, "Название и диапазон календарного компонента"
        if tokens & {
            "days",
            "seconds",
            "minutes",
            "hours",
            "elapsed",
            "duration",
            "offset",
            "dt",
        }:
            reason = (
                "Возможное относительное время по названию; единицы не подтверждены"
            )
            return "relative", None, reason
        if tokens & DATE_WORDS:
            # YYYYMMDD проверяем как календарный формат, epoch — только кандидат:
            # без подтверждения единиц нельзя назначать календарную шкалу.
            values = _sample(series)
            if values.between(19000101, 22001231).all() and (values % 1 == 0).all():
                parsed = pd.to_datetime(
                    values.astype("int64").astype(str),
                    format="%Y%m%d",
                    errors="coerce",
                )
                if parsed.notna().mean() >= DATE_PARSE_RATIO:
                    valid = series.between(19000101, 22001231) & (series % 1 == 0)
                    full = pd.to_datetime(
                        series.where(valid).astype("Int64").astype(str),
                        format="%Y%m%d",
                        errors="coerce",
                    )
                    if full.notna().mean() >= DATE_PARSE_RATIO:
                        bounds = (full.min().isoformat(), full.max().isoformat())
                        return "calendar", bounds, "Формат YYYYMMDD подтверждён"
            reason = "Временное название; формат и единицы числового значения не подтверждены"
            return None, None, reason
        return None, None, None
    sample = _sample(series)
    if not sample.map(lambda x: isinstance(x, str)).all():
        return None, None, None
    sample = sample.astype(str).str.strip()
    iso_ratio = sample.str.fullmatch(ISO_DATE_PATTERN).mean()
    slash_ratio = sample.str.fullmatch(SLASH_DATE_PATTERN).mean()
    if iso_ratio >= DATE_PARSE_RATIO:
        # Сначала проверяем небольшой образец, затем весь столбец для точных границ.
        text = series.astype(str).str.strip()
        matches = text.str.fullmatch(ISO_DATE_PATTERN)
        parsed = pd.to_datetime(
            text.where(matches), format="mixed", errors="coerce", utc=True
        )
        if parsed.notna().mean() >= DATE_PARSE_RATIO:
            bounds = (parsed.min().isoformat(), parsed.max().isoformat())
            return "calendar", bounds, "Календарный формат подтверждён преобразованием"
    if slash_ratio >= DATE_PARSE_RATIO:
        # Проверяем календарную корректность в обоих допустимых порядках.
        def valid_date(value: str) -> bool:
            text = (
                re.split(r"[T ]", value, maxsplit=1)[0]
                .replace(".", "/")
                .replace("-", "/")
            )
            for fmt in ("%d/%m/%Y", "%m/%d/%Y"):
                try:
                    datetime.strptime(text, fmt)
                    return True
                except ValueError:
                    pass
            return False

        if sample.map(valid_date).mean() < DATE_PARSE_RATIO:
            return None, None, None
        # День и месяц могут быть переставлены. Без формата от пользователя
        # не выбираем одну трактовку и не вычисляем потенциально неверные границы.
        return None, None, "Возможная дата; порядок дня и месяца требует уточнения"
    if tokens & DATE_WORDS:
        return None, None, "Название указывает на возможную дату; формат не подтверждён"
    return None, None, None


def _profile_column(name: str, series: pd.Series, is_last: bool) -> ColumnProfile:
    """Вычисляем частоты один раз и переиспользуем их в проверках."""
    n_missing = int(series.isna().sum())
    non_null = series.dropna() if n_missing else series
    # observed values only: Categorical может содержать неиспользуемые категории.
    counts = non_null.value_counts(sort=False)
    counts = counts[counts > 0]
    n_unique = len(counts)
    max_frequency = int(counts.max()) if n_unique else 0
    tokens = _tokens(name)
    temporal_kind, date_range, date_reason = _date_information(non_null, tokens)

    kind: ColumnKind = "unknown"
    if ptypes.is_bool_dtype(series.dtype):
        kind = "boolean"
    elif ptypes.is_datetime64_any_dtype(series.dtype) or temporal_kind == "calendar":
        kind = "datetime"
    elif ptypes.is_numeric_dtype(series.dtype) and not ptypes.is_complex_dtype(
        series.dtype
    ):
        kind = "numeric"
    elif isinstance(series.dtype, pd.CategoricalDtype):
        kind = "categorical"
    elif len(non_null):
        sample = _sample(non_null)
        if sample.map(lambda x: isinstance(x, str)).all():
            # Длинные высококардинальные строки считаем вероятным текстом.
            is_text = n_unique > MAX_FULL_VALUES and sample.str.len().median() >= 40
            kind = "text" if is_text else "categorical"

    roles: dict[CandidateRole, str] = {}
    if date_reason:
        roles["datetime"] = date_reason
    # Код типа/статуса не равнозначен идентификатору наблюдения.
    # Например, admission_type_id — категория, DAYS_ID_PUBLISH — время.
    id_name = (
        bool(tokens & ID_WORDS)
        and not bool(tokens & CATEGORY_ID_WORDS)
        and not date_reason
    )
    uuid_like = False
    if len(non_null) and kind == "categorical" and n_unique > 1:
        sample = _sample(non_null).astype(str)
        uuid_like = bool(sample.str.fullmatch(UUID_PATTERN).mean() >= DATE_PARSE_RATIO)
    unique_ratio = n_unique / len(non_null) if len(non_null) else 0
    if n_unique > 1 and (id_name or uuid_like):
        roles["identifier"] = "Название идентификатора" if id_name else "Формат UUID"
    elif (
        n_unique >= 20
        and unique_ratio >= ID_UNIQUE_RATIO
        and kind not in {"datetime", "text"}
    ):
        # Непрерывное числовое измерение может быть уникальным. Для чисел
        # требуем целочисленность и отсутствие признаков временной природы.
        integer_like = ptypes.is_integer_dtype(series.dtype)
        if (integer_like or kind == "categorical") and not date_reason:
            roles["identifier"] = "Высокая уникальность; требуется подтверждение роли"
    if 1 < n_unique < len(non_null) and (
        id_name
        or uuid_like
        or name.casefold() in GROUP_WORDS
        or (tokens & GROUP_WORDS and tokens & {"number", "key", "code", "no"})
    ):
        roles["group"] = (
            "Повторяющиеся значения и название/формат возможного группового ключа"
        )
    if n_unique > 1 and kind in {"numeric", "categorical", "boolean"}:
        if tokens & TARGET_WORDS:
            roles["target"] = "Название характерно для целевой переменной"
        elif is_last and not id_name and not date_reason and not uuid_like:
            roles["target"] = (
                "Последний столбец; слабая эвристика, требует сопоставления с запросом"
            )

    # Сначала отбираем возможные маркеры, не перебирая каждый уникальный
    # числовой результат в Python (особенно важно для больших таблиц).
    special = []
    if ptypes.is_numeric_dtype(series.dtype) and not ptypes.is_bool_dtype(series.dtype):
        special = _frequency_records(counts[counts.index.isin(SPECIAL_NUMBERS)]) or []
    elif kind in {"categorical", "text", "unknown"}:
        # Быстрый фильтр для строковых маркеров; Python-объекты создаём только для совпадений.
        sample_keys = _sample(pd.Series(counts.index))
        if ptypes.is_string_dtype(counts.index.dtype) and all(
            isinstance(v, str) for v in sample_keys
        ):
            try:
                markers = "|".join(re.escape(v) for v in sorted(SPECIAL_STRINGS))
                pattern = rf"\s*(?:{markers})\s*"
                selected = counts.index.str.fullmatch(pattern, case=False, na=False)
                candidates = counts[selected | counts.index.isin(SPECIAL_NUMBERS)]
            except (AttributeError, TypeError):
                candidates = counts
        else:
            candidates = counts
        for value, count in candidates.items():
            scalar = _scalar(value)
            if (
                isinstance(scalar, str)
                and scalar.strip().casefold() in SPECIAL_STRINGS
                or (
                    isinstance(scalar, (int, float))
                    and not isinstance(scalar, bool)
                    and scalar in SPECIAL_NUMBERS
                )
            ):
                special.append(ValueCount(value=scalar, count=int(count)))
    # Не сохраняем большие перечни исходных значений и значения идентификаторов.
    # Для низкокардинальных столбцов сохраняем точные частоты, иначе только top-N
    # категорий (не числовых измерений и не свободного текста).
    value_counts = None
    if (
        not id_name
        and not uuid_like
        and "group" not in roles
        and kind in {"numeric", "categorical", "boolean"}
    ):
        if n_unique <= MAX_FULL_VALUES:
            value_counts = _frequency_records(
                counts.sort_values(ascending=False, kind="stable")
            )
        elif kind == "categorical" and "identifier" not in roles:
            value_counts = _frequency_records(counts.nlargest(TOP_VALUES))

    return ColumnProfile(
        dtype=str(series.dtype),
        kind=kind,
        n_missing=n_missing,
        n_unique=n_unique,
        max_frequency=max_frequency,
        candidate_roles=roles,
        value_counts=value_counts,
        special_values=special,
        temporal_kind=temporal_kind,
        date_range=date_range,
        numeric=numeric_statistics(series) if real_numeric(series) else None,
    )


def profile_dataset(
    df: pd.DataFrame,
    *,
    scope: Scope = "unspecified",
    dataset_version: str | None = None,
    missingness_max_rows: int | None = 4096,
) -> DatasetProfile:
    """Профилируем таблицу один раз; исходные данные не изменяем."""
    check_frame(df)
    columns: dict[str, ColumnProfile] = {}
    digests: dict[str, bytes] = {}
    for index, name in enumerate(df.columns):
        columns[name] = _profile_column(name, df[name], index == len(df.columns) - 1)
        digests[name] = column_digest(df[name])
    # Переиспользуем уже вычисленные хеши, подтверждая совпадение equals.
    duplicates: list[tuple[str, str]] = []
    buckets: dict[tuple[str, bytes], list[str]] = {}
    for name in columns:
        key = (str(df[name].dtype), digests[name])
        candidates = buckets.setdefault(key, [])
        for previous in candidates:
            if df[name].equals(df[previous]):
                duplicates.append((previous, name))
                break
        else:
            candidates.append(name)
    missing = [name for name, col in columns.items() if col.n_missing]
    return DatasetProfile(
        n_rows=len(df),
        n_duplicate_rows=count_duplicate_rows(
            df,
            {name: col.n_unique for name, col in columns.items()},
        ),
        columns=columns,
        scope=scope,
        dataset_version=dataset_version,
        fingerprint=frame_fingerprint(df, digests),
        missingness=missingness_pattern(df, missing, max_rows=missingness_max_rows),
        duplicate_columns=duplicates,
    )


def get_class_balance(profile: DatasetProfile, target: str) -> ClassBalance:
    """Читаем полное сохранённое распределение; не обращаемся к исходной таблице."""
    column = profile.columns[target]
    counts = column.value_counts
    n_labeled = profile.n_rows - column.n_missing
    if (
        counts is None
        or len(counts) != column.n_unique
        or sum(x.count for x in counts) != n_labeled
    ):
        raise ValueError(
            "Полное распределение таргета не сохранено; "
            "нужен отдельный целевой расчёт при профилировании"
        )
    return _balance(target, counts, column.n_missing, profile)


def _balance(
    target: str, counts: list[ValueCount], n_missing: int, profile: DatasetProfile
) -> ClassBalance:
    """Собирает модель распределения из сохранённых частот."""
    n_labeled = sum(x.count for x in counts)
    return ClassBalance(
        target=target,
        n_labeled=n_labeled,
        n_missing=n_missing,
        n_classes=len(counts),
        classes=[
            ClassFrequency(value=x.value, count=x.count, share=x.count / n_labeled)
            for x in counts
        ],
        imbalance_ratio=(
            max(x.count for x in counts) / min(x.count for x in counts)
            if len(counts) >= 2
            else None
        ),
        source_fingerprint=profile.fingerprint,
        scope=profile.scope,
        sampled=profile.sampled,
    )


def prepare_class_balance(
    profile: DatasetProfile,
    train_df: pd.DataFrame,
    target: str,
) -> ClassBalance:
    """Отдельная операция worker после подтверждения таргета и выделения train.

    Применяется и к высококардинальным классам, и к столбцам с ролью группы/ID.
    Не вызывается из tools_node. Результат сохраняется отдельно для агента.
    """
    if profile.scope != "train" or profile.sampled:
        raise ValueError("Нужен профиль полной обучающей части")
    check_profile_frame(profile, train_df)
    try:
        return get_class_balance(profile, target)
    except ValueError:
        counts = train_df[target].value_counts()
        records = _frequency_records(counts[counts > 0])
        if records is None:
            raise ValueError("Неподдерживаемые значения классов") from None
        return _balance(target, records, profile.columns[target].n_missing, profile)
