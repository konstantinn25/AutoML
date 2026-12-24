"""Деление строк до расчёта статистики и формирования файлов модели."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from automl_db.split_plan import ByTime, Shuffle, SplitPlan
from data_analysis.analysis_utils import check_frame


@dataclass
class Parts:
    """Части с одинаковыми колонками и исходными позициями строк для контроля."""

    train: pd.DataFrame
    validation: pd.DataFrame | None
    test: pd.DataFrame


def _assign(units: pd.Series, rule: Shuffle, rng: np.random.Generator) -> pd.Series:
    if units.isna().any():
        raise ValueError("Идентификаторы групп не должны содержать пропуски")
    values = units.drop_duplicates().to_numpy(copy=True)
    rng.shuffle(values)
    n_test = max(1, round(len(values) * rule.test))
    n_val = max(1, round(len(values) * rule.validation)) if rule.validation else 0
    if n_test + n_val >= len(values):
        raise ValueError("Недостаточно строк, групп или примеров класса")
    labels = pd.Series("train", index=units.index)
    labels.loc[units.isin(values[:n_test])] = "test"
    labels.loc[units.isin(values[n_test : n_test + n_val])] = "validation"
    return labels


def _shuffle(df: pd.DataFrame, target: str, rule: Shuffle) -> pd.Series:
    rng = np.random.default_rng(rule.seed)
    positions = pd.Series(df.index, index=df.index)
    if rule.method == "stratified":
        by_class = positions.groupby(df[target], sort=False, observed=True)
        labels = [_assign(part, rule, rng) for _, part in by_class]
        combined: pd.Series = pd.concat(labels)
        return combined.sort_index()
    return _assign(df[rule.group] if rule.group else positions, rule, rng)


def _periods(df: pd.DataFrame, rule: ByTime) -> pd.Series:
    if rule.month:
        dates = pd.DataFrame({"year": df[rule.time], "month": df[rule.month], "day": 1})
        times = pd.to_datetime(dates, errors="raise")
    else:
        times = pd.to_datetime(df[rule.time], errors="raise")
    if times.isna().any():
        raise ValueError("Пропущен момент прогноза")
    labels = pd.Series("train", index=df.index)
    if rule.validation_start:
        labels.loc[times >= rule.validation_start] = "validation"
    labels.loc[times >= rule.test_start] = "test"
    if rule.known_at:
        known = pd.to_datetime(df[rule.known_at], errors="raise")
        if (known < times).any():
            raise ValueError("Время исхода предшествует моменту прогноза")
        train_end = rule.validation_start or rule.test_start
        late_train = labels.eq("train") & (known >= train_end)
        late_val = labels.eq("validation") & (known >= rule.test_start)
        labels.loc[known.isna() | late_train | late_val] = "skip"
    return labels.loc[times.sort_values(kind="stable").index]


def split_table(table: pd.DataFrame, plan: SplitPlan) -> Parts:
    """Разделяет по позициям. Только согласованные поля попадут в Parquet."""
    check_frame(table)
    df = table.reset_index(drop=True)
    target = plan.target
    if not {target, *plan.features}.issubset(df.columns):
        raise ValueError("Отсутствует таргет или согласованный признак")
    if df[target].isna().any():
        raise ValueError("Сначала определите правила для неизвестного таргета")
    if plan.problem_type == "regression":
        values = df[target]
        if not pd.api.types.is_numeric_dtype(values) or not np.isfinite(values).all():
            raise ValueError("Для регрессии нужен конечный числовой таргет")
    if isinstance(plan.rule, ByTime):
        labels = _periods(df, plan.rule)
        with_validation = plan.rule.validation_start is not None
    else:
        labels = _shuffle(df, target, plan.rule)
        with_validation = plan.rule.validation > 0

    def take(name: str) -> pd.DataFrame:
        positions = labels.index[labels.eq(name)]
        if positions.empty:
            raise ValueError(f"Пустая часть {name}. Проверьте доли и границы")
        return df.loc[positions, [*plan.features, target]].copy()

    train = take("train")
    validation = take("validation") if with_validation else None
    test = take("test")
    if plan.problem_type != "regression":
        classes = set(train[target])
        if len(classes) < 2 or (len(classes) == 2) != (plan.problem_type == "binary"):
            raise ValueError("Классы train не соответствуют типу задачи")
        for part in (validation, test):
            if part is not None and not set(part[target]) <= classes:
                raise ValueError("Вне train обнаружен неизвестный класс")
    return Parts(train, validation, test)
