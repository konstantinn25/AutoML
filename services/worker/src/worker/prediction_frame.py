"""Подготовка одной строки по сохранённой схеме модели."""

from math import isfinite
from warnings import catch_warnings, simplefilter

import pandas as pd
from automl_db.schemas import Column, ForwardRequest, Scalar
from pandas.api import types as ptypes


class FeatureValueError(ValueError):
    """Значение запроса не соответствует признаку модели."""


class FeatureSchemaError(ValueError):
    """Сохранённая схема повреждена или содержит неподдерживаемый тип."""


def _category(column: Column, value: Scalar) -> pd.Series:
    if not column.categories:
        raise FeatureSchemaError(f"Нет категорий признака {column.name!r}.")
    try:
        dtype = pd.CategoricalDtype(
            categories=column.categories, ordered=column.ordered
        )
    except (ValueError, TypeError, OverflowError) as error:
        raise FeatureSchemaError("Некорректный словарь категорий.") from error
    if not any(
        type(item) is type(value) and item == value for item in column.categories
    ):
        raise FeatureValueError(f"Неизвестная категория признака {column.name!r}.")
    return pd.Series([value], dtype=dtype)


def _typed_column(column: Column, value: Scalar) -> pd.Series:
    if column.dtype == "category":
        return _category(column, value)
    try:
        dtype = ptypes.pandas_dtype(column.dtype)
    except (TypeError, ValueError) as error:
        raise FeatureSchemaError(
            f"Неизвестный тип признака {column.name!r}."
        ) from error

    if ptypes.is_object_dtype(dtype):
        return pd.Series([value], dtype=object)
    if ptypes.is_bool_dtype(dtype):
        if type(value) is bool:
            return pd.Series([value], dtype=dtype)
    elif ptypes.is_integer_dtype(dtype):
        if type(value) is int:
            result = pd.Series([value], dtype=dtype)
            if int(result.iloc[0]) == value:
                return result
    elif ptypes.is_float_dtype(dtype):
        if type(value) in (float, int):
            with catch_warnings():
                simplefilter("error", RuntimeWarning)
                result = pd.Series([value], dtype=dtype)
            number = float(result.iloc[0])
            if (
                isfinite(number)
                and (number != 0 or value == 0)
                and (type(value) is float or number == value)
            ):
                return result
    elif isinstance(dtype, pd.StringDtype):
        if isinstance(value, str):
            return pd.Series([value], dtype=dtype)
    elif ptypes.is_datetime64_any_dtype(dtype):
        if isinstance(value, str):
            timestamp = pd.to_datetime(value, format="ISO8601")
            if pd.notna(timestamp) and (timestamp.tz is not None) == isinstance(
                dtype, pd.DatetimeTZDtype
            ):
                if isinstance(dtype, pd.DatetimeTZDtype):
                    timestamp = timestamp.tz_convert(dtype.tz)
                result = pd.Series([timestamp], dtype=dtype)
                if result.iloc[0] == timestamp:
                    return result
    else:
        raise FeatureSchemaError(f"Неподдерживаемый тип признака {column.name!r}.")
    raise ValueError


def build_prediction_frame(
    request: ForwardRequest, schema: list[Column]
) -> pd.DataFrame:
    """Восстанавливает столбцы по схеме, исключая неявное преобразование запроса."""
    values = request.ordered_features(schema)
    columns: dict[str, pd.Series] = {}
    for column in schema:
        try:
            columns[column.name] = _typed_column(column, values[column.name])
        except (FeatureValueError, FeatureSchemaError):
            raise
        except (ValueError, TypeError, OverflowError, RuntimeWarning):
            raise FeatureValueError(
                f"Признак {column.name!r} требует значение типа {column.dtype}."
            ) from None
    return pd.DataFrame(columns)
