"""Проверка преобразования JSON в одну строку входных признаков."""

import pandas as pd
import pytest
from automl_db.schemas import Column, ForwardRequest, Scalar
from worker.prediction_frame import (
    FeatureSchemaError,
    FeatureValueError,
    build_prediction_frame,
)
from worker.split_storage import describe_columns


def _frame(dtype: str, value: Scalar) -> pd.DataFrame:
    return build_prediction_frame(
        ForwardRequest(model_id=1, features={"x": value}),
        [Column(name="x", dtype=dtype)],
    )


def test_restored_frame() -> None:
    """Схема, прошедшая через JSON, воспроизводит исходную строку обучения."""
    train = pd.DataFrame(
        {
            "район": pd.Categorical(
                ["центр"], categories=["окраина", "центр"], ordered=True
            ),
            "area": pd.Series([45.25], dtype="float32"),
            "rooms": pd.Series([2], dtype="Int16"),
            "new": pd.Series([False], dtype="boolean"),
            "code": pd.Series(["001"], dtype="string"),
            "text": pd.Series(["пример"], dtype=object),
            "date": pd.to_datetime(["2026-01-02"]),
        }
    )
    schema = [
        Column.model_validate_json(c.model_dump_json()) for c in describe_columns(train)
    ]
    request = ForwardRequest.model_validate_json(
        '{"model_id":1,"features":{"new":false,"code":"001","date":"2026-01-02","rooms":2,"район":"центр","text":"пример","area":45.25}}'
    )
    pd.testing.assert_frame_equal(build_prediction_frame(request, schema), train)


@pytest.mark.parametrize(
    ("dtype", "value"),
    [
        ("int8", -128),
        ("uint8", 255),
        ("UInt64", 2**64 - 1),
        ("float64", 5),
        ("Float32", 1.25),
        ("bool", True),
        ("object", 7),
    ],
)
def test_valid_values(dtype: str, value: Scalar) -> None:
    """Поддерживаются обычные и расширенные типы pandas."""
    frame = _frame(dtype, value)
    assert str(frame["x"].dtype) == dtype
    assert frame.iloc[0, 0] == value


@pytest.mark.parametrize(
    ("dtype", "value"),
    [
        ("int8", 128),
        ("uint8", -1),
        ("Int64", 2**63),
        ("int32", 1.5),
        ("int64", True),
        ("int64", "1"),
        ("float32", 1e100),
        ("Float32", 1e-100),
        ("float32", 2**24 + 1),
        ("float64", False),
        ("float64", "2.5"),
        ("boolean", 1),
        ("bool", "false"),
        ("string", 1),
        ("datetime64[ns]", "2026-02-31"),
        ("datetime64[ns]", "NaT"),
        ("datetime64[ns]", 123),
        ("datetime64[ns]", "2026-01-02T00:00:00Z"),
        ("datetime64[ns, UTC]", "2026-01-02"),
        ("datetime64[s]", "2026-01-01T10:00:00.123"),
    ],
)
def test_invalid_values(dtype: str, value: Scalar) -> None:
    """Отклоняет значения с неверным типом, переполнением или потерей точности."""
    with pytest.raises(FeatureValueError, match="'x'"):
        _frame(dtype, value)


def test_timezone() -> None:
    """Сохраняет момент времени при приведении часового пояса."""
    frame = _frame("datetime64[ns, UTC]", "2026-01-02T03:00:00+03:00")
    assert frame.iloc[0, 0] == pd.Timestamp("2026-01-02", tz="UTC")


@pytest.mark.parametrize("value", [True, "1", 3])
def test_unknown_category(value: Scalar) -> None:
    """Логическая метка и строка не заменяют целую метку."""
    schema = [Column(name="x", dtype="category", categories=[1, 2])]
    with pytest.raises(FeatureValueError, match="категория"):
        build_prediction_frame(
            ForwardRequest(model_id=1, features={"x": value}), schema
        )


@pytest.mark.parametrize(
    "column",
    [
        Column(name="x", dtype="category"),
        Column(name="x", dtype="category", categories=[1, 1]),
        Column(name="x", dtype="unknown"),
        Column(name="x", dtype="complex128"),
    ],
)
def test_invalid_schema(column: Column) -> None:
    """Ошибка сохранённой схемы отличается от ошибки значения."""
    with pytest.raises(FeatureSchemaError):
        build_prediction_frame(ForwardRequest(model_id=1, features={"x": 1}), [column])
