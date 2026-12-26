"""Контракт предсказаний без обращения к базе и AutoGluon."""

import pytest
from automl_db.schemas import Column, ForwardRequest, ForwardResponse, Probability
from pydantic import ValidationError


def test_forward_example() -> None:
    """Пример из плана чекпоинта совпадает с форматом API."""
    request = ForwardRequest.model_validate_json(
        '{"model_id":15,"features":{"OverallQual":8,"GrLivArea":1800,"YearBuilt":2015}}'
    )
    assert not request.return_probabilities
    result = ForwardResponse(model_id=request.model_id, prediction=245000)
    assert result.model_dump(exclude_none=True) == {
        "model_id": 15,
        "prediction": 245000,
    }


def test_feature_order_and_types() -> None:
    """Порядок восстанавливается без преобразования типов и изменения запроса."""
    request = ForwardRequest(
        model_id=1, features={"z": True, "a b": 2.5, "код": "001", "x": 1}
    )
    schema = [
        Column(name=name, dtype=dtype)
        for name, dtype in [
            ("код", "object"),
            ("x", "int64"),
            ("a b", "float64"),
            ("z", "bool"),
        ]
    ]
    ordered = request.ordered_features(schema)
    assert list(ordered) == ["код", "x", "a b", "z"]
    assert ordered["код"] == "001"
    assert list(map(type, ordered.values())) == [str, int, float, bool]
    assert list(request.features) == ["z", "a b", "код", "x"]


@pytest.mark.parametrize(
    "changes",
    [
        {"model_id": 0},
        {"model_id": -1},
        {"model_id": True},
        {"model_id": "1"},
        {"model_id": 1.5},
        {"model_id": 2**63},
        {"features": {}},
        {"features": {"": 1}},
        {"features": {"x": None}},
        {"features": {"x": []}},
        {"features": {"x": {}}},
        {"features": {"x": float("inf")}},
        {"features": {"x": float("nan")}},
        {"user_id": 1},
        {"model_path": "/tmp/model"},
        {"return_probabilities": "true"},
    ],
)
def test_bad_request(changes: dict[str, object]) -> None:
    """Некорректный ввод отклоняется до поиска модели."""
    with pytest.raises(ValidationError):
        ForwardRequest.model_validate({"model_id": 1, "features": {"x": 1}, **changes})


@pytest.mark.parametrize(
    ("keys", "message"),
    [
        (["x"], "Отсутствуют признаки: y"),
        (["x", "y", "z"], "Лишние признаки: z"),
        (["z"], "Отсутствуют признаки: x, y. Лишние признаки: z"),
    ],
)
def test_schema_mismatch(keys: list[str], message: str) -> None:
    """Проверяет пропуски, лишние поля и одновременное несовпадение."""
    request = ForwardRequest(model_id=1, features=dict.fromkeys(keys, 1))
    with pytest.raises(ValueError) as error:
        request.ordered_features([Column(name=k, dtype="int64") for k in ("x", "y")])
    assert str(error.value) == message


def test_duplicate_schema() -> None:
    """Повторение имени в сохранённой схеме не должно теряться в словаре."""
    col = Column(name="x", dtype="int64")
    with pytest.raises(ValueError, match="повторяющиеся"):
        ForwardRequest(model_id=1, features={"x": 1}).ordered_features([col, col])


def test_class_probabilities() -> None:
    """Ответ сохраняет числовые метки и проверяет сумму вероятностей."""
    values = [
        Probability(label=0, probability=0.25),
        Probability(label=1, probability=0.75),
    ]
    result = ForwardResponse(model_id=1, prediction=1, probabilities=values)
    assert result.probabilities == values
    with pytest.raises(ValidationError):
        ForwardResponse(model_id=1, prediction=1, probabilities=values[:1])
