"""Сериализация фактов в компактный JSON для наблюдений тула."""

import json
from typing import Any


def to_json(value: Any) -> str:
    """Готовит наблюдение для модели: компактный JSON без NaN и Infinity."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
