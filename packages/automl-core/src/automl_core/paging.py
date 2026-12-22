"""Ограничение размера выдачи без усечения JSON и потери записей."""

import json
from collections.abc import Sequence
from typing import Any

TOOL_BYTES = 4096


def json_bytes(value: Any) -> int:
    """Размер компактного JSON в UTF-8."""
    return len(
        json.dumps(
            value, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
    )


def page(
    items: Sequence[Any],
    *,
    offset: int = 0,
    limit: int = 10,
    metadata: dict[str, Any] | None = None,
    max_bytes: int = TOOL_BYTES,
) -> dict[str, Any]:
    """Постраничная выдача с точным количеством и ограничением байтов."""
    if offset < 0 or not 1 <= limit <= 50:
        raise ValueError("offset >= 0, limit от 1 до 50")
    result = {
        **(metadata or {}),
        "total": len(items),
        "offset": offset,
        "next_offset": None,
        "items": [],
    }
    for item in items[offset : offset + limit]:
        candidate = [*result["items"], item]
        end = offset + len(candidate)
        trial = {
            **result,
            "items": candidate,
            "next_offset": end if end < len(items) else None,
        }
        if json_bytes(trial) > max_bytes:
            if not result["items"]:
                raise ValueError(
                    "Одна запись превышает лимит выдачи; требуется локальная диагностика"
                )
            break
        result = trial
    if json_bytes(result) > max_bytes:
        raise ValueError("Метаданные превышают лимит выдачи")
    return result
