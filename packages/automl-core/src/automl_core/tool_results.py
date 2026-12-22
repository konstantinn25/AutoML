"""Ограниченные представления подготовленных фактов для инструментов LLM."""

from typing import Any, Literal

from automl_core.facts import (
    DatasetFacts,
    Role,
    agent_balance,
    column_records,
    missingness,
    train_profile,
)
from automl_core.paging import TOOL_BYTES, json_bytes, page


def search_page(
    facts: DatasetFacts,
    *,
    query: str = "",
    role: Role | None = None,
    kind: str | None = None,
    offset: int = 0,
    limit: int = 10,
) -> dict[str, Any]:
    """Страница схемы; полная схема остаётся вне LLM."""
    return page(
        column_records(facts, query=query, role=role, kind=kind),
        offset=offset,
        limit=limit,
    )


def balance_page(
    facts: DatasetFacts, target: str, *, offset: int = 0, limit: int = 10
) -> dict[str, Any]:
    """Страница классов с маскированными неразрешёнными метками."""
    result = agent_balance(facts, target)
    classes = result.pop("classes")
    return page(classes, offset=offset, limit=limit, metadata=result)


def missingness_page(
    facts: DatasetFacts,
    *,
    section: Literal["columns", "pairs"] = "columns",
    offset: int = 0,
    limit: int = 10,
) -> dict[str, Any]:
    """Страница колоночных или совместных пропусков train."""
    result = missingness(facts)
    high = result.pop("high_missingness")
    pattern = result.pop("pattern") or {}
    pairs = pattern.pop("pairs", [])
    records = (
        [{"column": key, "missing_share": share} for key, share in high.items()]
        if section == "columns"
        else pairs
    )
    return page(
        records,
        offset=offset,
        limit=limit,
        metadata={**result, **pattern, "section": section},
    )


def correlations_page(
    facts: DatasetFacts,
    *,
    section: Literal["pairs", "target_pairs"] = "pairs",
    offset: int = 0,
    limit: int = 10,
) -> dict[str, Any]:
    """Страница сохранённого top-N, с указанием объёма проверки."""
    train_profile(facts)
    if facts.correlations is None:
        raise ValueError("Корреляции не подготовлены")
    result = facts.correlations.model_dump(mode="json")
    pairs, target_pairs = result.pop("pairs"), result.pop("target_pairs")
    return page(
        pairs if section == "pairs" else target_pairs,
        offset=offset,
        limit=limit,
        metadata={**result, "section": section},
    )


def _availability_parts(
    issue: dict[str, Any], issue_count: int, column: str | None
) -> list[dict[str, Any]]:
    """Делит список признаков одного предупреждения без изменения фактов."""
    columns: list[str] = issue["columns"]
    part = {**issue, "columns": [], "column_total": len(columns)}
    if column is not None:
        return [{**part, "columns": [column], "column_offset": columns.index(column)}]

    # Даже если в каждой части по одному имени, поля страницы займут не больше
    # этого объёма. Для next_offset учитываем и число, и JSON-значение null.
    max_total = issue_count - 1 + len(columns)
    envelope = {
        "total_issues": issue_count,
        "total": max_total,
        "offset": max_total,
        "next_offset": max_total if json_bytes(max_total) > json_bytes(None) else None,
        "items": [{**part, "column_offset": len(columns)}],
    }
    budget = TOOL_BYTES - json_bytes(envelope)
    parts: list[dict[str, Any]] = []
    start = used = 0
    for index, name in enumerate(columns):
        size = json_bytes(name)
        if index > start and used + 1 + size > budget:
            parts.append(
                {**part, "columns": columns[start:index], "column_offset": start}
            )
            start = index
            used = 0
        used += size + (1 if index > start else 0)
    parts.append({**part, "columns": columns[start:], "column_offset": start})
    return parts


def issues_page(
    facts: DatasetFacts,
    *,
    source: Literal["quality", "leakage"],
    code: str | None = None,
    column: str | None = None,
    severity: str | None = None,
    offset: int = 0,
    limit: int = 10,
) -> dict[str, Any]:
    """Фильтрует предупреждения; ограничение относится к выдаче, не расчёту."""
    train_profile(facts)
    issues = facts.quality if source == "quality" else facts.leakage
    selected = [
        x.model_dump(mode="json")
        for x in issues
        if (code is None or x.code == code)
        and (column is None or column in x.columns)
        and (severity is None or x.severity == severity)
    ]
    if source == "leakage":
        for index, issue in enumerate(selected):
            if issue["code"] != "availability_unchecked":
                continue
            # Обычное предупреждение возвращаем целиком, как и раньше.
            try:
                page(selected, offset=index, limit=1)
            except ValueError:
                count = len(selected)
                selected[index : index + 1] = _availability_parts(issue, count, column)
                return page(
                    selected,
                    offset=offset,
                    limit=limit,
                    metadata={"total_issues": count},
                )
    return page(selected, offset=offset, limit=limit)
