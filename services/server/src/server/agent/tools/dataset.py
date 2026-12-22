"""Инструменты чтения фактов; DataFrame и полный профиль не попадают в LLM."""

import json
from collections.abc import Callable, Sequence
from typing import Any, Literal

from automl_core.agent_config import TrainingRequest, build_worker_payload
from automl_core.configuration_builder import (
    ALLOWED_METRICS,
    DEFAULT_NUM_GPUS,
    DEFAULT_TIME_LIMIT,
)
from automl_core.facts import (
    DatasetFacts,
    Role,
    dataset_summary,
    outliers,
    statistics,
)
from automl_core.tool_results import (
    balance_page,
    correlations_page,
    issues_page,
    missingness_page,
    search_page,
)
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, ConfigDict, Field

from server.agent.tools.ask_user import ask_user


class Args(BaseModel):
    """Пустой или расширенный контракт инструмента."""

    model_config = ConfigDict(extra="forbid")


class PageArgs(Args):
    offset: int = Field(default=0, ge=0, description="Смещение страницы")
    limit: int = Field(default=10, ge=1, le=50, description="Максимум записей")


class SearchArgs(PageArgs):
    query: str = Field(
        default="", max_length=256, description="Подстрока имени столбца"
    )
    role: Role | None = Field(default=None, description="Предполагаемая роль")
    kind: str | None = Field(default=None, max_length=32, description="Тип столбца")


class ColumnArgs(Args):
    column: str = Field(min_length=1, description="Точное имя столбца")


class BalanceArgs(PageArgs):
    target: str = Field(min_length=1, description="Подтверждённый таргет")


class MissingArgs(PageArgs):
    section: Literal["columns", "pairs"] = "columns"


class CorrelationArgs(PageArgs):
    section: Literal["pairs", "target_pairs"] = "pairs"


class IssueArgs(PageArgs):
    code: str | None = Field(default=None, max_length=64)
    column: str | None = None
    severity: Literal["info", "warning", "critical"] | None = None


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _tool(
    name: str, description: str, schema: type[BaseModel], function: Callable[..., Any]
) -> BaseTool:
    return StructuredTool.from_function(
        func=function, name=name, description=description, args_schema=schema
    )


def dataset_tools(facts: DatasetFacts) -> Sequence[BaseTool]:
    """Создаёт набор тулов для одной привязанной версии датасета."""

    def summary() -> str:
        return _json(dataset_summary(facts))

    def search(
        query: str = "",
        role: Role | None = None,
        kind: str | None = None,
        offset: int = 0,
        limit: int = 10,
    ) -> str:
        return _json(
            search_page(
                facts, query=query, role=role, kind=kind, offset=offset, limit=limit
            )
        )

    def capabilities() -> str:
        return _json(
            {
                "metrics": ALLOWED_METRICS,
                "validation": ["auto", "holdout", "bagging"],
                "default_time_limit": DEFAULT_TIME_LIMIT,
                "default_num_gpus": DEFAULT_NUM_GPUS,
                "model_codes_checked_by_worker": True,
            }
        )

    def column_statistics(column: str) -> str:
        return _json(statistics(facts, column))

    def column_outliers(column: str) -> str:
        return _json(outliers(facts, column))

    def balance(target: str, offset: int = 0, limit: int = 10) -> str:
        return _json(balance_page(facts, target, offset=offset, limit=limit))

    def missing(
        section: Literal["columns", "pairs"] = "columns",
        offset: int = 0,
        limit: int = 10,
    ) -> str:
        return _json(
            missingness_page(facts, section=section, offset=offset, limit=limit)
        )

    def correlations(
        section: Literal["pairs", "target_pairs"] = "pairs",
        offset: int = 0,
        limit: int = 10,
    ) -> str:
        return _json(
            correlations_page(facts, section=section, offset=offset, limit=limit)
        )

    def issue_reader(source: Literal["quality", "leakage"]) -> Callable[..., str]:
        def read(
            code: str | None = None,
            column: str | None = None,
            severity: str | None = None,
            offset: int = 0,
            limit: int = 10,
        ) -> str:
            return _json(
                issues_page(
                    facts,
                    source=source,
                    code=code,
                    column=column,
                    severity=severity,
                    offset=offset,
                    limit=limit,
                )
            )

        return read

    def submit(**kwargs: Any) -> str:
        # Полный JSON перехватывается tool_node и помещается в artifact.
        return build_worker_payload(
            facts, TrainingRequest.model_validate(kwargs)
        ).model_dump_json()

    basic = [
        ask_user,
        _tool(
            "profile_dataset",
            "Краткая сводка; не содержит списка всех колонок.",
            Args,
            summary,
        ),
        _tool(
            "search_columns",
            "Поиск колонок; листай next_offset при необходимости.",
            SearchArgs,
            search,
        ),
        _tool(
            "get_capabilities",
            "Поддерживаемые метрики и настройки worker.",
            Args,
            capabilities,
        ),
    ]
    if facts.train is None:
        return basic
    return [
        *basic,
        _tool(
            "get_column_statistics",
            "Агрегаты одного столбца train.",
            ColumnArgs,
            column_statistics,
        ),
        _tool(
            "detect_outliers",
            "Доли выбросов одного столбца train.",
            ColumnArgs,
            column_outliers,
        ),
        _tool(
            "get_class_balance",
            "Страницы баланса подтверждённого таргета.",
            BalanceArgs,
            balance,
        ),
        _tool(
            "get_missingness_pattern",
            "Страницы колонок с пропусками или пар пропусков.",
            MissingArgs,
            missing,
        ),
        _tool(
            "get_correlations",
            "Страницы заранее рассчитанных top-N корреляций train.",
            CorrelationArgs,
            correlations,
        ),
        _tool(
            "detect_problematic_features",
            "Страницы предупреждений качества train.",
            IssueArgs,
            issue_reader("quality"),
        ),
        _tool(
            "check_leakage",
            "Страницы сигналов утечек train; статистические сигналы не доказательство.",
            IssueArgs,
            issue_reader("leakage"),
        ),
        _tool(
            "submit_config",
            "Передать согласованные параметры worker. Не выдумывать подтверждение пользователя.",
            TrainingRequest,
            submit,
        ),
    ]
