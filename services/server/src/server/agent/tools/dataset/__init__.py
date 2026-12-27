"""Тулы чтения подготовленных фактов и постановки задачи."""

from collections.abc import Sequence

from automl_core.facts import DatasetFacts
from langchain_core.tools import BaseTool

from server.agent.tools.ask_user import ask_user
from server.agent.tools.dataset.check_leakage import make_check_leakage_tool
from server.agent.tools.dataset.detect_outliers import make_detect_outliers_tool
from server.agent.tools.dataset.detect_problematic_features import (
    make_detect_problematic_features_tool,
)
from server.agent.tools.dataset.get_capabilities import make_get_capabilities_tool
from server.agent.tools.dataset.get_class_balance import make_get_class_balance_tool
from server.agent.tools.dataset.get_column_statistics import (
    make_get_column_statistics_tool,
)
from server.agent.tools.dataset.get_correlations import make_get_correlations_tool
from server.agent.tools.dataset.get_missingness_pattern import (
    make_get_missingness_pattern_tool,
)
from server.agent.tools.dataset.profile_dataset import make_profile_dataset_tool
from server.agent.tools.dataset.search_columns import make_search_columns_tool
from server.agent.tools.dataset.submit_config import make_submit_config_tool
from server.agent.tools.dataset.submit_task import make_submit_task_tool


def dataset_tools(facts: DatasetFacts) -> Sequence[BaseTool]:
    """Собирает доступные тулы для одной привязанной версии датасета."""
    basic = [
        ask_user,
        make_profile_dataset_tool(facts),
        make_search_columns_tool(facts),
        make_get_capabilities_tool(facts),
        make_submit_task_tool(facts),
    ]

    if facts.train is None:
        return basic

    return [
        *basic,
        make_get_column_statistics_tool(facts),
        make_detect_outliers_tool(facts),
        make_get_class_balance_tool(facts),
        make_get_missingness_pattern_tool(facts),
        make_get_correlations_tool(facts),
        make_detect_problematic_features_tool(facts),
        make_check_leakage_tool(facts),
        make_submit_config_tool(facts),
    ]
