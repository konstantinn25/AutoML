"""Состояние одного хода графа; никаких таблиц и профилей."""

from typing import Annotated, NotRequired, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """История хранится отдельно от фактов датасета."""

    messages: Annotated[list[AnyMessage], add_messages]
    iterations: int
    dataset_id: NotRequired[str]
