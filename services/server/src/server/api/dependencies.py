"""Общие FastAPI-зависимости endpoints."""

from typing import Annotated

from fastapi import Depends, Request

from server.auth.dependencies import get_current_user
from server.auth.schemas import UserInfo
from server.service.container import AppContainer


def get_container(http_request: Request) -> AppContainer:
    """Возвращает составной корень приложения."""
    container: AppContainer = http_request.app.state.container
    return container


Container = Annotated[AppContainer, Depends(get_container)]
CurrentUser = Annotated[UserInfo, Depends(get_current_user)]
