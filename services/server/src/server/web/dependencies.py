"""Зависимости аутентификации веб-интерфейса."""

from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from jwt import ExpiredSignatureError, InvalidTokenError

from server.auth.dependencies import UserNotFoundError, decode_verified_user
from server.auth.schemas import UserInfo
from server.service.container import AppContainer

AUTH_COOKIE_NAME = "automl_access_token"


def get_current_user_from_cookie(request: Request) -> UserInfo:
    """
    Проверяет JWT из HttpOnly-cookie и возвращает пользователя.

    В режиме PostgreSQL, как и в API, дополнительно проверяется
    существование пользователя: удалённый аккаунт теряет доступ сразу.
    """
    container: AppContainer = request.app.state.container

    token = request.cookies.get(AUTH_COOKIE_NAME)

    if token is None:
        raise _auth_failure()

    try:
        return decode_verified_user(token, container)
    except (
        ExpiredSignatureError,
        InvalidTokenError,
        UserNotFoundError,
        KeyError,
    ):
        raise _auth_failure() from None


CurrentUser = Annotated[UserInfo, Depends(get_current_user_from_cookie)]


def _auth_failure() -> HTTPException:
    """
    Собирает ошибку доступа для браузера и htmx.

    Браузер следует 303-редиректу на страницу входа;
    htmx обрабатывает заголовок ``HX-Redirect`` независимо от статус-кода.
    """
    return HTTPException(
        status_code=status.HTTP_303_SEE_OTHER,
        headers={"Location": "/login", "HX-Redirect": "/login"},
    )
