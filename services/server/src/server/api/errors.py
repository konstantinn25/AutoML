"""Отображение ошибок сервиса диалога на ответы API."""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from server.service.errors import DialogError


def install_dialog_error_handlers(app: FastAPI) -> None:
    """Регистрирует обработчик DialogError; статус и текст определяет подкласс."""

    async def handle(request: Request, error: Exception) -> JSONResponse:
        """Возвращает JSON с деталями ошибки сервиса."""
        _ = request

        if isinstance(error, DialogError):
            return JSONResponse(
                status_code=error.status_code,
                content={"detail": str(error)},
            )

        return JSONResponse(
            status_code=500,
            content={"detail": "Внутренняя ошибка сервиса диалога"},
        )

    app.add_exception_handler(DialogError, handle)
