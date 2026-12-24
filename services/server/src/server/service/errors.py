"""Ошибки сервиса диалога; тексты безопасны для передачи клиенту API."""

from typing import ClassVar, final


class DialogError(Exception):
    """Базовая ошибка сервиса диалога с HTTP-отображением."""

    status_code: ClassVar[int] = 400
    detail: ClassVar[str] = "Ошибка диалога"

    def __init__(self, detail: str | None = None) -> None:
        """Позволяет уточнить стандартное сообщение ошибки."""
        super().__init__(detail or self.detail)


@final
class UnknownDatasetError(DialogError):
    status_code = 404
    detail = "Датасет не найден или недоступен"


@final
class UnknownSessionError(DialogError):
    status_code = 404
    detail = "Сессия не найдена"


@final
class SessionOwnershipError(DialogError):
    status_code = 403
    detail = "Сессия принадлежит другому пользователю"


@final
class DatasetNotReadyError(DialogError):
    status_code = 409
    detail = "Профиль датасета ещё не готов"


@final
class InvalidSessionStateError(DialogError):
    status_code = 409
    detail = "Действие недоступно в текущем состоянии сессии"


@final
class RawDataMissingError(DialogError):
    status_code = 409
    detail = "Исходная таблица недоступна; подготовка train невозможна"


@final
class FactPreparationError(DialogError):
    status_code = 409
    detail = "Подготовка train не выполнена"
