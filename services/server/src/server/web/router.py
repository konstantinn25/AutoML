"""Маршруты веб-интерфейса (Jinja2 + htmx)."""

import asyncio
from pathlib import Path
from secrets import compare_digest
from typing import Annotated, Any

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import RedirectResponse, Response, StreamingResponse
from langchain_core.messages import AnyMessage

from server.agent.chat import extract_task_definition, extract_worker_payload
from server.auth.jwt import create_access_token
from server.service.container import AppContainer
from server.service.errors import DialogError
from server.service.registration import register_raw_dataset
from server.settings import Settings
from server.storage.sessions import SessionRecord
from server.utils import (
    get_dataset_id_from_filename,
    get_safe_file_name,
    get_uploads_dir,
)
from server.web.dependencies import AUTH_COOKIE_NAME, CurrentUser
from server.web.streaming import stream_chat_turn
from server.web.templating import templates
from server.web.views.chat import build_chat_view
from server.web.views.config import ConfigView, build_config_view
from server.web.views.confirmation import ConfirmationView, build_confirmation_view
from server.web.views.session import SessionView, build_session_views

router = APIRouter(tags=["ui"])

_UPLOAD_READ_ERROR = (
    "Не удалось прочитать файл датасета; поддерживаются CSV и ZIP с одним CSV."
)

_UPLOAD_MISSING_ERROR = "Выберите файл датасета."

_CONTINUE_CONFIGURATION_MESSAGE = (
    "Постановка задачи подтверждена; обучающая часть подготовлена. "
    "Собери конфигурацию обучения."
)


def _container(request: Request) -> AppContainer:
    """Корень приложения."""
    container: AppContainer = request.app.state.container

    return container


@router.get("/")
async def index() -> RedirectResponse:
    """Перенаправляет корень на главную страницу интерфейса."""
    return RedirectResponse(url="/chat", status_code=status.HTTP_307_TEMPORARY_REDIRECT)


@router.get("/login")
async def login_page(request: Request) -> Response:
    """Отображает форму входа"""
    return _render(request, "login.html", {"error": None})


@router.post("/login")
async def login(
    request: Request,
    username: Annotated[str, Form()],
    password: Annotated[str, Form()],
) -> Response:
    """Проверяет учётные данные и выпускает JWT в HttpOnly-cookie."""
    settings: Settings = _container(request).settings

    if not _credentials_valid(username, password, settings):
        return _render(
            request,
            "login.html",
            {"error": "Неверные учётные данные"},
            status_code=status.HTTP_401_UNAUTHORIZED,
        )

    response = RedirectResponse(url="/chat", status_code=status.HTTP_303_SEE_OTHER)

    # secure=False: интерфейс работает по http в локальном окружении.
    # Заглушка до Metadata DB: единственный сервисный аккаунт, user_id = username.
    response.set_cookie(
        AUTH_COOKIE_NAME,
        create_access_token(username, username, settings),
        httponly=True,
        samesite="lax",
    )

    return response


@router.post("/logout")
async def logout() -> RedirectResponse:
    """Сбрасывает cookie входа и возвращает на страницу логина."""
    response = RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)
    response.delete_cookie(AUTH_COOKIE_NAME)

    return response


@router.get("/chat")
async def chat_page(request: Request, user: CurrentUser) -> Response:
    """Отображает оболочку интерфейса: меню диалогов и правую панель."""
    container = _container(request)

    sessions = build_session_views(container.sessions.list_for_user(user.user_id))
    selected_session = _get_selected_session_id(request, sessions)

    context: dict[str, Any] = {
        "user": user.username,
        "sessions": sessions,
        "session_id": selected_session,
        "started": selected_session is not None,
    }

    if selected_session is not None:
        record = _get_owned_session(container, selected_session, user.user_id)
        context.update(_build_chat_context(container, sessions, record))

    return _render(request, "app.html", context)


@router.post("/chat/sessions")
async def create_session(
    request: Request,
    user: CurrentUser,
    file: Annotated[UploadFile, File(description="CSV или ZIP с таблицей датасета")],
) -> Response:
    """
    Открывает диалог пользователя по загруженному файлу датасета.

    Файл сохраняется в каталоге загрузок и профилируется при регистрации
    датасета; зарегистрированный датасет с тем же ID переиспользуется.
    Диалог уникален для пары (пользователь, датасет): существующий
    переоткрывается вместе с историей. Меню диалогов обновляется вне полосы (OOB).
    """
    container = _container(request)

    if not file.filename:
        return _start_error(request, _UPLOAD_MISSING_ERROR)

    dataset_id = get_dataset_id_from_filename(file.filename)

    if container.datasets.get(dataset_id, user.user_id) is None:
        try:
            path = await _save_upload(request, user.user_id, file)
            _ = register_raw_dataset(
                container.datasets,
                path,
                owner_id=user.user_id,
                dataset_id=dataset_id,
            )
        except ValueError:
            return _start_error(request, _UPLOAD_READ_ERROR)

    record = container.dialog.start_session(user.user_id, dataset_id)

    return _render(
        request,
        "partials/chat_pane_with_menu.html",
        _build_chat_context(
            container,
            build_session_views(container.sessions.list_for_user(user.user_id)),
            record,
        ),
    )


@router.get("/chat/sessions/{session_id}")
async def chat_pane(session_id: str, request: Request, user: CurrentUser) -> Response:
    """Возвращает панель чата выбранной сессии и обновлённое меню."""
    container = _container(request)

    session_record = _get_owned_session(container, session_id, user.user_id)

    return _render(
        request,
        "partials/chat_pane_with_menu.html",
        _build_chat_context(
            container,
            build_session_views(container.sessions.list_for_user(user.user_id)),
            session_record,
        ),
    )


@router.post("/chat/sessions/{session_id}/messages")
async def send_message(
    session_id: str,
    request: Request,
    message: Annotated[str, Form()],
    user: CurrentUser,
) -> Response:
    """
    Проводит ход диалога и отдаёт HTML-поток для htmx.

    Ход выполняет DialogService; чужая или несуществующая сессия неотличимо
    даёт 404. Пустое сообщение игнорируется без запуска агента.
    """
    container = _container(request)

    _ = _get_owned_session(container, session_id, user.user_id)

    text = message.strip()
    if not text:
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    return StreamingResponse(
        stream_chat_turn(container, session_id, user.user_id, text),
        media_type="text/html; charset=utf-8",
    )


@router.post("/chat/sessions/{session_id}/confirm-task")
async def confirm_task(
    session_id: str,
    request: Request,
    user: CurrentUser,
) -> Response:
    """Подтверждает постановку задачи и автоматически запускает ход конфигурации."""
    container = _container(request)

    _ = _get_owned_session(container, session_id, user.user_id)

    try:
        _ = await container.dialog.confirm_task(session_id, user.user_id)
    except DialogError as dialog_error:
        record = _get_owned_session(container, session_id, user.user_id)

        context = _build_chat_context(
            container,
            build_session_views(container.sessions.list_for_user(user.user_id)),
            record,
        )
        context["error"] = str(dialog_error)

        return _render(request, "partials/chat_pane_with_menu.html", context)

    return StreamingResponse(
        stream_chat_turn(
            container, session_id, user.user_id, _CONTINUE_CONFIGURATION_MESSAGE
        ),
        media_type="text/html; charset=utf-8",
    )


@router.post("/chat/sessions/{session_id}/launch-training")
async def launch_training(
    session_id: str,
    request: Request,
    user: CurrentUser,
) -> Response:
    """Отправляет согласованную конфигурацию в worker; заглушка запуска обучения."""
    container = _container(request)

    _ = _get_owned_session(container, session_id, user.user_id)

    error: str | None = None
    try:
        _ = container.dialog.launch_training(session_id, user.user_id)
    except DialogError as dialog_error:
        error = str(dialog_error)

    record = _get_owned_session(container, session_id, user.user_id)

    context = _build_chat_context(
        container,
        build_session_views(container.sessions.list_for_user(user.user_id)),
        record,
    )
    context["error"] = error

    return _render(request, "partials/chat_pane_with_menu.html", context)


def _render(
    request: Request,
    name: str,
    context: dict[str, Any],
    status_code: int = status.HTTP_200_OK,
) -> Response:
    """Рендерит шаблон с заданным контекстом."""
    return templates.TemplateResponse(
        request=request,
        name=name,
        context=context,
        status_code=status_code,
    )


def _start_error(request: Request, message: str) -> Response:
    """Панель запуска с сообщением об ошибке вместо нового диалога."""
    return _render(request, "partials/start_button.html", {"error": message})


def _build_chat_context(
    container: AppContainer,
    sessions: list[SessionView],
    record: SessionRecord,
) -> dict[str, Any]:
    """Собирает контекст панели чата и меню диалогов владельца."""
    history = container.chats.load_history(record.session_id)

    return {
        "sessions": sessions,
        "session_id": record.session_id,
        "session_view": next(view for view in sessions if view.id == record.session_id),
        "chat": build_chat_view(history),
        "confirmation": _build_confirmation_for(record, history),
        "config_panel": _build_config_panel_for(record, history),
        "error": None,
    }


def _build_confirmation_for(
    record: SessionRecord,
    history: list[AnyMessage],
) -> ConfirmationView | None:
    """Блок подтверждения для сессии в фазе ожидания; иначе None."""
    if record.status != "awaiting_confirmation":
        return None

    task = extract_task_definition(history)

    return build_confirmation_view(task) if task is not None else None


def _build_config_panel_for(
    record: SessionRecord,
    history: list[AnyMessage],
) -> ConfigView | None:
    """Панель конфигурации для сессии в фазе готовности к запуску; иначе None."""
    if record.status != "config_ready":
        return None

    payload = extract_worker_payload(history)

    return build_config_view(payload) if payload is not None else None


async def _save_upload(request: Request, user_id: str, file: UploadFile) -> Path:
    """
    Сохраняет загруженный файл в каталоге загрузок; возвращает путь.

    Путь нужен позже для подготовки train; имя составлено из пользователя
    и датасета, поэтому повторные загрузки не затирают чужие файлы.
    """
    settings: Settings = _container(request).settings

    filename = file.filename or ""
    suffix = Path(filename).suffix.lower() or ".csv"

    path = (
        get_uploads_dir(settings)
        / f"{get_safe_file_name(user_id)}-{get_dataset_id_from_filename(filename)}{suffix}"
    )

    data = await file.read()
    _ = await asyncio.to_thread(path.write_bytes, data)

    return path


def _get_owned_session(
    container: AppContainer,
    session_id: str,
    user_id: str,
) -> SessionRecord:
    """Возвращает сессию владельца."""
    try:
        return container.dialog.get_session(session_id, user_id)
    except DialogError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Сессия не найдена",
        ) from None


def _get_selected_session_id(
    request: Request, sessions: list[SessionView]
) -> str | None:
    """Выбирает сессию из параметра запроса или последнюю созданную."""
    ids = [view.id for view in sessions]
    requested = request.query_params.get("session")

    if requested in ids:
        return requested

    return ids[-1] if ids else None


def _credentials_valid(username: str, password: str, settings: Settings) -> bool:
    """Сверяет учётные данные с настройками сервиса."""
    if settings.auth_username is None or settings.auth_password is None:
        return False

    return username == settings.auth_username and compare_digest(
        password,
        settings.auth_password.get_secret_value(),
    )
