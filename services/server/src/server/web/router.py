"""Маршруты веб-интерфейса (Jinja2 + htmx)."""

import asyncio
from pathlib import Path
from secrets import compare_digest
from typing import Annotated, Any

from automl_db import training
from automl_db.chats import get_user_by_login
from fastapi import (
    APIRouter,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import (
    HTMLResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from langchain_core.messages import AnyMessage
from sqlalchemy.orm import Session

from server.agent.chat import extract_task_definition, extract_worker_payload
from server.api.dependencies import OptionalDbFactory, OptionalDbSession
from server.auth.jwt import create_access_token
from server.auth.passwords import verify_password
from server.service.container import AppContainer
from server.service.dialog import transaction
from server.service.errors import (
    DialogError,
    DialogOwnershipError,
    UnknownDialogError,
)
from server.service.registration import register_raw_dataset
from server.settings import Settings
from server.storage.dialogs import DialogRecord
from server.storage.uploads import InvalidUpload, save_upload, submit_profile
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
from server.web.views.dialog import DialogView, build_dialog_views

router = APIRouter(tags=["ui"])

_UPLOAD_READ_ERROR = (
    "Не удалось прочитать файл датасета; поддерживаются CSV и ZIP с одним CSV."
)

_UPLOAD_MISSING_ERROR = "Выберите файл датасета."

_UPLOAD_SAVE_ERROR = "Не удалось сохранить файл датасета; повторите попытку."

_UPLOAD_ZIP_ERROR = (
    "ZIP с несколькими таблицами не поддерживается; загрузите CSV "
    "или архив с одной таблицей."
)

_PROFILE_PENDING_ERROR = (
    "Профиль датасета ещё готовится; откройте диалог через несколько секунд."
)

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
    user_id = _authenticate(request, username, password)

    if user_id is None:
        return _render(
            request,
            "login.html",
            {"error": "Неверные учётные данные"},
            status_code=status.HTTP_401_UNAUTHORIZED,
        )

    response = RedirectResponse(url="/chat", status_code=status.HTTP_303_SEE_OTHER)

    # secure=False: интерфейс работает по http в локальном окружении.
    response.set_cookie(
        AUTH_COOKIE_NAME,
        create_access_token(user_id, username, _container(request).settings),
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
async def chat_page(
    request: Request,
    user: CurrentUser,
    db: OptionalDbSession,
) -> Response:
    """Отображает оболочку интерфейса: меню диалогов и правую панель."""
    container = _container(request)

    dialogs = _menu_views(container, db, user.user_id)
    selected_dialog = _get_selected_dialog_id(request, dialogs)

    context: dict[str, Any] = {
        "user": user.username,
        "dialogs": dialogs,
        "dialog_id": selected_dialog,
        "started": selected_dialog is not None,
    }

    if selected_dialog is not None:
        record = _get_owned_dialog(container, db, selected_dialog, user.user_id)
        context.update(
            _build_dialog_context(container, db, user.user_id, dialogs, record)
        )

    return _render(request, "app.html", context)


@router.post("/chat/dialogs")
async def create_dialog(
    request: Request,
    user: CurrentUser,
    db: OptionalDbSession,
    file: Annotated[UploadFile, File(description="CSV или ZIP с таблицей датасета")],
) -> Response:
    """
    Открывает диалог пользователя по загруженному файлу датасета.

    В режиме PostgreSQL файл публикуется тем же путём, что и POST /api/v1/datasets,
    а профилирование выполняет worker: до публикации структуры диалог не
    открывается. В локальном режиме файл сохраняется в каталоге загрузок
    и профилируется при регистрации. Диалог уникален для пары
    (пользователь, датасет): существующий переоткрывается вместе с историей.
    """
    container = _container(request)

    if not file.filename:
        return _start_error(request, _UPLOAD_MISSING_ERROR)

    dataset_id, upload_error = await _register_upload(request, user.user_id, file)

    if dataset_id is None:
        return _start_error(request, upload_error or _UPLOAD_READ_ERROR)

    try:
        record = container.dialog_service.start_dialog(db, user.user_id, dataset_id)
    except DialogError:
        # структурный профиль ещё не опубликован worker или датасет недоступен
        return _start_error(request, _PROFILE_PENDING_ERROR)

    return _render(
        request,
        "partials/chat_pane_with_menu.html",
        _build_dialog_context(
            container,
            db,
            user.user_id,
            _menu_views(container, db, user.user_id),
            record,
        ),
    )


@router.get("/chat/dialogs/{dialog_id}")
async def dialog_pane(
    dialog_id: str,
    request: Request,
    user: CurrentUser,
    db: OptionalDbSession,
) -> Response:
    """Возвращает панель чата выбранного диалога и обновлённое меню."""
    container = _container(request)

    record = _get_owned_dialog(container, db, dialog_id, user.user_id)

    return _render(
        request,
        "partials/chat_pane_with_menu.html",
        _build_dialog_context(
            container,
            db,
            user.user_id,
            _menu_views(container, db, user.user_id),
            record,
        ),
    )


@router.post("/chat/dialogs/{dialog_id}/messages")
async def send_message(
    dialog_id: str,
    request: Request,
    message: Annotated[str, Form()],
    user: CurrentUser,
    factory: OptionalDbFactory,
) -> Response:
    """
    Проводит ход диалога и отдаёт HTML-поток для htmx.

    Ход выполняет DialogService в коротких транзакциях фабрики: соединение
    не удерживается на время работы модели. Чужой диалог даёт 403,
    несуществующий - 404. Пустое сообщение игнорируется без запуска агента.
    """
    container = _container(request)

    with transaction(factory) as db:
        _ = _get_owned_dialog(container, db, dialog_id, user.user_id)

    text = message.strip()
    if not text:
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    return StreamingResponse(
        stream_chat_turn(container, factory, dialog_id, user.user_id, text),
        media_type="text/html; charset=utf-8",
    )


@router.post("/chat/dialogs/{dialog_id}/confirm-task")
async def confirm_task(
    dialog_id: str,
    request: Request,
    user: CurrentUser,
    factory: OptionalDbFactory,
) -> Response:
    """Подтверждает постановку задачи и автоматически запускает ход конфигурации."""
    container = _container(request)

    with transaction(factory) as db:
        _ = _get_owned_dialog(container, db, dialog_id, user.user_id)

    try:
        _ = await container.dialog_service.confirm_task(
            factory, dialog_id, user.user_id
        )
    except DialogError as dialog_error:
        with transaction(factory) as db:
            record = _get_owned_dialog(container, db, dialog_id, user.user_id)
            context = _build_dialog_context(
                container,
                db,
                user.user_id,
                _menu_views(container, db, user.user_id),
                record,
            )

        context["error"] = str(dialog_error)

        return _render(request, "partials/chat_pane_with_menu.html", context)

    return StreamingResponse(
        stream_chat_turn(
            container, factory, dialog_id, user.user_id, _CONTINUE_CONFIGURATION_MESSAGE
        ),
        media_type="text/html; charset=utf-8",
    )


@router.post("/chat/dialogs/{dialog_id}/launch-training")
def launch_training(
    dialog_id: str,
    request: Request,
    user: CurrentUser,
    db: OptionalDbSession,
) -> Response:
    """Запускает обучение по подтверждённой конфигурации."""
    container = _container(request)

    _ = _get_owned_dialog(container, db, dialog_id, user.user_id)

    error: str | None = None
    try:
        record = container.dialog_service.launch_training(db, dialog_id, user.user_id)
    except DialogError as dialog_error:
        error = str(dialog_error)
        record = _get_owned_dialog(container, db, dialog_id, user.user_id)

    context = _build_dialog_context(
        container,
        db,
        user.user_id,
        _menu_views(container, db, user.user_id),
        record,
    )
    context["error"] = error

    return _render(request, "partials/chat_pane_with_menu.html", context)


@router.get("/chat/dialogs/{dialog_id}/training", response_class=HTMLResponse)
def training_card(
    dialog_id: str, request: Request, user: CurrentUser, db: OptionalDbSession
) -> Response:
    """Обновляет только карточку задания владельца диалога."""
    record = _get_owned_dialog(_container(request), db, dialog_id, user.user_id)
    context = _training_context(db, user.user_id, record)
    if not context:
        raise HTTPException(404, "Задание не найдено")
    return _render(request, "partials/training.html", context)


def _training_context(
    db: Session | None, user_id: int, record: DialogRecord
) -> dict[str, Any]:
    """Восстанавливает состояние обучения и опубликованные метрики из БД."""
    if db is None or record.status != "training":
        return {}
    job = training.dialog_job(db, user_id, record.dialog_id)
    if job is None:
        return {}
    context: dict[str, Any] = {"dialog_id": record.dialog_id, "job": job}
    if job.status == "completed":
        model, metrics, _ = training.get_results(db, user_id, job.id)
        context.update(model_name=model.name, model_id=model.id, metrics=metrics)
    return context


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


async def _register_upload(
    request: Request,
    user_id: int,
    file: UploadFile,
) -> tuple[str | None, str | None]:
    """
    Публикует загруженный файл; возвращает пару (датасет, текст ошибки).

    В режиме PostgreSQL файл сохраняется на общем томе. До открытия диалога
    сервер ожидает публикации профиля в отдельном потоке. В локальном режиме
    датасет регистрируется в памяти.
    """
    container = _container(request)
    database = container.database

    if database is None:
        return await _register_upload_locally(request, user_id, file)

    try:
        # сохранение файла и запись в БД блокируют: уводим из цикла событий
        dataset_id, job = await asyncio.to_thread(
            save_upload,
            database.factory,
            database.storage_root,
            user_id,
            file.filename,
            file.file,
        )
    except InvalidUpload:
        return None, _UPLOAD_READ_ERROR
    except OSError:
        return None, _UPLOAD_SAVE_ERROR

    if database.enqueue_profile is not None:
        if job is None:
            return None, _UPLOAD_ZIP_ERROR

        await asyncio.to_thread(
            submit_profile, database.factory, database.enqueue_profile, job
        )

    return dataset_id, None


async def _register_upload_locally(
    request: Request, user_id: int, file: UploadFile
) -> tuple[str | None, str | None]:
    """Локальный режим: сохраняет файл и регистрирует датасет с профилем."""
    container = _container(request)

    filename = file.filename or ""
    dataset_id = get_dataset_id_from_filename(filename)

    if container.datasets.get(None, dataset_id, user_id) is not None:
        return dataset_id, None

    try:
        path = await _save_upload(request, user_id, file)
        _ = register_raw_dataset(
            container.datasets,
            path,
            owner_id=user_id,
            dataset_id=dataset_id,
        )
    except ValueError:
        return None, _UPLOAD_READ_ERROR

    return dataset_id, None


def _build_dialog_context(
    container: AppContainer,
    db: Session | None,
    user_id: int,
    dialogs: list[DialogView],
    record: DialogRecord,
) -> dict[str, Any]:
    """Собирает контекст панели чата и меню диалогов владельца."""
    history = container.messages.load_history(db, user_id, record.dialog_id)

    return {
        "dialogs": dialogs,
        "dialog_id": record.dialog_id,
        "dialog_view": next(view for view in dialogs if view.id == record.dialog_id),
        "chat": build_chat_view(history),
        **_training_context(db, user_id, record),
        "confirmation": _build_confirmation_for(record, history),
        "config_panel": _build_config_panel_for(record, history),
        "error": None,
    }


def _menu_views(
    container: AppContainer, db: Session | None, user_id: int
) -> list[DialogView]:
    """Пункты меню диалогов владельца."""
    return build_dialog_views(container.dialogs.list_for_user(db, user_id))


def _build_confirmation_for(
    record: DialogRecord,
    history: list[AnyMessage],
) -> ConfirmationView | None:
    """Блок подтверждения для диалога в фазе ожидания; иначе None."""
    if record.status != "awaiting_confirmation":
        return None

    task = extract_task_definition(history)

    return build_confirmation_view(task) if task is not None else None


def _build_config_panel_for(
    record: DialogRecord,
    history: list[AnyMessage],
) -> ConfigView | None:
    """Панель конфигурации для диалога в фазе готовности к запуску; иначе None."""
    if record.status != "config_ready":
        return None

    payload = extract_worker_payload(history)

    return build_config_view(payload) if payload is not None else None


async def _save_upload(request: Request, user_id: int, file: UploadFile) -> Path:
    """
    Сохраняет загруженный файл в каталоге загрузок; возвращает путь.

    Только локальный режим: путь нужен позже для подготовки train; имя
    составлено из пользователя и датасета, поэтому повторные загрузки
    не затирают чужие файлы.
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


def _get_owned_dialog(
    container: AppContainer,
    db: Session | None,
    dialog_id: str,
    user_id: int,
) -> DialogRecord:
    """Возвращает диалог владельца; чужой диалог отличим от отсутствующего."""
    try:
        return container.dialog_service.get_dialog(db, dialog_id, user_id)
    except UnknownDialogError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Диалог не найден",
        ) from None
    except DialogOwnershipError:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Диалог принадлежит другому пользователю",
        ) from None


def _get_selected_dialog_id(request: Request, dialogs: list[DialogView]) -> str | None:
    """Выбирает диалог из параметра запроса или последний созданный."""
    ids = [view.id for view in dialogs]
    requested = request.query_params.get("dialog")

    if requested in ids:
        return requested

    return ids[-1] if ids else None


def _authenticate(request: Request, username: str, password: str) -> int | None:
    """Возвращает номер пользователя или None при неверных учётных данных."""
    container = _container(request)
    database = container.database

    if database is not None:
        with database.factory() as db:
            user = get_user_by_login(db, username)

            if user is None or not verify_password(password, user.password_hash):
                return None

            return user.id

    settings = container.settings

    if not _credentials_valid(username, password, settings):
        return None

    # Локальный режим без Metadata DB: владелец данных берётся из настроек.
    return settings.dataset_owner_id


def _credentials_valid(username: str, password: str, settings: Settings) -> bool:
    """Сверяет учётные данные с настройками сервиса."""
    if settings.auth_username is None or settings.auth_password is None:
        return False

    return username == settings.auth_username and compare_digest(
        password,
        settings.auth_password.get_secret_value(),
    )
