"""Пользователи, диалоги и версии сообщений. Владельца передаёт слой авторизации."""

from pydantic import JsonValue
from sqlalchemy import delete, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from .datasets import get_dataset, get_facts
from .errors import Conflict, NotFound
from .models import ChatSession, Message, User

_CHAT_STATUSES = (
    "discussion",
    "awaiting_confirmation",
    "configuring",
    "config_ready",
    "training",
)


def create_user(db: Session, login: str, password_hash: str) -> int:
    """Регистрирует готовый хеш. Значение пароля здесь не обрабатывается."""
    if not login.strip() or len(login.strip()) > 128 or not password_hash.strip():
        raise ValueError("Нужны логин и хеш пароля")
    stmt = (
        insert(User)
        .values(login=login.strip(), password_hash=password_hash)
        .on_conflict_do_nothing(index_elements=[User.login])
        .returning(User.id)
    )
    value = db.scalar(stmt)
    if value is None:
        raise Conflict("Логин занят")
    return value


def get_user_by_login(db: Session, login: str) -> User | None:
    """Доступ только для внутреннего кода авторизации."""
    return db.scalar(select(User).where(User.login == login.strip()))


def get_chat(
    db: Session, user_id: int, chat_id: int, *, lock: bool = False
) -> ChatSession:
    """Получает чат текущего пользователя по внутреннему номеру."""
    stmt = select(ChatSession).where(
        ChatSession.id == chat_id, ChatSession.user_id == user_id
    )
    if lock:
        stmt = stmt.with_for_update().execution_options(populate_existing=True)
    chat = db.scalar(stmt)
    if chat is None:
        raise NotFound("Чат не найден")
    return chat


def find_chat_by_dialog_id(db: Session, dialog_id: str) -> ChatSession | None:
    """Ищет диалог по публичному ID; владельца проверяет вызывающий код."""
    if not dialog_id.strip():
        return None

    return db.scalars(
        select(ChatSession).where(ChatSession.session_id == dialog_id)
    ).first()


def find_chat_by_dataset(
    db: Session, user_id: int, dataset_id: str
) -> ChatSession | None:
    """Ищет диалог пары (пользователь, датасет); владельца подтверждает вызов."""
    return db.scalars(
        select(ChatSession)
        .where(ChatSession.user_id == user_id, ChatSession.dataset_id == dataset_id)
        .order_by(ChatSession.id)
    ).first()


def list_chats(db: Session, user_id: int) -> list[ChatSession]:
    """Возвращает диалоги пользователя в порядке создания."""
    return list(
        db.scalars(
            select(ChatSession)
            .where(ChatSession.user_id == user_id)
            .order_by(ChatSession.id)
        )
    )


def open_chat(
    db: Session,
    user_id: int,
    session_id: str,
    dataset_id: str | None = None,
    split_id: int | None = None,
    *,
    status: str = "discussion",
) -> ChatSession:
    """Открывает свой диалог, допускает первое закрепление выборок."""
    if not session_id.strip() or len(session_id) > 256:
        raise ValueError("Недопустимый ID чата")

    _ = _check_status(status)

    if dataset_id is not None:
        _ = get_dataset(db, user_id, dataset_id)

    _ = db.execute(
        insert(ChatSession)
        .values(
            user_id=user_id,
            session_id=session_id,
            dataset_id=dataset_id,
            status=status,
        )
        .on_conflict_do_nothing(
            index_elements=[ChatSession.user_id, ChatSession.session_id]
        )
    )
    chat = db.scalars(
        select(ChatSession)
        .where(ChatSession.user_id == user_id, ChatSession.session_id == session_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    ).one()
    if dataset_id is not None and dataset_id != chat.dataset_id:
        raise Conflict("Для смены датасета создайте новый чат")
    if split_id is not None and chat.split_id != split_id:
        if chat.split_id is not None or not chat.dataset_id:
            raise Conflict("Для смены разбиения создайте новый чат")
        get_facts(db, user_id, chat.dataset_id, split_id)
        chat.split_id = split_id
        chat.revision += 1
        db.flush()
    return chat


def update_chat_status(
    db: Session,
    user_id: int,
    chat_id: int,
    status: str,
    *,
    split_id: int | None = None,
) -> ChatSession:
    """Заменяет фазу сессии под блокировкой; закрепляет готовую версию выборок."""
    _ = _check_status(status)

    chat = get_chat(db, user_id, chat_id, lock=True)
    chat.status = status

    if split_id is not None and split_id != chat.split_id:
        if chat.dataset_id is None:
            raise Conflict("У диалога нет датасета для закрепления выборок")

        _ = get_facts(db, user_id, chat.dataset_id, split_id)

        chat.split_id = split_id

    db.flush()
    return chat


def load_messages(
    db: Session, user_id: int, chat_id: int
) -> list[dict[str, JsonValue]]:
    """Восстанавливает сообщения по порядковому номеру."""
    get_chat(db, user_id, chat_id)
    return list(
        db.scalars(
            select(Message.message)
            .where(Message.chat_session_id == chat_id)
            .order_by(Message.seq_no)
        )
    )


def save_messages(
    db: Session,
    user_id: int,
    chat_id: int,
    revision: int,
    messages: list[dict[str, JsonValue]],
) -> int:
    """Заменяет историю хода, не затирая параллельный ответ."""
    stmt = (
        update(ChatSession)
        .where(
            ChatSession.user_id == user_id,
            ChatSession.id == chat_id,
            ChatSession.revision == revision,
        )
        .values(revision=ChatSession.revision + 1)
        .returning(ChatSession.revision)
    )
    value = db.scalar(stmt)
    if value is None:
        get_chat(db, user_id, chat_id)
        raise Conflict("Диалог изменён параллельным запросом")
    db.execute(delete(Message).where(Message.chat_session_id == chat_id))
    db.add_all(
        Message(chat_session_id=chat_id, seq_no=i, message=m)
        for i, m in enumerate(messages, 1)
    )
    db.flush()
    return value


def _check_status(status: str) -> str:
    """Разрешает только фазы двухфазного цикла агента."""
    if status not in _CHAT_STATUSES:
        raise ValueError("Недопустимый статус сессии")

    return status
