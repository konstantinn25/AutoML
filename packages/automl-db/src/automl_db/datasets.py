"""Доступ к загрузкам и неизменяемым версиям подготовки."""

import re
from uuid import uuid4

from automl_core.facts import DatasetFacts
from sqlalchemy import select
from sqlalchemy.orm import Session

from .errors import Conflict, NotFound
from .models import Dataset, DatasetProfile, DatasetSplit
from .schemas import Part, SplitFiles, SplitSpec


def register_dataset(
    db: Session,
    user_id: int,
    original_name: str,
    size_bytes: int,
    *,
    dataset_id: str | None = None,
    sep: str | None = None,
    member: str | None = None,
) -> Dataset:
    """Регистрирует загрузку. Пользовательское имя не используется в ключе."""

    key = dataset_id or str(uuid4())
    ext = original_name.rsplit(".", 1)[-1].lower()
    if (
        not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", key)
        or size_bytes <= 0
        or ext not in {"csv", "zip"}
        or "." not in original_name
    ):
        raise ValueError("Нужны допустимый идентификатор и непустой CSV или ZIP")
    if sep is not None and sep not in {",", ";", "\t"}:
        raise ValueError("Недопустимый разделитель CSV")
    if member is not None and not member.strip():
        raise ValueError("Имя таблицы ZIP не может быть пустым")
    row = Dataset(
        id=key,
        user_id=user_id,
        original_name=original_name,
        size_bytes=size_bytes,
        source_path=f"datasets/{key}/original/source.{ext}",
        sep=sep,
        member=member,
    )
    db.add(row)
    db.flush()
    return row


def get_dataset(
    db: Session, user_id: int, dataset_id: str, *, lock: bool = False
) -> Dataset:
    """Находит только собственный файл."""
    query = select(Dataset).where(Dataset.user_id == user_id, Dataset.id == dataset_id)
    if lock:
        query = query.with_for_update().execution_options(populate_existing=True)
    row = db.scalar(query)
    if row is None:
        raise NotFound("Датасет не найден")
    return row


def start_profile(db: Session, user_id: int, dataset_id: str) -> Dataset:
    """Резервирует загрузку перед фоновым профилированием."""
    row = get_dataset(db, user_id, dataset_id, lock=True)
    if row.profile_status != "pending":
        raise Conflict("Задание уже взято")
    row.profile_status = "running"
    db.flush()
    return row


def publish_structure(db: Session, user_id: int, facts: DatasetFacts) -> None:
    """Сохраняет только структуру исходника."""
    row = get_dataset(db, user_id, facts.dataset_id, lock=True)
    if row.profile_status not in {"pending", "running"}:
        raise Conflict("Профиль закрыт для изменений")
    if (
        facts.train is not None
        or facts.has_tuning_data
        or facts.structure.dataset_version != row.id
    ):
        raise ValueError("Нужна структура этой загрузки без train и validation")
    db.add(DatasetProfile(dataset_id=row.id, facts=facts.model_dump(mode="json")))
    row.profile_status = "ready"
    db.flush()


def create_split(db: Session, user_id: int, dataset_id: str, spec: SplitSpec) -> int:
    """Создаёт новый ID без замены прежнего разбиения."""
    dataset = get_dataset(db, user_id, dataset_id)
    if dataset.profile_status != "ready":
        raise Conflict("Нужен готовый профиль структуры")
    row = DatasetSplit(dataset_id=dataset_id, **spec.model_dump(mode="json"))
    db.add(row)
    db.flush()
    return row.id


def get_split(
    db: Session, user_id: int, split_id: int, *, lock: bool = False
) -> DatasetSplit:
    """Проверяет доступ через родительскую загрузку."""
    query = (
        select(DatasetSplit)
        .join(Dataset)
        .where(Dataset.user_id == user_id, DatasetSplit.id == split_id)
    )
    if lock:
        query = query.with_for_update(of=DatasetSplit).execution_options(
            populate_existing=True
        )
    row = db.scalar(query)
    if row is None:
        raise NotFound("Разбиение не найдено")
    return row


def start_split(db: Session, user_id: int, split_id: int) -> DatasetSplit:
    """Захватывает одно ожидающее задание на подготовку."""
    row = get_split(db, user_id, split_id, lock=True)
    if row.status != "pending":
        raise Conflict("Разбиение уже взято")
    row.status = "running"
    db.flush()
    return row


def fail_preparation(
    db: Session,
    user_id: int,
    dataset_id: str,
    reason: str,
    *,
    split_id: int | None = None,
) -> None:
    """Завершает неудачную подготовку без публикации файлов."""
    if not reason.strip():
        raise ValueError("Нужна причина ошибки")
    if split_id is None:
        dataset = get_dataset(db, user_id, dataset_id, lock=True)
        if dataset.profile_status not in {"pending", "running"}:
            raise Conflict("Профилирование завершено")
        dataset.profile_status = "failed"
        dataset.error_message = reason
    else:
        split = get_split(db, user_id, split_id, lock=True)
        if split.dataset_id != dataset_id:
            raise NotFound("Разбиение не найдено")
        if split.status not in {"pending", "running"}:
            raise Conflict("Подготовка завершена")
        split.status = "failed"
        split.error_message = reason
    db.flush()


def split_prefix(dataset_id: str, split_id: int) -> str:
    """Общий формат ключей для server и worker."""
    return f"datasets/{dataset_id}/splits/{split_id}"


def publish_split(
    db: Session,
    user_id: int,
    split_id: int,
    files: SplitFiles,
    facts: DatasetFacts,
    *,
    source_rows: int | None = None,
) -> None:
    """Публикует профиль train и манифест подготовленных файлов вместе."""
    row = get_split(db, user_id, split_id, lock=True)
    if row.status not in {"pending", "running"}:
        raise Conflict("Разбиение уже завершено")
    train = facts.train
    if (
        not train
        or not train.fingerprint
        or (facts.dataset_id, train.dataset_version, facts.target, facts.problem_type)
        != (row.dataset_id, row.dataset_id, row.target, row.problem_type)
    ):
        raise ValueError("Профиль не соответствует задаче")
    if train.n_rows != files.train.rows or facts.has_tuning_data != (
        files.validation is not None
    ):
        raise ValueError("Размер train или наличие validation не совпадает с профилем")
    if [(c.name, c.dtype) for c in files.columns] != [
        (k, v.dtype) for k, v in train.columns.items()
    ]:
        raise ValueError("Не совпадают порядок колонок или их типы")
    prefix = split_prefix(row.dataset_id, split_id)
    for name, part in (
        ("train", files.train),
        ("test", files.test),
        ("validation", files.validation),
    ):
        if part and part.path != f"{prefix}/{name}.parquet":
            raise ValueError("Ключ файла не соответствует разбиению")
    if source_rows is not None:
        used = files.train.rows + files.test.rows
        if files.validation:
            used += files.validation.rows
        if used > source_rows:
            raise ValueError("В выборках больше строк, чем в исходнике")
        row.split_params = {
            **row.split_params,
            "source_rows": source_rows,
            "excluded_rows": source_rows - used,
        }
    row.train_path, row.train_rows = files.train.path, files.train.rows
    row.test_path, row.test_rows = files.test.path, files.test.rows
    if files.validation:
        row.validation_path, row.validation_rows = (
            files.validation.path,
            files.validation.rows,
        )
    row.train_fingerprint = train.fingerprint
    row.column_schema = [c.model_dump(mode="json") for c in files.columns]
    row.status = "ready"
    db.add(
        DatasetProfile(
            dataset_id=row.dataset_id,
            split_id=split_id,
            facts=facts.model_dump(mode="json"),
        )
    )
    db.flush()


def get_facts(
    db: Session, user_id: int, dataset_id: str, split_id: int | None = None
) -> DatasetFacts:
    """Читает конкретный снимок, исключая выбор по последней дате."""
    row = db.execute(
        select(Dataset.profile_status, DatasetSplit.status, DatasetProfile)
        .select_from(Dataset)
        .outerjoin(
            DatasetSplit,
            (DatasetSplit.dataset_id == Dataset.id) & (DatasetSplit.id == split_id),
        )
        .outerjoin(
            DatasetProfile,
            (DatasetProfile.dataset_id == Dataset.id)
            & (DatasetProfile.split_id == split_id),
        )
        .where(Dataset.user_id == user_id, Dataset.id == dataset_id)
    ).one_or_none()
    if row is None:
        raise NotFound("Датасет не найден")
    status, split_status, profile = row
    if status != "ready":
        raise Conflict("Структура не готова")
    if split_id is not None:
        if split_status is None:
            raise NotFound("Разбиение не найдено")
        if split_status != "ready":
            raise Conflict("Разбиение не готово")
    if profile is None:
        raise NotFound("Снимок не найден")
    if profile.schema_version != 1:
        raise Conflict("Неизвестная версия профиля")
    return DatasetFacts.model_validate(profile.facts)


def split_files(row: DatasetSplit) -> SplitFiles:
    """Восстанавливает типизированный манифест только для готовой версии."""
    if (
        row.status != "ready"
        or not row.train_path
        or not row.test_path
        or not row.train_rows
        or not row.test_rows
    ):
        raise Conflict("Манифест не готов")
    validation = (
        Part(path=row.validation_path, rows=row.validation_rows)
        if row.validation_path and row.validation_rows
        else None
    )
    return SplitFiles.model_validate(
        {
            "train": Part(path=row.train_path, rows=row.train_rows),
            "validation": validation,
            "test": Part(path=row.test_path, rows=row.test_rows),
            "columns": row.column_schema,
        }
    )
