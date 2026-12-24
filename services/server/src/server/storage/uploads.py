"""Приём исходной таблицы и регистрация загрузки в PostgreSQL."""

import csv
import logging
import shutil
import zlib
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import IO
from zipfile import BadZipFile, ZipFile

from automl_db import datasets
from automl_db.schemas import ProfileJob
from sqlalchemy.orm import Session, sessionmaker


class InvalidUpload(ValueError):
    """Файл нельзя использовать как исходную таблицу."""


def upload_name(filename: str | None) -> str:
    """Оставляет только имя для отображения. Путь назначает сервер."""
    name = (filename or "").replace("\\", "/").rsplit("/", 1)[-1].strip()
    if not name.isprintable() or Path(name).suffix.lower() not in {".csv", ".zip"}:
        raise InvalidUpload("Ожидается файл CSV или ZIP с таблицами CSV")
    return name


def check_csv(stream: IO[bytes]) -> str:
    """Проверяет начало таблицы, не читая весь датасет в память."""
    lines: list[str] = []
    remaining = 1024 * 1024
    while remaining > 0 and len(lines) < 2:
        raw = stream.readline(remaining + 1)
        if not raw or len(raw) > remaining:
            break
        remaining -= len(raw)
        if raw.strip():
            try:
                lines.append(raw.decode("utf-8-sig"))
            except UnicodeDecodeError as exc:
                raise InvalidUpload("Сохраните CSV в кодировке UTF-8") from exc
    if len(lines) != 2 or any("\x00" in line for line in lines):
        raise InvalidUpload("Нужны заголовок и строка данных в начале CSV")
    for delimiter in (",", ";", "\t"):
        try:
            header, row = csv.reader(lines, delimiter=delimiter, strict=True)
        except (csv.Error, ValueError):
            continue
        if len(header) < 2 or len(header) != len(row):
            continue
        names = [name.strip() for name in header]
        if all(names) and len(set(names)) == len(names):
            return delimiter
    raise InvalidUpload("Проверьте разделитель, имена и количество столбцов CSV")


def check_source(path: Path, member: str | None = None) -> str | None:
    """Читает CSV внутри ZIP напрямую, без извлечения файлов по их именам."""
    try:
        if path.suffix == ".csv":
            if member is not None:
                raise InvalidUpload("Поле member допустимо только для ZIP")
            with path.open("rb") as stream:
                return check_csv(stream)
        with ZipFile(path) as archive:
            members = [
                item
                for item in archive.infolist()
                if not item.is_dir() and item.filename.lower().endswith(".csv")
            ]
            if not members or len({item.filename for item in members}) != len(members):
                raise InvalidUpload("Нужен ZIP с однозначными именами CSV")
            separators: dict[str, str] = {}
            for item in members:
                with archive.open(item) as stream_in_zip:
                    separators[item.filename] = check_csv(stream_in_zip)
            if member is not None:
                if member not in separators:
                    raise InvalidUpload("Таблица member отсутствует в ZIP")
                return separators[member]
            if len(separators) == 1:
                return next(iter(separators.values()))
            return None
    except (BadZipFile, RuntimeError, EOFError, zlib.error) as exc:
        raise InvalidUpload("Не удалось прочитать ZIP с таблицами") from exc


def save_upload(
    factory: sessionmaker[Session],
    root: Path,
    owner: int,
    filename: str | None,
    stream: IO[bytes],
    *,
    member: str | None = None,
    require_selection: bool = False,
) -> tuple[str, ProfileJob | None]:
    """Проверяет временный файл до открытия транзакции и публикует его по ключу БД."""
    name = upload_name(filename)

    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=root) as directory:
        staged = Path(directory) / ("source" + Path(name).suffix.lower())

        with staged.open("wb") as target:
            shutil.copyfileobj(stream, target, length=1024 * 1024)

        sep = check_source(staged, member)

        if require_selection and sep is None:
            raise InvalidUpload("Укажите в поле member имя одного CSV внутри ZIP")

        size = staged.stat().st_size

        with factory.begin() as db:
            row = datasets.register_dataset(
                db, owner, name, size, sep=sep, member=member
            )

            dataset_id = row.id
            job = (
                ProfileJob(user_id=owner, dataset_id=dataset_id, sep=sep, member=member)
                if sep is not None
                else None
            )

            dest = (root / row.source_path).resolve()
            if not dest.is_relative_to(root):
                raise OSError("Некорректный каталог датасета")

            dest.parent.mkdir(parents=True, exist_ok=False)

            _ = staged.rename(dest)

    return dataset_id, job


def submit_profile(
    factory: sessionmaker[Session],
    send: Callable[[ProfileJob], None],
    job: ProfileJob,
) -> None:
    """Не перезаписывает результат worker при потере подтверждения отправки."""
    try:
        send(job)
    except Exception as exc:
        logging.getLogger(__name__).error(
            "Сбой при обработке задания %s (%s)", job.dataset_id, type(exc).__name__
        )
        with factory.begin() as db:
            row = datasets.get_dataset(db, job.user_id, job.dataset_id, lock=True)
            if row.profile_status == "pending":
                datasets.fail_preparation(
                    db, job.user_id, job.dataset_id, "Не удалось запустить анализ"
                )
