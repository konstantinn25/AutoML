"""Профилирование зарегистрированного исходника вне HTTP-запроса и графа агента."""

import logging
from pathlib import Path

from automl_core.facts import DatasetFacts
from automl_db import datasets
from automl_db.errors import Conflict
from automl_db.schemas import ProfileJob
from data_analysis.archive_io import profile_csv_sample
from sqlalchemy.orm import Session, sessionmaker

from worker.split_storage import resolve_key


def build_structure(path: Path, job: ProfileJob) -> DatasetFacts:
    """Выбирает одну таблицу и строит структурный профиль без фактов train."""
    structure = profile_csv_sample(
        path,
        member=job.member,
        sep=job.sep,
        encoding="utf-8-sig",
        scope="structure",
        dataset_version=job.dataset_id,
    )
    return DatasetFacts(dataset_id=job.dataset_id, structure=structure)


def run_profile_job(
    factory: sessionmaker[Session], root: Path, job: ProfileJob
) -> bool:
    """Захватывает только pending. Повторная доставка не меняет чужую работу."""
    try:
        with factory.begin() as db:
            row = datasets.start_profile(db, job.user_id, job.dataset_id)
            key, size = row.source_path, row.size_bytes
    except Conflict:
        return False

    reason = "Не удалось прочитать исходный файл"
    try:
        path = resolve_key(root, key)
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError("Исходный файл отсутствует или изменился его размер")
        reason = "Не удалось разобрать таблицу. Проверьте строки и типы столбцов"
        facts = build_structure(path, job)
        reason = "Не удалось сохранить профиль"
        with factory.begin() as db:
            datasets.publish_structure(db, job.user_id, facts)
    except Exception:
        try:
            with factory.begin() as db:
                datasets.fail_preparation(db, job.user_id, job.dataset_id, reason)
        except Exception as exc:
            logging.getLogger(__name__).error(
                "Ошибка записи статуса failed для %s (%s)",
                job.dataset_id,
                type(exc).__name__,
            )
        raise
    return True
