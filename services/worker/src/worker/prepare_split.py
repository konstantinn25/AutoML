"""Подготовка выборок по зарегистрированному заданию вне транзакции БД."""

import logging
from pathlib import Path

import pandas as pd
from automl_db import datasets
from automl_db.errors import Conflict
from automl_db.schemas import SplitSpec
from automl_db.split_plan import SplitPlan
from data_analysis.archive_io import read_csv_table
from sqlalchemy.orm import Session, sessionmaker

from worker.olist import read_orders
from worker.split_storage import prepare_files, resolve_key
from worker.splitting import split_table


def read_source(path: Path, plan: SplitPlan) -> tuple[pd.DataFrame, int]:
    """Читает согласованную таблицу или строит витрину из нескольких CSV."""
    if plan.source == "olist":
        return read_orders(path)
    frame = read_csv_table(
        path,
        member=plan.member,
        sep=plan.sep,
        encoding="utf-8-sig",
        keep_default_na=plan.missing is None,
        na_values=plan.missing,
        low_memory=False,
    )
    frame.columns = frame.columns.str.strip()
    if not frame.columns.is_unique:
        raise ValueError("После удаления пробелов в заголовке совпали имена")
    for name in plan.categorical:
        frame[name] = frame[name].astype("string")
    return frame, len(frame)


def run_split_job(
    factory: sessionmaker[Session], root: Path, user_id: int, split_id: int
) -> bool:
    """Резервирует одну версию. При повторной доставке возвращает False."""
    try:
        with factory.begin() as db:
            row = datasets.start_split(db, user_id, split_id)
            dataset_id = row.dataset_id
            source = datasets.get_dataset(db, user_id, dataset_id)
            key, size = source.source_path, source.size_bytes
            spec = SplitSpec.model_validate(row)
    except Conflict:
        return False

    reason = "Не удалось прочитать исходник или план разбиения"
    try:
        plan = SplitPlan.model_validate(spec.split_params.get("plan"))
        if plan.spec() != spec:
            raise ValueError("Параметры задания не соответствуют плану")
        path = resolve_key(root, key)
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError("Проверьте размер и наличие исходника")
        frame, source_rows = read_source(path, plan)
        reason = "Проверьте таргет, признаки, группы и границы выборок"
        parts = split_table(frame, plan)
        reason = "Не удалось подготовить Parquet или профиль train"
        files, facts = prepare_files(
            root,
            dataset_id,
            split_id,
            spec,
            train=parts.train,
            validation=parts.validation,
            test=parts.test,
        )
        reason = "Не удалось опубликовать выборки в БД"
        with factory.begin() as db:
            datasets.publish_split(
                db, user_id, split_id, files, facts, source_rows=source_rows
            )
    except Exception:
        try:
            with factory.begin() as db:
                datasets.fail_preparation(
                    db, user_id, dataset_id, reason, split_id=split_id
                )
        except Exception as exc:
            logging.getLogger(__name__).error(
                "Не удалось записать failed для split_id=%s (%s)",
                split_id,
                type(exc).__name__,
            )
        raise
    return True
