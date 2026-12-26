"""Проверка асинхронного обучения на синтетических и реальных данных в automl_test."""

import argparse
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

import pandas as pd
import sqlalchemy as sa
from automl_core.facts import DatasetFacts
from automl_core.training_queue import TRAINING_TASK
from automl_core.training_request import TrainingRequest
from automl_db import chats, configurations, datasets, training
from automl_db.models import TrainingJob
from automl_db.schemas import JobReceipt, SplitSpec
from celery import Celery
from check_training import CASES, isolated_db, run
from data_analysis.dataset_analysis import profile_dataset
from server.celery_client import create_celery_client
from server.training_dispatch import (
    DispatchUncertain,
    enqueue_training,
    redispatch_training,
)
from sqlalchemy.orm import Session, sessionmaker
from worker.split_storage import prepare_files, resolve_key


def prepare(factory: sessionmaker[Session], tmp_path: Path) -> tuple[int, int]:
    """Публикует выборки и подтверждает конфигурацию бинарной классификации."""
    with factory.begin() as db:
        user = chats.create_user(db, "ml_test", "test-hash")
    raw = pd.DataFrame(
        {
            "event_id": range(180),
            "z": [i % 9 for i in range(180)],
            "a": [i % 7 for i in range(180)],
            "target": [int((i % 9) + (i % 7) > 6) for i in range(180)],
        }
    )
    spec = SplitSpec(
        target="target",
        problem_type="binary",
        method="time",
        split_params={"test_start": 150, "val_start": 120},
    )
    with factory.begin() as db:
        source = datasets.register_dataset(
            db, user, "file.csv", len(raw.to_csv().encode())
        )
        structure = profile_dataset(raw, scope="structure", dataset_version=source.id)
        datasets.publish_structure(
            db, user, DatasetFacts(dataset_id=source.id, structure=structure)
        )
        sid = datasets.create_split(db, user, source.id, spec)
    files, facts = prepare_files(
        tmp_path,
        source.id,
        sid,
        spec,
        train=raw.iloc[:120],
        validation=raw.iloc[120:150],
        test=raw.iloc[150:],
    )
    request = TrainingRequest(
        target="target",
        task_type="binary",
        time_limit=25,
        extra_metrics=["log_loss"],
        eval_metric="accuracy",
        num_cpus=1,
        num_gpus=0,
        excluded_columns=["event_id"],
        excluded_model_types=["CAT", "XGB", "GBM", "FASTAI", "NN_TORCH", "XT", "KNN"],
    )
    with factory.begin() as db:
        datasets.publish_split(db, user, sid, files, facts)
        chat = chats.open_chat(db, user, "demo", source.id, sid)
        cid = configurations.save_draft(db, user, chat.id, request)
        configurations.confirm_configuration(db, user, cid)
    return user, cid


@contextmanager
def isolated_worker(factory: sessionmaker[Session], root: Path) -> Iterator[str]:
    """Запускает worker для одной временной схемы и уникальной очереди."""
    with factory() as db:
        schema = db.scalar(sa.text("select current_schema()"))
        url = db.connection().engine.url
    if url.database != "automl_test" or not re.fullmatch(
        r"check_[a-f0-9]{32}", schema or ""
    ):
        raise RuntimeError("Неверная тестовая схема")
    url = url.update_query_dict({"options": f"-csearch_path={schema}"})
    env = dict(
        os.environ,
        AUTOML_DATABASE_URL=url.render_as_string(hide_password=False),
        AUTOML_STORAGE_ROOT=str(root),
    )
    queue = f"check.{uuid4().hex}"
    command = [
        sys.executable,
        "-m",
        "celery",
        "-A",
        "worker.celery_app:app",
        "worker",
        "--pool=solo",
        "--concurrency=1",
        "--without-mingle",
        "--without-gossip",
        "--hostname",
        f"{queue}@%h",
        "-Q",
        queue,
        "--loglevel=INFO",
    ]
    process = subprocess.Popen(command, env=env)
    try:
        yield queue
    finally:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def queue_client(queue: str, task: str = TRAINING_TASK) -> Celery:
    """Направляет реальные задачи только в очередь проверки."""
    client = create_celery_client()
    client.conf.task_routes = {task: {"queue": queue}}
    client.conf.task_default_queue = queue
    if client.amqp.router.route({}, task)["queue"].name != queue:
        raise RuntimeError("Неверная очередь")
    return client


def dispatch_training(
    factory: sessionmaker[Session],
    root: Path,
    user: int,
    cid: int,
    *,
    recover: bool = False,
    timeout: int = 120,
) -> tuple[int, int, str]:
    """Отправляет подтверждённую конфигурацию в отдельную очередь и сверяет результат."""
    with isolated_worker(factory, root) as queue, queue_client(queue) as client:

        def submit() -> JobReceipt:
            return enqueue_training(
                factory,
                client,
                user_id=user,
                configuration_id=cid,
                idempotency_key="demo",
            )

        if recover:
            try:
                with patch.object(client, "send_task", side_effect=TimeoutError()):
                    submit()
            except DispatchUncertain as error:
                if not redispatch_training(
                    factory,
                    client,
                    user_id=user,
                    job_id=error.job_id,
                    expected_task_id=error.task_id,
                ):
                    raise RuntimeError("Не удалось повторить отправку") from error
                job_id = error.job_id
                print("Повторная отправка после имитации таймаута выполнена")
            else:
                raise RuntimeError("Ожидалась ошибка отправки")
        else:
            first = submit()
            if not first.created:
                raise RuntimeError("Запуск уже существовал")
            job_id = first.job_id
        second = submit()
        if second.created or job_id != second.job_id:
            raise RuntimeError("Повторный запрос создал другое задание")
        with factory() as db:
            task_id = db.scalar(
                sa.select(TrainingJob.celery_task_id).where(
                    TrainingJob.id == job_id, TrainingJob.user_id == user
                )
            )
        if not task_id:
            raise RuntimeError("Нет ID задачи Celery")
        result = client.AsyncResult(task_id)
        mid = result.get(timeout=timeout)
        result.forget()
        with factory() as db:
            model, metrics, job = training.get_results(db, user, job_id)
            if (
                type(mid) is not int
                or model.id != mid
                or not metrics
                or job.status != "completed"
                or len(training.list_models(db, user)) != 1
                or not resolve_key(root, model.model_path).is_dir()
            ):
                raise RuntimeError("Не удалось подтвердить результат обучения")
            print(
                f"OK: job_id={job.id}, status={job.status}, model_id={mid}, метрик={len(metrics)}, моделей=1"
            )
            return job_id, mid, task_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recover", action="store_true", help="Имитировать таймаут первой отправки"
    )
    parser.add_argument("--case", choices=CASES, help="Сценарий из docs/Datasets")
    parser.add_argument("--time-limit", type=int, default=600)
    parser.add_argument("--cpus", type=int, default=2)
    args = parser.parse_args()
    if args.case:

        def dispatch(
            factory: sessionmaker[Session], root: Path, user: int, cid: int
        ) -> tuple[int, int, str]:
            return dispatch_training(
                factory,
                root,
                user,
                cid,
                recover=args.recover,
                timeout=args.time_limit + 300,
            )

        run(args.case, args.time_limit, args.cpus, dispatch=dispatch)
    else:
        with isolated_db() as factory, TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            user, cid = prepare(factory, root)
            dispatch_training(factory, root, user, cid, recover=args.recover)
