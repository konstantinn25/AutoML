"""Сквозная проверка API обучения с настоящими PostgreSQL, Redis и worker."""

import secrets
import socket
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch
from uuid import uuid4

import httpx
import jwt
import uvicorn
from check_async_training import isolated_worker, prepare, queue_client
from check_training import isolated_db
from fastapi import FastAPI
from pydantic import SecretStr
from server.api import training as routes
from server.api.database import StorageSettings
from server.main import create_app
from server.settings import Settings


@contextmanager
def serve(app: FastAPI) -> Iterator[str]:
    """Запускает сервер на случайном локальном порту до конца проверки."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning", ws="none"))
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 15
            while not server.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("Uvicorn не запустился")
                time.sleep(0.05)
            yield f"http://127.0.0.1:{sock.getsockname()[1]}"
        finally:
            server.should_exit = True
            thread.join(timeout=10)
            if thread.is_alive():
                raise RuntimeError("Uvicorn не остановился")


def check(client: httpx.Client, cid: int) -> None:
    """Запускает обучение и сопоставляет ответы четырёх маршрутов."""
    if client.get("/models").raise_for_status().json() != []:
        raise RuntimeError("В новой схеме уже есть модели")
    headers = {"Idempotency-Key": uuid4().hex}
    body = {"configuration_id": cid}
    first = client.post("/training", json=body, headers=headers)
    first.raise_for_status()
    job = first.json()["job_id"]
    path = f"/training/{job}"
    if (
        first.status_code != 202
        or not first.json()["created"]
        or first.headers["location"] != path
    ):
        raise RuntimeError("Неверный ответ на запуск")
    repeat = client.post("/training", json=body, headers=headers)
    if repeat.status_code != 200 or repeat.json() != {"job_id": job, "created": False}:
        raise RuntimeError("Повторный запрос не вернул исходное задание")
    print(f"POST /training: 202, повтор: 200, job_id={job}", flush=True)
    deadline = time.monotonic() + 120
    last = None
    while time.monotonic() < deadline:
        state = client.get(path).raise_for_status().json()
        status = state["status"]
        if state["id"] != job or state["configuration_id"] != cid:
            raise RuntimeError("Статус относится к другому запуску")
        if status != last:
            print(f"GET {path}: {status}", flush=True)
            last = status
        if status == "completed":
            break
        if status not in {"pending", "running"}:
            raise RuntimeError(state["error_message"] or "Ошибка обучения")
        time.sleep(0.25)
    else:
        raise TimeoutError("Обучение не завершилось за 120 секунд")
    data = client.get(f"{path}/results").raise_for_status().json()
    models = client.get("/models").raise_for_status().json()
    report = data["report"]
    metrics = {m["metric_name"]: m for m in data["metrics"]}
    if (
        data["job_id"] != job
        or data["configuration_id"] != cid
        or set(metrics) != {"accuracy", "log_loss"}
        or not metrics["accuracy"]["is_primary"]
        or metrics["log_loss"]["is_primary"]
        or not report["leaderboard"]
        or not report["feature_importance"]
        or report["error_analysis"]["rows"] != 30
    ):
        raise RuntimeError("Нет ожидаемых метрик или разделов отчёта")
    if (
        len(models) != 1
        or models[0]["model_id"] != data["model_id"]
        or models[0]["job_id"] != job
        or models[0]["model_name"] != data["model_name"]
        or [c["name"] for c in models[0]["feature_schema"]] != ["z", "a"]
    ):
        raise RuntimeError("Модель не соответствует отчёту или схеме входных данных")
    print(
        f"OK: 4 маршрута, job_id={job}, model_id={data['model_id']}, метрик=2, моделей=1"
    )


def main() -> None:
    """Проверяет API во временном окружении без изменения обычной очереди."""
    with isolated_db() as factory, TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        user, cid = prepare(factory, root)
        secret = secrets.token_urlsafe(48)
        token = jwt.encode(
            {"sub": str(user), "exp": datetime.now(UTC) + timedelta(minutes=5)},
            secret,
            algorithm="HS256",
        )
        with factory() as db:
            engine = db.connection().engine
        app = create_app(
            engine=engine,
            settings=Settings(llm_model=None),
            storage_settings=StorageSettings(jwt_secret=SecretStr(secret)),
        )
        with (
            isolated_worker(factory, root) as queue,
            patch.object(
                routes, "create_celery_client", new=lambda: queue_client(queue)
            ),
            serve(app) as url,
            httpx.Client(
                base_url=url,
                trust_env=False,
                timeout=15,
                headers={"Authorization": f"Bearer {token}"},
            ) as client,
        ):
            check(client, cid)


if __name__ == "__main__":
    main()
