"""Сквозная проверка API обучения с настоящими PostgreSQL, Redis и worker."""

import argparse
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

import httpx
import jwt
import uvicorn
from automl_core.training_queue import PREDICTION_TASK
from check_async_training import isolated_worker, queue_client
from check_training import isolated_db
from fastapi import FastAPI
from prepare_training_case import prepare
from pydantic import SecretStr
from server.api import forward
from server.api import training as routes
from server.api.database import StorageSettings
from server.main import create_app
from server.settings import Settings
from training_http_case import check, check_forward, check_history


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


def main() -> None:
    """Проверяет API во временном окружении без изменения обычной очереди."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--forward", action="store_true", help="Проверить прогноз и его историю"
    )
    args = parser.parse_args()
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
                timeout=45,
                headers={"Authorization": f"Bearer {token}"},
            ) as client,
        ):
            model_id = check(client, cid)
            if args.forward:
                with (
                    isolated_worker(factory, root) as prediction_queue,
                    patch.object(
                        forward,
                        "create_celery_client",
                        new=lambda: queue_client(prediction_queue, PREDICTION_TASK),
                    ),
                ):
                    check_forward(client, model_id)
                    check_history(client, model_id)


if __name__ == "__main__":
    main()
