#!/usr/bin/env bash
# Сборка и проверка двух образов без доступа к рабочим сервисам.
set -euo pipefail
cd "$(dirname "$0")/.."
docker info >/dev/null
docker build -f services/server/Dockerfile -t automl-server:local .
docker build -f services/worker/Dockerfile -t automl-worker:local .

for image in automl-server:local automl-worker:local; do
    docker run --rm -i --network none "$image" python - <<'PY'
import os
import platform
import sys
from pathlib import Path
from tempfile import TemporaryFile

assert sys.version_info[:2] == (3, 12)
assert os.getuid() == os.getgid() == 10001
assert not Path("/app/.env").exists()
with TemporaryFile(dir="/data") as file:
    file.write(b"ok")
print("OK: Python", platform.python_version(), platform.machine(), "UID", os.getuid())
PY
done

docker run --rm --network none automl-server:local alembic heads
docker run --rm -i --network none -e AUTOML_REDIS_PASSWORD=check-only automl-worker:local python - <<'PY'
from importlib.metadata import version
from importlib.util import find_spec

import lightgbm
from autogluon.tabular import TabularPredictor
from worker.celery_app import app

assert find_spec("server") is None
assert {"automl.train", "automl.predict"} <= set(app.tasks)
print("OK: AutoGluon", version("autogluon.tabular"), "LightGBM", lightgbm.__version__)
print("OK: automl.train, automl.predict")
PY

# Включаем режим БД без LLM. Для этих маршрутов подключение к БД не требуется.
id=$(docker run --detach --network none \
    -e AUTOML_JWT_SECRET="$(openssl rand -hex 32)" \
    -e AUTOML_DATABASE_URL=postgresql+psycopg://automl@127.0.0.1/automl_test \
    automl-server:local)
trap 'docker rm -f "$id" >/dev/null' EXIT
if ! docker exec -i "$id" python - <<'PY'
import json
import time
from importlib.util import find_spec
from urllib.error import URLError
from urllib.request import urlopen

assert find_spec("worker") is not None
base = "http://127.0.0.1:8000"
for attempt in range(60):
    try:
        with urlopen(base + "/health", timeout=2) as response:
            assert json.load(response) == {"status": "ok"}
        break
    except URLError:
        time.sleep(1)
else:
    raise RuntimeError("Сервер не ответил за отведённое время")
with urlopen(base + "/docs", timeout=5) as response:
    assert response.status == 200
with urlopen(base + "/openapi.json", timeout=5) as response:
    paths = json.load(response)["paths"]
    assert {"/training", "/models", "/forward", "/history", "/api/v1/token"} <= paths.keys()
print("OK: /health, /docs, /openapi.json")
PY
then
    docker logs "$id"
    exit 1
fi
