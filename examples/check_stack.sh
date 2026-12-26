#!/usr/bin/env bash
# Проверяем уже запущенный стек без изменения БД и пользовательских файлов.
set -euo pipefail
cd "$(dirname "$0")/.."
compose=(docker compose -f compose.yaml)
"${compose[@]}" exec -T server python - <<'PY'
import json
from urllib.error import HTTPError
from urllib.request import urlopen

from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from automl_db.session import make_engine
from server.celery_client import create_celery_client

url = "http://127.0.0.1:8000"
with urlopen(url + "/healthz", timeout=5) as response:
    assert json.load(response) == {"status": "ok"}
with urlopen(url + "/docs", timeout=5) as response:
    assert response.status == 200
try:
    urlopen(url + "/models", timeout=5)
except HTTPError as exc:
    if exc.code != 401:
        raise
else:
    raise RuntimeError("GET /models доступен без JWT")
print("OK: /healthz 200, /docs 200, /models 401")

heads = set(ScriptDirectory.from_config(Config("alembic.ini")).get_heads())
with make_engine().connect() as db:
    current = set(MigrationContext.configure(db).get_current_heads())
assert current and current == heads, (current, heads)
print("OK: PostgreSQL, Alembic", sorted(current))

expected = {"training": {"automl.training"}, "prediction": {"automl.prediction"}}
with create_celery_client() as client:
    assert client.backend.client.ping()
    for attempt in range(4):
        queues = client.control.inspect(timeout=4).active_queues() or {}
        actual = {
            node.partition("@")[0]: {q["name"] for q in subscriptions}
            for node, subscriptions in queues.items()
        }
        if len(queues) == 2 and actual == expected:
            break
    else:
        raise RuntimeError(f"Проверьте подписки Celery: {actual}")
print("OK: Redis, Celery", actual)
PY

probe=$("${compose[@]}" exec -T server mktemp /data/.check-stack.XXXXXXXXXX)
[[ "$probe" =~ ^/data/\.check-stack\.[a-zA-Z0-9]{10}$ ]]
trap '"${compose[@]}" exec -T server rm -f -- "$probe"' EXIT
for service in training prediction; do
    "${compose[@]}" exec -T "$service" sh -ec 'test -f "$1"; echo "$2" >> "$1"' sh "$probe" "$service"
done
result=$("${compose[@]}" exec -T server cat "$probe")
[[ "$result" == $'training\nprediction' ]]
echo "OK: общий том /data доступен серверу и обоим worker"
