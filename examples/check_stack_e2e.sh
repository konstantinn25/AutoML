#!/usr/bin/env bash
# Тестовый проект имеет собственные БД, сеть, очереди, секреты и тома.
set -euo pipefail
cd "$(dirname "$0")/.."
docker image inspect automl-server:local automl-worker:local >/dev/null
project="automl-e2e-$(openssl rand -hex 12)"
[[ "$project" =~ ^automl-e2e-[0-9a-f]{24}$ ]] || exit 1
tmp=$(mktemp -d)
trap 'rm -f "$tmp/test.yaml" "$tmp/empty.env"; rmdir "$tmp"' EXIT
touch "$tmp/empty.env"
cat > "$tmp/test.yaml" <<'YAML'
x-test-url: &test-url "postgresql+psycopg://automl:${POSTGRES_PASSWORD}@db:5432/automl_test"
services:
  db:
    environment:
      POSTGRES_DB: automl_test
    healthcheck:
      test: ["CMD", "pg_isready", "-h", "127.0.0.1", "-U", "automl", "-d", "automl_test"]
  migrate:
    environment:
      AUTOML_DATABASE_URL: *test-url
  server:
    ports: !reset []
    environment:
      AUTOML_DATABASE_URL: *test-url
  training:
    environment:
      AUTOML_DATABASE_URL: *test-url
  prediction:
    environment:
      AUTOML_DATABASE_URL: *test-url
YAML

POSTGRES_PASSWORD=$(openssl rand -hex 32)
AUTOML_JWT_SECRET=$(openssl rand -hex 32)
AUTOML_REDIS_PASSWORD=$(openssl rand -hex 32)
export AUTOML_AUTH_USERNAME=stack_demo
AUTOML_AUTH_PASSWORD=$(openssl rand -hex 24)
export AUTOML_AUTH_PASSWORD
export POSTGRES_PASSWORD AUTOML_JWT_SECRET AUTOML_REDIS_PASSWORD
unset AUTOML_LLM_API_KEY AUTOML_LLM_MODEL AUTOML_LLM_BASE_URL AUTOML_API_PORT
compose=(docker compose --env-file "$tmp/empty.env" -p "$project" -f compose.yaml -f "$tmp/test.yaml")
"${compose[@]}" config --quiet
echo "Тестовый проект: $project"

cleanup() {
    local status=$?
    trap - EXIT
    if (( status != 0 )); then
        "${compose[@]}" ps -a || true
    fi
    if ! "${compose[@]}" down --volumes; then
        echo "Не удалось удалить тестовый стек $project" >&2
        status=1
    fi
    rm -f "$tmp/test.yaml" "$tmp/empty.env"
    rmdir "$tmp"
    exit "$status"
}
trap cleanup EXIT

"${compose[@]}" up -d --no-build --wait --wait-timeout 180
ids=$("${compose[@]}" exec -T training python - seed < examples/prepare_training_case.py)
if [[ ! "$ids" =~ ^[0-9]+\ [0-9]+\ [0-9]+$ ]]; then
    echo "Не удалось получить номера тестовых пользователей и конфигурации" >&2
    exit 1
fi
read -r owner config other <<< "$ids"
"${compose[@]}" exec -T server python - start "$owner" "$config" "$other" < examples/training_http_case.py

# Здесь сохраняем тома. Их удаляет только cleanup тестового проекта.
"${compose[@]}" down
"${compose[@]}" up -d --no-build --wait --wait-timeout 180
"${compose[@]}" exec -T server python - restart "$owner" "$config" "$other" < examples/training_http_case.py
