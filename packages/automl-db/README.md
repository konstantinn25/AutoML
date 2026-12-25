# automl-db

[Схема PostgreSQL](../../architecture/static/containers/AutoML_tables.md)

## Локальный запуск

Команды выполняются из корня проекта. Требуются Python 3.12+, uv и Docker Compose.

Настройки подключения находятся в корневом `.env`. В обоих URL используется тот же пароль, что и в `POSTGRES_PASSWORD`. Для примера ниже подходит пароль из шестнадцатеричных цифр.

```dotenv
POSTGRES_PASSWORD=<пароль>
AUTOML_DATABASE_URL=postgresql+psycopg://automl:<пароль>@127.0.0.1:5432/automl
AUTOML_TEST_DATABASE_URL=postgresql+psycopg://automl:<пароль>@127.0.0.1:5432/automl_test
```

```shell
uv sync --locked --all-packages
docker compose -f compose.db.yaml up -d --wait db
```

При первом запуске контейнер создаёт базу `automl`. Для уже работающего PostgreSQL достаточно указать адреса баз в `.env` и пропустить команды Docker.

## Миграции

```shell
uv run --locked --all-packages alembic upgrade head
uv run --locked --all-packages alembic current
uv run --locked --all-packages alembic check
```

## Тесты

Интеграционные тесты используют отдельную базу с суффиксом `_test`. Пользователю БД нужны права на создание временных схем. В локальном контейнере тестовая база создаётся один раз.

```shell
docker compose -f compose.db.yaml exec -T db createdb -U automl automl_test
```

Первая команда запускает обычные тесты, вторая - интеграционные.

```shell
uv run --locked --all-packages pytest packages services -q
uv run --locked --all-packages pytest -m integration packages services -q
```
