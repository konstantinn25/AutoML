# automl-db

[Схема PostgreSQL](../../architecture/static/containers/AutoML_tables.md)

## Локальный запуск

Команды выполняются из корня проекта. Требуются Python 3.12+, uv и Docker Compose.

Настройки подключения находятся в корневом `.env`. В обоих URL используется тот же пароль, что и в `POSTGRES_PASSWORD`. Для примера ниже подходит пароль из шестнадцатеричных цифр.

```dotenv
AUTOML_DB_PORT=5433
POSTGRES_PASSWORD=<пароль>
AUTOML_DATABASE_URL=postgresql+psycopg://automl:<пароль>@127.0.0.1:5433/automl
AUTOML_TEST_DATABASE_URL=postgresql+psycopg://automl:<пароль>@127.0.0.1:5433/automl_test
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

## Подготовка выборок на примерах

Используй логин владельца и ID уже зарегистрированного датасета с готовым профилем. Команда создаёт разбиение в БД и сохраняет файлы в общем томе.

```powershell
uv run --locked --all-packages python -m examples.split_examples SD-04 "<login>" "<dataset_id>"
```

Поддерживаются SD-04, AH-02, DIA-01 и OL-01. Правила этих четырёх сценариев находятся в примере. Для OL-01 сначала подготовьте одну таблицу из исходного ZIP. Существующий CSV не перезаписывается.

```powershell
uv run --locked --all-packages python -m examples.olist archive.zip orders.csv
```

Загрузите orders.csv как обычный CSV и дождитесь профилирования. Для команды ниже укажите ID новой загрузки.

```powershell
uv run --locked --all-packages python -m examples.split_examples OL-01 "<login>" "<dataset_id>"
```

Пример отдельно сообщает, сколько заказов исключено до разбиения. Worker считает строки уже подготовленного CSV. Для общего числа исключений сложите оба значения. Ранее созданные задания с source=olist нужно создать заново для CSV. Сохранённые файлы выборок не меняются.

Для запуска mypy в Windows укажи интерпретатор текущего окружения явно.

```powershell
uv run --locked --all-packages mypy --python-executable .venv\Scripts\python.exe packages services
```
