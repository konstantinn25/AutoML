# Обучение AutoGluon

Worker обучает модель по подтверждённой конфигурации, оценивает её на тестовой выборке и сохраняет результаты.

[HTTP API обучения и сквозная проверка](../../docs/training_api.md)

## Обработка задания

Функция [`run_training_job(factory, root, job_id)`](src/worker/training_pipeline.py) принимает фабрику сессий PostgreSQL, корневой каталог хранилища и идентификатор задания. Worker открывает собственную сессию, поэтому к моменту вызова функции транзакция создания задания должна быть зафиксирована.

Worker загружает обучающую выборку из файла Parquet. Если при разбиении данных выделена отдельная валидационная выборка, она также передаётся в AutoGluon. Тестовая выборка используется только после завершения обучения.

Файлы модели сохраняются в каталоге `models/<job_id>/predictor` относительно корня хранилища. В PostgreSQL записываются путь к модели, схема признаков, метрики и отчёт.

После успешной публикации функция возвращает идентификатор модели. Если задание уже выполняется или завершено, повторный вызов возвращает `None`.

## Асинхронное обучение

При запросе на обучение сервер вызывает `enqueue_training()`. После фиксации нового задания в PostgreSQL сервер отправляет в очередь `automl.training` задачу `automl.train`. Единственный аргумент задачи - `job_id`. В Redis база 0 используется для очереди, база 1 - для временных результатов Celery.

Повторный запрос с тем же ключом и той же конфигурацией возвращает существующее задание. Если подтверждение отправки потеряно, исключение `DispatchUncertain` содержит идентификаторы задания и попытки отправки.

Функция `redispatch_training()` допускает повторную отправку только для задания в статусе `pending`. При этом должны совпадать владелец и идентификатор последней попытки. Даже если в очередь попадут две копии сообщения, только один worker сможет перевести задание из `pending` в `running`.

## Локальный запуск

Настройки подключения находятся в корневом файле `.env`. Сервер и worker используют одну базу PostgreSQL и общий каталог с выборками и моделями.

| Переменная | Назначение |
| --- | --- |
| `AUTOML_DATABASE_URL` | Адрес основной базы PostgreSQL |
| `AUTOML_STORAGE_ROOT` | Корневой каталог хранилища |
| `AUTOML_REDIS_PASSWORD` | Пароль Redis |
| `AUTOML_REDIS_HOST` | Адрес Redis, по умолчанию `127.0.0.1` |
| `AUTOML_REDIS_PORT` | Порт Redis, по умолчанию `6379` |

Пример запуска PostgreSQL, Redis и одного процесса worker из корня проекта

```bash
docker compose -f compose.db.yaml -f compose.redis.yaml up -d --wait db redis
uv run --locked --all-packages celery -A worker.celery_app:app worker --pool=solo --concurrency=1 -Q automl.training --loglevel=INFO
```

## Проверка на реальных данных

Для проверки необходимо подготовить [тестовую базу](../../packages/automl-db/README.md) и указать в `.env` переменную `AUTOML_TEST_DATABASE_URL` для подключения к локальной базе `automl_test` на порту 5433. Для каждого запуска [скрипт проверки](../../examples/check_training.py) создаёт отдельную схему PostgreSQL и удаляет её при выходе.

В таблице указаны пути к архивам относительно каталога `docs/Datasets/`. Скрипт читает данные непосредственно из ZIP-архивов.

| Сценарий | Архив | Основная метрика |
| --- | --- | --- |
| ah01 | `ames_housing/house-prices-advanced-regression-techniques.zip` | MAE |
| sd04 | `student_dropout/predict+students+dropout+and+academic+success.zip` | F1 macro |
| bm04 | `bank_marketing/bank+marketing.zip` | ROC AUC |

Пример запуска из корня проекта для сценария `ah01` с двумя ядрами CPU и ограничением времени обучения в 600 секунд

```bash
uv sync --locked --all-packages
uv run --locked --all-packages python examples/check_training.py ah01 --cpus 2 --time-limit 600
```

Скрипт проверяет, что повторный вызов для того же задания не запускает обучение заново. Затем он загружает сохранённую модель и сравнивает метрики из PostgreSQL с результатами расчёта в scikit-learn на тех же строках тестовой выборки.

Результаты проверки записываются в `agents/checks/<сценарий>/<идентификатор>/result.json`. При успешном завершении скрипт выводит путь к этому файлу. В каталоге запуска также остаются выборки и модель. Исходные архивы и результаты запусков в Git не включаются.

### Проверка через Celery

Для [асинхронной проверки](../../examples/check_async_training.py) дополнительно требуется Redis. Скрипт запускает временный worker с отдельной очередью и завершает его после проверки.

Без параметров скрипт обучает модель на синтетических данных. Флаг `--recover` имитирует таймаут первой отправки и позволяет проверить повторную публикацию. Параметр `--case` задаёт один из трёх сценариев на реальных данных.

```bash
uv run --locked --all-packages python examples/check_async_training.py
uv run --locked --all-packages python examples/check_async_training.py --recover
uv run --locked --all-packages python examples/check_async_training.py --case ah01 --cpus 2 --time-limit 600
```

При успешном запуске на реальных данных в `result.json` сохраняются способ выполнения (`execution: celery`), идентификатор задачи (`celery_task_id`) и статус задания (`status: completed`).

## Предсказания

Очередь `automl.prediction` обслуживает отдельный процесс Celery. Благодаря этому запросы на предсказание не ждут завершения обучения в очереди `automl.training`. Оба процесса используют общие настройки PostgreSQL и Redis и один каталог `AUTOML_STORAGE_ROOT` с доверенными моделями.

```bash
uv run --locked --all-packages celery -A worker.celery_app:app worker \
    --pool=solo --concurrency=1 -Q automl.prediction \
    --hostname='prediction@%h' --loglevel=INFO
```

В журнале запуска отображаются очередь `automl.prediction`, задача `automl.predict` и сообщение `ready`. Список активных очередей доступен через Celery.

```bash
uv run --locked --all-packages celery -A worker.celery_app:app inspect active_queues --timeout=5
```

Worker проверяет доступ к модели и восстанавливает порядок и типы признаков. Сервер сохраняет успешный прогноз в истории пользователя.

Скрипт `examples/check_prediction_queue.py` сравнивает ответ временного worker с прямым вызовом модели. [Сквозная проверка API](../../docs/prediction_api.md) также охватывает чтение и очистку истории.
