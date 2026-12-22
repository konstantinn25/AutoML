# Интеграция анализа данных, агента и AutoGluon

Общий пакет `automl-core` входит в UV Workspace. Пакеты `data_analysis` и `automl_core` доступны в server и worker. Вычислительная часть не зависит от LangGraph; конфигуратор не зависит от AutoGluon.

## Поток данных в текущем MVP

1. Worker получает структурный профиль, а после подтверждения таргета и внешнего разбиения — полный профиль train, баланс, качество, корреляции и сигналы утечек. `DatasetFacts` сериализуется отдельно от истории диалога.
2. Server регистрирует факты под `dataset_id`. В state графа находятся сообщения, счётчик итераций и ID, но не DataFrame или профиль.
3. `profile_dataset` выдаёт сводку. `search_columns` выдаёт страницы схемы. Статистики и проверки доступны после подготовки train. Все списки имеют `total`, `offset`, `next_offset`, `items`; страница ограничена 4096 байтами UTF-8. Исходные категории не раскрываются, метки классов разрешаются отдельно.
4. Перед вызовом LLM строится ограниченная проекция истории с учётом системного промпта и схем тулов. Связанные вызовы и ответы сохраняются целиком. Старые уточнения доступны через `get_user_clarifications`, предыдущая конфигурация — через `get_previous_config`. Полная история хранится отдельно. Бюджет по умолчанию 48 000 байт, регулируется `AUTOML_AGENT_CONTEXT_BYTES`. Это не точный лимит токенов провайдера; его нужно настроить под выбранную модель.
5. `submit_config` использует `build_configuration_profile`, `build_base_config`, `build_settings` и общую проверку внутренней валидации. Полный `WorkerPayload` сохраняется как артефакт в истории сервера и не передаётся LLM; успешный вызов в проекции заменяется кратким статусом. Worker получает `config`, `settings`, ID и отпечаток train. Обучение запускается отдельно.

Без зарегистрированного датасета сохраняется прежний диалоговый режим. Он не подтверждает наличие таргета в таблице и не запускает worker. Если зарегистрирован только структурный профиль, доступны лишь структурные инструменты и уточнения; для обучения нужна подготовленная часть train с подтверждённым таргетом. `InMemoryDatasetStore.register` позволяет дополнить тот же структурный профиль фактами train. Новая версия данных требует нового ID. Хранилище в памяти — реализация MVP; PostgreSQL, Celery, полноценная загрузка и автоматическое разбиение остаются следующим этапом. API MVP не является готовым многопользовательским сервисом с авторизацией.

## Запуск

Из корня репозитория:

```bash
uv sync --locked --all-packages
uv lock --check
```

Скопировать `.env.example` в `.env`, указать модель, URL и ключ провайдера. Не сохранять ключи и данные в Git.

Подготовить **уже выделенную обучающую таблицу**. Не передавать полный датасет вместо train; независимый test при настройке не используется. Пример для отдельного CSV с заранее известным таргетом:

```bash
mkdir -p agents
uv run --package worker python -m worker.prepare_dataset --train train.csv --dataset-id demo --target Response --problem-type binary --output agents/facts.json --approved-labels-json '[0,1]'
```

Для ZIP указать `--member train.csv`; для неоднозначной схемы — `--dtype-json`, `--sep` и `--encoding`. Для исходного структурного профиля (если он уже рассчитан) передать `--structure-profile profile.json`. Без него сводка описывает только подготовленный train. `--feature-availability-json` принимает подтверждённые сведения о доступности признаков на момент предсказания. Не загружать `facts.json` в Git или LLM: файл содержит внутренний полный профиль.

В `.env` добавить:

```dotenv
AUTOML_DATASET_FACTS_PATH=agents/facts.json
AUTOML_AGENT_CONTEXT_BYTES=48000
```

CLI:

```bash
uv run --package server python -m server.cli
```

API:

```bash
uv run --package server uvicorn server.main:app
```

Первый запрос `POST /api/v1/chat`:

```json
{"session_id":"s1","dataset_id":"demo","message":"Построй модель бинарной классификации с ROC AUC"}
```

В следующих запросах тот же `session_id`, `dataset_id` можно не повторять. При успешном submit API добавит `config` с полным `WorkerPayload`. В CLI этот же объект печатается отдельно от текста агента. Передавать его worker по внутреннему контракту, не через промпт:

```python
from data_analysis.archive_io import read_csv_table
from worker.automl_backend import train_from_agent_payload, evaluate_model

train = read_csv_table("train.csv")
predictor, config, settings = train_from_agent_payload(train, payload)
# test — независимая таблица, подготовленная тем же способом.
result = evaluate_model(predictor.path, test, settings, expected_config=config)
```

Отпечаток train проверяется перед обучением. Должны совпадать содержимое, порядок строк и столбцов, типы данных. Реальное обучение требует установленных AutoGluon и его зависимостей. Не запускать его внутри `tools_node`.

## Тестирование

```bash
uv run --all-packages pytest services/server/tests packages/automl-core/tests
```

Тесты графа используют скриптованную модель, без доступа к LLM и больших датасетов. Для больших файлов доступны прежние потоковые функции анализа: `scan_csv_structure`, `profile_csv_sample`, `scan_csv_class_balance`, `iter_csv_chunks`. Полные факты train требуют памяти; `prepare_facts` позволяет изменять объём проверки корреляций, совместных пропусков и кандидатов для парных утечек. Выборочная диагностика не заменяет точную подготовку train. Корреляции, возвращаемые агентом, относятся к сохранённому top-N; произвольные новые расчёты выполняются отдельно worker. Объединение таблиц и построение производного таргета не выполняются автоматически.
