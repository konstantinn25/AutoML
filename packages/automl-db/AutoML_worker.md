# AutoML. Как подключить обучение к БД

Для Константина • Контракт 0001 • PostgreSQL 16

**Точка входа** - пакет `automl_db`. Сервер регистрирует задачу, Celery получает только `job_id`, worker читает снимок проверенных настроек и ключи Parquet через этот пакет. Один процесс использует один пул. Файлы лежат под единым `AUTOML_STORAGE_ROOT`. В БД хранятся относительные ключи.

## 1. Как проверить у себя

После установки изменений и настройки БД по `packages/automl-db/README.md` запусти из корня проекта

```shell
uv sync --locked --all-packages
uv run --locked --all-packages alembic upgrade head
uv run --locked --all-packages pytest -m integration -k real_autogluon_roundtrip packages services -q
```

Тест использует отдельную PostgreSQL БД из `AUTOML_TEST_DATABASE_URL` и временную схему. Для обучения создаются 180 синтетических строк. Потребуются CPU и временный каталог. Внешняя LLM и Redis не нужны. В конце тест заново загружает Predictor и проверяет наличие прогноза в истории. Полный пример находится в функции `test_real_autogluon_roundtrip` модуля `services/server/tests/test_metadata_db.py`.

## 2. Создать запуск на сервере

В HTTP-обработчике пользователь определяется через проверенный JWT. Для повторной отправки того же действия клиент использует прежний ключ. Повторный запуск обучения по желанию пользователя требует нового ключа.

```python
from automl_db import history, training
from automl_db.session import DatabaseSettings, make_engine, session_factory

settings = DatabaseSettings()
engine = make_engine(settings)
factory = session_factory(engine)

with factory.begin() as db:
    receipt = training.create_job(
        db, user_id, configuration_id, idempotency_key, celery_task_id=task_id
    )
```

`task_id` можно сгенерировать перед постановкой задачи или не передавать. Если `receipt.created` истинно, после выхода из транзакции отправь `receipt.job_id` в Celery. При повторном запросе верни уже существующий ID. При подтверждённом отказе брокера вызови `fail_job(db, job_id, reason, before_dispatch=True)`. При неизвестном результате передачи нужна сверка состояния. Автоматический поиск зависших задач в пакет не входит.

## 3. Забрать данные в worker

Создай engine и factory внутри процесса worker, после разветвления процессов Celery. Не передавай соединения, сессии SQLAlchemy и DataFrame через очередь. Следующие фрагменты показывают тело задачи и используют переменные из предыдущих шагов.

```python
from worker.split_storage import load_fit_frames, load_test_frame, resolve_key
from worker.automl_backend import train_from_agent_payload

with factory.begin() as db:
    claimed = training.claim_job(db, job_id)

# Если claimed равно False, нужно завершить этот обработчик без обучения.
```

Дальнейшие действия выполняются только для исполнителя, успешно захватившего запуск.

```python
with factory() as db:
    inputs = training.load_training_input(db, job_id)

root = settings.storage_root
train, validation = load_fit_frames(root, inputs)
predictor, config, output_settings = train_from_agent_payload(
    train, inputs.payload, tuning_data=validation
)
test = load_test_frame(root, inputs)
```

| Поле | Что получает worker |
| --- | --- |
| `inputs.payload` | Типизированный `WorkerPayload` из общего ядра, без посторонних полей |
| `inputs.split_id` | Точную версию подготовки |
| `inputs.spec` | Таргет, тип задачи, способ разбиения и параметры |
| `inputs.files` | Пути, размеры выборок и схему признаков |
| `inputs.has_tuning_data` | Подготовлена ли отдельная валидация |

Если validation существует, `has_tuning_data=True`, параметр `holdout_frac` запрещён. При отсутствии внешней выборки в `tuning_data` передаётся `None`. Отсутствие ожидаемого файла или изменение train - ошибка запуска. Независимый test используется после обучения.

## 4. Сохранить результат

Канонический ключ модели - `models/{job_id}/predictor` без завершающего слеша. Не удаляй составляющие ансамбля. Если обучение сразу сохраняет полный каталог по этому адресу, повторное клонирование не требуется.

```python
from automl_db.schemas import FinishedTraining, Metric
from worker.split_storage import describe_columns

key = f"models/{job_id}/predictor"
predictor.clone(str(resolve_key(root, key)))
excluded = [config["label"], *config.get("ignored_columns", [])]
features = describe_columns(train.drop(columns=excluded))

metric = Metric(
    dataset_part="test",
    metric_name=metric_name,
    metric_value=metric_value,
    is_primary=True,
)
result = FinishedTraining(
    name=predictor.model_best,
    model_path=key,
    feature_schema=features,
    metrics=[metric],
    report={"warnings": inputs.payload.model_dump().get("warnings", [])},
)
with factory.begin() as db:
    model_id = training.complete_job(db, job_id, result)
```

`metric_name` и `metric_value` берутся из оценки на test. Приводи ошибки к их исходным единицам, проверяй знак и конечность чисел. В `metrics` передай остальные рассчитанные метрики. В `report` пригодны JSON-совместимые данные сравнения кандидатов и анализа ошибок.

При сбое после успешного захвата сначала откати неудачную транзакцию, затем в новой вызови `training.fail_job(db, job_id, "Не удалось завершить обучение")`. Клиенту нельзя публиковать секреты и строки исходной таблицы. Если каталог записан, а commit не состоялся, проверь состояние запуска до уборки каталога.

## 5. Прогнозы и чтение результатов

```python
from autogluon.tabular import TabularPredictor
from automl_db.schemas import PredictionResult

with factory() as db:
    model = training.get_model(db, user_id, model_id)
    path = resolve_key(root, model.model_path)
    schema = model.feature_schema

# Сначала проверь и приведи входные признаки по schema.
loaded = TabularPredictor.load(str(path))
value = loaded.predict(frame).iloc[0]
if hasattr(value, "item"):
    value = value.item()

with factory.begin() as db:
    saved = history.record_prediction(
        db, user_id, model_id, PredictionResult(prediction=value)
    )
```

`frame` содержит одно проверенное наблюдение. Для вероятностей дополнительно передай `probabilities` как список объектов `Probability(label=..., probability=...)` для всех классов. Сохраняются результат, вероятности, модель, владелец и время. Входные признаки в историю не пишутся.

| Маршрут команды | Метод хранилища |
| --- | --- |
| `POST /training` | `training.create_job` |
| `GET /training/{id}` | `training.get_job(db, user_id, job_id)` |
| `GET /training/{id}/results` | `training.get_results(db, user_id, job_id)` возвращает модель, оценки и запуск с отчётом |
| `GET /models` | `training.list_models(db, user_id)` |
| `POST /forward` | `training.get_model` и `history.record_prediction` |

Эти пять обработчиков и диспетчеризация Celery относятся к модулю обучения. Пакет предоставляет операции БД для них. В публичные схемы ответа передавай только разрешённые поля, без внутреннего пути и технических параметров подключения. Для отсутствующего или чужого объекта используй `404`, для конфликта состояния - `409`.

## 6. При объединении веток

Сохранить `has_tuning_data` в `DatasetFacts` и `prepare_facts` в единственном экземпляре. SQL-слой использует `WorkerPayload.model_validate` и `model_dump`. Поддержаны текущий формат и переданная версия с `TrainingConfig`, `TrainingSettings` и `warnings`. В зависимостях worker должны остаться `automl-db`, `automl-core` и `pyarrow`. После объединения разных изменений pyproject.toml обновите общий `uv.lock` через `uv lock` и повторите тесты.
