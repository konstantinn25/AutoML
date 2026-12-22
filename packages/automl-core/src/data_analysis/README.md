# Анализ датасета

Пакет `data_analysis` предназначен для анализа структуры табличных данных, поиска проблемных признаков и потенциальных утечек. Зависимости: Python 3.13, Pandas, NumPy, Pydantic 2. Версии библиотек определяются общим окружением проекта.

## Интеграция

Пакет расположен в `packages/automl-core/src/data_analysis` и доступен обоим сервисам через UV Workspace. Внутренние импорты относительные. Пакет не зависит от LangGraph, Celery и PostgreSQL. Хранение результатов и управление состоянием выполняются сервисом.

| Модуль | Функции |
| --- | --- |
| `dataset_analysis.py` | `profile_dataset`, `get_class_balance`, `prepare_class_balance` |
| `data_quality.py` | `detect_problematic_features`, `check_leakage` |
| `dataset_tools.py` | `get_missingness_pattern`, `get_column_statistics`, `detect_outliers`, `get_correlations`, `profile_for_agent`, `class_balance_for_agent`, `build_configuration_profile` |
| `archive_io.py` | `iter_csv_chunks`, `scan_csv_structure`, `profile_csv_sample`, `scan_csv_class_balance` |
| `dataset_profile.py` | Модели результата анализа |
| `profile_statistics.py`, `analysis_utils.py` | Вспомогательные вычисления |

## Порядок вызовов

```python
from data_analysis.dataset_analysis import profile_dataset, prepare_class_balance
from data_analysis.data_quality import detect_problematic_features, check_leakage
from data_analysis.dataset_tools import (
    profile_for_agent,
    class_balance_for_agent,
    build_configuration_profile,
)

# После загрузки: схема и кандидаты в роли столбцов.
structure = profile_dataset(df, scope="structure")
local_schema = profile_for_agent(structure)  # Только локальное представление.

# После согласования таргета и выделения независимой тестовой выборки.
# train_df содержит только обучающие данные.
train = profile_dataset(train_df, scope="train")
quality = detect_problematic_features(train, target="target")
balance = prepare_class_balance(train, train_df, "target")
leaks = check_leakage(train_df, "target", problem_type="binary")

# Полное локальное представление и безопасное представление баланса.
local_profile = profile_for_agent(train)
agent_balance = class_balance_for_agent(balance, approved_labels=[0, 1])

# После согласования исключаемых признаков и положительного класса.
config_profile = build_configuration_profile(
    train,
    label="target",
    problem_type="binary",
    balance=balance,
    positive_class=1,
    issues=leaks,
)
# config_profile передаётся в существующий build_base_config.
```

Для регрессии `balance` и `positive_class` не передаются. `approved_exclusions` принимает согласованные исключения; статистические сигналы не являются основанием для автоматического удаления признаков. В `check_leakage` параметр `feature_availability` позволяет передать сведения о доступности признаков на момент прогноза (`True`, `False`, `None`).

Профилирование и подготовку полного баланса выполнять вне цикла инструментов LangGraph; результаты сохранять для повторного использования. `get_missingness_pattern(profile, for_agent=True)`, `get_column_statistics` и `detect_outliers` читают сохранённый профиль train. `get_correlations` и `check_leakage` требуют обучающую таблицу; вычисления следует выполнять вне цикла или по отдельному запросу с сохранением результата. Независимая тестовая выборка не используется при настройке модели. При изменении данных профиль пересчитывается.

`profile_for_agent` сохраняется как полный локальный адаптер; напрямую в LLM его не передавать. Сервер использует `automl_core.facts.dataset_summary` и ограниченные страницы из `automl_core.tool_results`. Не передавать полный `model_dump()` или исходные строки. Имена столбцов и разрешённые метки проверяются сервисом. Параметр `include_values=True` предназначен для доверенного локального кода.

## Большие архивы

```python
from data_analysis.archive_io import scan_csv_structure, profile_csv_sample

structure = scan_csv_structure("train.zip", member="train.csv", chunksize=20_000)
profile = profile_csv_sample("train.zip", member="train.csv", sample_rows=20_000)
```

Потоковый загрузчик поддерживает CSV, ZIP с CSV, GZ, BZ2 и XZ. Для неоднозначной схемы указывать `dtype`, `sep` и `encoding`. Для ZIP с несколькими CSV необходимо указать `member`. Многотомные ZIP, 7z и XLSX требуют внешнего загрузчика. Выборочный профиль предназначен для предварительной диагностики, не для окончательной конфигурации. Полный точный анализ всех характеристик требует DataFrame в памяти. Объединение таблиц, построение таргета и разбиение выполняются сервисом.

По умолчанию корреляции и совместные пропуски рассчитываются на срезе до 4096 строк; полный режим доступен через `max_rows=None` и `missingness_max_rows=None` соответственно. Проверка сумм признаков ограничена 20 кандидатами; `max_pair_columns=None` снимает ограничение. На широких таблицах полный перебор пар ресурсоёмок. Предметные утечки требуют контекста задачи; отсутствие предупреждений не гарантирует отсутствия утечек.
