"""Типизированные границы между хранилищем, сервером и worker."""

from math import isclose
from pathlib import PurePosixPath
from typing import Annotated, Literal, Self

from automl_core.facts import TaskType
from automl_core.worker_payload import WorkerPayload
from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    field_validator,
    model_validator,
)

type Scalar = str | int | float | bool
type Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
type State = Literal["pending", "running", "ready", "failed"]
type FileID = Annotated[
    str, StringConstraints(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$")
]


class Contract(BaseModel):
    """Обязательная валидация параметров, чисел и полей обмена."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, from_attributes=True)


def check_key(value: str) -> str:
    """Разрешает только канонические относительные ключи общего тома."""
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or value in ("", ".")
        or ".." in path.parts
        or path.as_posix() != value
        or any(c in value for c in ("\\", ":", "\0"))
    ):
        raise ValueError("Недопустимый ключ хранилища")
    return value


class ProfileJob(Contract):
    """Параметры чтения одной таблицы без содержимого файла и серверных путей."""

    user_id: int = Field(gt=0, description="Владелец загрузки из проверенного JWT")
    dataset_id: FileID = Field(description="Идентификатор зарегистрированной загрузки")
    sep: str = Field(pattern=r"^[,;\t]$", description="Разделитель полей CSV")
    member: str | None = Field(
        default=None, min_length=1, description="Точное имя таблицы в ZIP"
    )


class DatasetInfo(Contract):
    """Доступные владельцу метаданные исходника."""

    id: FileID = Field(description="Строковый идентификатор загрузки")
    original_name: Text = Field(description="Имя исходного файла")
    size_bytes: int = Field(gt=0, description="Размер исходника в байтах")
    profile_status: State = Field(description="Состояние профилирования")
    error_message: str | None = Field(description="Причина сбоя профилирования")
    created_at: AwareDatetime = Field(description="Время загрузки")


class SplitSpec(Contract):
    """Фиксированные условия подготовки."""

    target: Text = Field(description="Таргет в подготовленной таблице")
    problem_type: TaskType = Field(description="Тип задачи")
    method: Literal["random", "stratified", "group", "time"] = Field(
        description="Правило разбиения"
    )
    split_params: dict[str, JsonValue] = Field(
        description="Seed, доли, границы или группы"
    )


class Column(Contract):
    """Тип признака для воспроизведения схемы."""

    name: str = Field(min_length=1, description="Исходное имя столбца")
    dtype: Text = Field(description="Тип pandas")
    categories: list[Scalar] | None = Field(
        default=None, description="Значения категориального типа в исходном порядке"
    )
    ordered: bool = False


class Part(Contract):
    """Непустая часть набора данных."""

    path: Text = Field(description="Ключ Parquet относительно общего тома")
    rows: int = Field(gt=0, description="Число строк")
    _path = field_validator("path")(check_key)


class SplitFiles(Contract):
    """Манифест подготовленных частей, без самих таблиц."""

    train: Part = Field(description="Обучающая часть")
    validation: Part | None = Field(None, description="Отдельная внешняя валидация")
    test: Part = Field(description="Независимый тест")
    columns: list[Column] = Field(min_length=1, description="Порядок и типы колонок")

    @model_validator(mode="after")
    def check_parts(self) -> Self:
        """Запрещает повторный путь и дубли колонок."""
        keys = [p.path for p in (self.train, self.validation, self.test) if p]
        if len(set(keys)) != len(keys):
            raise ValueError("Части должны иметь разные ключи")
        if len({c.name for c in self.columns}) != len(self.columns):
            raise ValueError("Имена колонок повторяются")
        return self


class TrainingInput(Contract):
    """Снимок входов одного запуска. Доступен только доверенному worker."""

    job_id: int = Field(gt=0, description="Запуск обучения")
    split_id: int = Field(gt=0, description="Закреплённое разбиение")
    spec: SplitSpec = Field(description="Правила подготовки")
    files: SplitFiles = Field(description="Пути и схема")
    payload: WorkerPayload = Field(description="Проверенные настройки обучения")

    @property
    def has_tuning_data(self) -> bool:
        """Наличие внешней validation."""
        return self.files.validation is not None


class JobReceipt(Contract):
    """Результат попытки создания запуска."""

    job_id: int = Field(gt=0, description="Публичный номер запуска")
    created: bool = Field(description="Только новый запуск требует отправки в очередь")


class JobStatus(Contract):
    """Состояние для опроса клиентом."""

    id: int = Field(description="Номер запуска")
    configuration_id: int = Field(description="Подтверждённая версия настроек")
    status: Literal["pending", "running", "completed", "failed"] = Field(
        description="Состояние обучения"
    )
    error_message: str | None = Field(description="Безопасное пояснение ошибки")
    created_at: AwareDatetime = Field(description="Время регистрации")
    started_at: AwareDatetime | None = Field(description="Время начала")
    finished_at: AwareDatetime | None = Field(description="Время завершения")


class Metric(Contract):
    """Одна оценка опубликованной модели."""

    dataset_part: Literal["validation", "test"] = Field(description="Часть данных")
    metric_name: Text = Field(description="Имя метрики")
    metric_value: float = Field(description="Значение в исходных единицах")
    is_primary: bool = Field(False, description="Основная метрика")


class FinishedTraining(Contract):
    """Единый результат для атомарной публикации."""

    name: Text = Field(description="Имя лучшей модели")
    model_path: Text = Field(description="Ключ каталога Predictor")
    feature_schema: list[Column] = Field(
        min_length=1, description="Входные признаки для forward"
    )
    metrics: list[Metric] = Field(min_length=1, description="Численные результаты")
    report: dict[str, JsonValue] = Field(
        default_factory=dict, description="Предупреждения, сравнения и анализ ошибок"
    )
    _path = field_validator("model_path")(check_key)

    @model_validator(mode="after")
    def check_metrics(self) -> Self:
        """Проверяет однозначность метрик до записи."""
        keys = {(m.dataset_part, m.metric_name) for m in self.metrics}
        if len(keys) != len(self.metrics):
            raise ValueError("Одна и та же метрика указана дважды")
        primary = [m.dataset_part for m in self.metrics if m.is_primary]
        if len(primary) != len(set(primary)):
            raise ValueError("Допустима одна основная метрика на часть")
        return self


class Probability(Contract):
    """Вероятность одного класса с сохранением типа метки."""

    label: Scalar = Field(description="Метка класса")
    probability: float = Field(ge=0, le=1, description="Вероятность")


class PredictionResult(Contract):
    """Один ответ модели без исходной строки признаков."""

    prediction: Scalar = Field(description="Предсказание для одного наблюдения")
    probabilities: list[Probability] | None = Field(
        None, min_length=1, description="Распределение по классам"
    )

    @model_validator(mode="after")
    def check_distribution(self) -> Self:
        """Проверяет полное распределение, если оно запрошено."""
        if self.probabilities:
            labels = {(type(p.label), p.label) for p in self.probabilities}
            if len(labels) != len(self.probabilities) or not isclose(
                sum(p.probability for p in self.probabilities), 1.0, abs_tol=1e-5
            ):
                raise ValueError("Некорректное распределение по классам")
        return self


class HistoryEntry(PredictionResult):
    """Предсказание в истории пользователя."""

    id: int = Field(description="Номер предсказания")
    model_id: int = Field(description="Опубликованная модель")
    created_at: AwareDatetime = Field(description="Время предсказания")


class HistoryQuery(Contract):
    """Фильтры и пагинация с полуоткрытым интервалом."""

    model_id: int | None = Field(
        None, gt=0, le=2**63 - 1, description="Ограничить моделью"
    )
    date_from: AwareDatetime | None = Field(
        None, description="Начало включительно с часовым поясом"
    )
    date_to: AwareDatetime | None = Field(
        None, description="Конец исключительно с часовым поясом"
    )
    limit: int = Field(20, ge=1, le=100, description="Размер страницы")
    offset: int = Field(0, ge=0, le=2**63 - 1, description="Сколько записей пропустить")

    @model_validator(mode="after")
    def check_dates(self) -> Self:
        """Проверяет, что интервал не пустой."""
        if self.date_from and self.date_to and self.date_from >= self.date_to:
            raise ValueError("date_from должен быть меньше date_to")
        return self


class HistoryPage(Contract):
    """Страница личной истории."""

    items: list[HistoryEntry] = Field(description="Показанные предсказания")
    total: int = Field(description="Количество после фильтрации")
    limit: int = Field(description="Размер страницы")
    offset: int = Field(description="Смещение")


class Deleted(Contract):
    """Итог очистки истории."""

    deleted_count: int = Field(ge=0, description="Число удалённых предсказаний")


class ClassificationErrors(Contract):
    """Ошибочные предсказания на тестовой выборке."""

    kind: Literal["classification"] = "classification"
    rows: int = Field(gt=0, description="Число наблюдений")
    incorrect: int = Field(ge=0, description="Число неверных прогнозов")
    error_rate: float = Field(ge=0, le=1, description="Доля неверных прогнозов")


class RegressionErrors(Contract):
    """Ошибки на тестовой выборке в единицах таргета."""

    kind: Literal["regression"] = "regression"
    rows: int = Field(gt=0, description="Число наблюдений")
    bias: float = Field(description="Среднее значение прогноза минус факт")
    median_absolute_error: float = Field(ge=0, description="Медиана абсолютной ошибки")
    p90_absolute_error: float = Field(
        ge=0, description="90-й процентиль абсолютной ошибки"
    )


class InvalidFeatureSchema(ValueError):
    """Сохранённая схема не задаёт однозначный набор признаков."""


class ForwardRequest(Contract):
    """Запрос предсказания по одной строке с динамическими именами признаков."""

    model_config = ConfigDict(strict=True)

    model_id: int = Field(gt=0, le=2**63 - 1, description="Номер опубликованной модели")
    features: dict[Annotated[str, Field(min_length=1)], Scalar] = Field(
        min_length=1, description="Значения входных признаков одной строки"
    )
    return_probabilities: bool = Field(False, description="Вернуть вероятности классов")

    def ordered_features(self, schema: list[Column]) -> dict[str, Scalar]:
        """Проверяет набор полей и возвращает значения в порядке обучения."""
        names = [column.name for column in schema]
        if not names:
            raise InvalidFeatureSchema("В сохранённой схеме нет признаков.")
        if len(set(names)) != len(names):
            raise InvalidFeatureSchema(
                "Сохранённая схема содержит повторяющиеся имена признаков."
            )
        missing = [name for name in names if name not in self.features]
        extra = self.features.keys() - names
        if missing or extra:
            details = []
            if missing:
                details.append("Отсутствуют признаки: " + ", ".join(missing))
            if extra:
                details.append("Лишние признаки: " + ", ".join(sorted(extra)))
            raise ValueError(". ".join(details))
        return {name: self.features[name] for name in names}


class ForwardResponse(PredictionResult):
    """Предсказание опубликованной модели без служебных данных истории."""

    model_id: int = Field(gt=0, le=2**63 - 1, description="Номер использованной модели")


class PredictionMessage(Contract):
    """Сообщение для worker с проверенным сервером владельцем."""

    model_config = ConfigDict(strict=True)
    user_id: int = Field(gt=0, le=2**63 - 1, description="Владелец модели из JWT")
    request: ForwardRequest = Field(description="Одна строка для прогноза")


class PredictionFailure(Contract):
    """Ожидаемая ошибка без внутренних данных и содержимого запроса."""

    error: Literal["not_found", "invalid_features"] = Field(
        description="Причина отказа"
    )
