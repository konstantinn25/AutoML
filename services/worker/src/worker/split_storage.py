"""Публикация уже выделенных частей и загрузка строго по заданию из БД."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from automl_core.facts import DatasetFacts, prepare_facts
from automl_db.datasets import split_prefix
from automl_db.schemas import (
    Column,
    Part,
    SplitFiles,
    SplitSpec,
    TrainingInput,
    check_key,
)
from data_analysis.analysis_utils import check_frame, frame_fingerprint
from data_analysis.dataset_profile import ScalarValue


def resolve_key(root: Path, key: str) -> Path:
    """Разрешает ключ внутри заданного тома с проверкой символьных ссылок."""
    base = root.resolve()
    target = (base / check_key(key)).resolve()
    if not target.is_relative_to(base):
        raise ValueError("Путь выходит за пределы хранилища")
    return target


def describe_columns(df: pd.DataFrame) -> list[Column]:
    """Сохраняет порядок, типы и словари категориальных столбцов."""
    check_frame(df)
    columns = []
    for name in df:
        values = df[name]
        if isinstance(values.dtype, pd.CategoricalDtype):
            columns.append(
                Column(
                    name=name,
                    dtype=str(values.dtype),
                    categories=values.cat.categories.tolist(),
                    ordered=values.cat.ordered,
                )
            )
        else:
            columns.append(Column(name=name, dtype=str(values.dtype)))
    return columns


def _store(
    directory: Path, part: str, df: pd.DataFrame, columns: list[Column]
) -> pd.DataFrame:
    # Схема train уже получена в prepare_files, отпечаток даст профиль.
    if part != "train" and describe_columns(df) != columns:
        raise ValueError(f"{part}: состав или типы столбцов отличаются от train")
    path = directory / f"{part}.parquet"
    df.to_parquet(path, engine="pyarrow", index=False)
    restored = pd.read_parquet(path, engine="pyarrow")
    if describe_columns(restored) != columns or (
        part != "train" and frame_fingerprint(restored) != frame_fingerprint(df)
    ):
        raise ValueError(f"{part}: данные изменились при записи в Parquet")
    return restored


def prepare_files(
    root: Path,
    dataset_id: str,
    split_id: int,
    spec: SplitSpec,
    *,
    train: pd.DataFrame,
    test: pd.DataFrame,
    validation: pd.DataFrame | None = None,
    approved_labels: list[ScalarValue] | None = None,
    feature_availability: dict[str, bool | None] | None = None,
) -> tuple[SplitFiles, DatasetFacts]:
    """Пишет готовые части в новый каталог. Статистика настройки строится по train."""
    if split_id < 1 or "/" in dataset_id or not dataset_id:
        raise ValueError("Недопустимый ID")
    prefix = split_prefix(dataset_id, split_id)
    destination = resolve_key(root, prefix)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError("Опубликованное разбиение нельзя перезаписать")
    columns = describe_columns(train)
    with TemporaryDirectory(dir=destination.parent) as temp:
        path = Path(temp)
        restored = _store(path, "train", train, columns)
        _store(path, "test", test, columns)
        tuning = None
        if validation is not None:
            _store(path, "validation", validation, columns)
            tuning = Part(path=f"{prefix}/validation.parquet", rows=len(validation))
        facts = prepare_facts(
            dataset_id,
            None,
            restored,
            target=spec.target,
            problem_type=spec.problem_type,
            has_tuning_data=tuning is not None,
            approved_labels=approved_labels,
            feature_availability=feature_availability,
        )
        if facts.train is None or facts.train.fingerprint != frame_fingerprint(train):
            raise ValueError("train: данные изменились при записи в Parquet")
        manifest = SplitFiles(
            train=Part(path=f"{prefix}/train.parquet", rows=len(train)),
            test=Part(path=f"{prefix}/test.parquet", rows=len(test)),
            validation=tuning,
            columns=columns,
        )
        path.rename(destination)
    return manifest, facts


def _read(root: Path, part: Part, columns: list[Column]) -> pd.DataFrame:
    df = pd.read_parquet(resolve_key(root, part.path), engine="pyarrow")
    if len(df) != part.rows or describe_columns(df) != columns:
        raise ValueError("Размер, порядок или типы файла не соответствуют манифесту")
    return df


def load_fit_frames(
    root: Path, inputs: TrainingInput
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Возвращает только train и tuning_data. Пропавшую validation не заменяет."""
    files = inputs.files
    train = _read(root, files.train, files.columns)
    if frame_fingerprint(train) != inputs.payload.train_fingerprint:
        raise ValueError("Отпечаток train не соответствует конфигурации")
    tuning = _read(root, files.validation, files.columns) if files.validation else None
    return train, tuning


def load_test_frame(root: Path, inputs: TrainingInput) -> pd.DataFrame:
    """Загружает тест отдельно для оценки уже обученной модели."""
    return _read(root, inputs.files.test, inputs.files.columns)
