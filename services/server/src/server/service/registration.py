"""Регистрация датасетов из настроек; заглушка загрузки через API и worker."""

from pathlib import Path

from automl_core.facts import DatasetFacts
from data_analysis.archive_io import read_csv_table
from data_analysis.dataset_analysis import profile_dataset

from server.settings import Settings
from server.storage.datasets import DatasetRecord, DatasetStore


def register_raw_dataset(
    datasets: DatasetStore,
    path: Path,
    *,
    owner_id: int,
    dataset_id: str | None = None,
    sep: str = ",",
    encoding: str = "utf-8",
) -> DatasetRecord:
    """
    Профилирует CSV/ZIP при регистрации и сохраняет запись владельца.

    Заглушка локального режима: загрузка файла через API и асинхронное
    профилирование в worker. Идентификатор по умолчанию - имя файла без
    расширения.
    """
    dataset_id = dataset_id or path.stem

    df = read_csv_table(path, sep=sep, encoding=encoding)

    structure = profile_dataset(df, scope="structure", dataset_version=dataset_id)

    record = DatasetRecord(
        dataset_id=dataset_id,
        owner_id=owner_id,
        raw_data_path=path,
        facts=DatasetFacts(
            dataset_id=dataset_id, structure=structure, has_tuning_data=False
        ),
    )

    datasets.register(None, record)
    return record


def register_datasets_from_settings(datasets: DatasetStore, settings: Settings) -> None:
    """Регистрирует локальный датасет из настроек, если путь задан."""
    if settings.dataset_data_path is not None:
        _ = register_raw_dataset(
            datasets,
            Path(settings.dataset_data_path),
            owner_id=settings.dataset_owner_id,
        )
