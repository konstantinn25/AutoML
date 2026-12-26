"""Контракт и смена статусов без соединения с БД и брокером."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from automl_db.errors import Conflict
from automl_db.schemas import ProfileJob
from data_analysis.dataset_analysis import profile_dataset
from pydantic import ValidationError
from server.storage.uploads import submit_profile
from worker.profiling import build_structure, run_profile_job


def test_profile_contract() -> None:
    """Нельзя передавать путь к файлу или произвольные параметры Pandas."""
    job = ProfileJob(user_id=7, dataset_id="sample", sep=",")
    variants: tuple[dict[str, object], ...] = (
        {"source_path": "private.csv"},
        {"dataset_id": "../file"},
        {"user_id": 0},
        {"sep": "|"},
    )
    for bad in variants:
        with pytest.raises(ValidationError):
            ProfileJob.model_validate({**job.model_dump(), **bad})


def test_profile_structure() -> None:
    """В выборке остаётся число строк исходника, структура не заменяет train."""
    job = ProfileJob(user_id=7, dataset_id="sample", sep=";", member="a.csv")
    path = Path("source.zip")
    structure = profile_dataset(
        pd.DataFrame({"n": [2, 4], "label": [1, 0]}),
        scope="structure",
        dataset_version=job.dataset_id,
    ).model_copy(update={"source_n_rows": 32})
    with patch("worker.profiling.profile_csv_sample", return_value=structure) as read:
        facts = build_structure(path, job)
    read.assert_called_once_with(
        path,
        member="a.csv",
        sep=";",
        encoding="utf-8-sig",
        scope="structure",
        dataset_version="sample",
    )
    assert facts.structure.sampled and facts.structure.source_n_rows == 32
    assert facts.train is None and facts.balance is None and not facts.leakage


def test_profile_busy() -> None:
    """Занятую загрузку второй исполнитель не читает и не перезаписывает."""
    job = ProfileJob(user_id=7, dataset_id="sample", sep=",")
    with (
        patch("worker.profiling.datasets.start_profile", side_effect=Conflict),
        patch("worker.profiling.resolve_key") as resolve,
    ):
        assert not run_profile_job(MagicMock(), Path("data"), job)
    resolve.assert_not_called()


@pytest.mark.parametrize("status", ["pending", "running", "ready", "failed"])
def test_profile_dispatch(status: str) -> None:
    """Ошибка отправителя может закрыть только ещё не взятое задание."""
    job = ProfileJob(user_id=7, dataset_id="sample", sep=",")
    sender = MagicMock(side_effect=RuntimeError)
    with (
        patch("server.storage.uploads.datasets.get_dataset") as get_dataset,
        patch("server.storage.uploads.datasets.fail_preparation") as fail,
    ):
        get_dataset.return_value.profile_status = status
        submit_profile(MagicMock(), sender, job)
    sender.assert_called_once_with(job)
    assert fail.call_count == int(status == "pending")
