"""Проверки подготовки данных и целостности локального хранилища."""

import runpy
import sys
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
from automl_core.facts import DatasetFacts
from automl_core.training_request import TrainingRequest
from automl_core.worker_payload import build_worker_payload
from automl_db.schemas import SplitSpec, TrainingInput
from worker.split_storage import load_test_frame, prepare_files, resolve_key

pytestmark = pytest.mark.integration


@pytest.fixture
def data() -> pd.DataFrame:
    """Таблица с двумя классами и числовым признаком."""
    return pd.DataFrame({"x": range(40), "y": [0, 1] * 20})


@pytest.fixture
def spec() -> SplitSpec:
    """Описание уже выделенных частей."""
    return SplitSpec(
        target="y", problem_type="binary", method="random", split_params={"seed": 1}
    )


def test_prepare_cli(
    tmp_path: Path, data: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Команда читает train и поддерживает повторное использование профиля."""
    source = tmp_path / "train.csv"
    output = tmp_path / "facts.json"
    data.to_csv(source, index=False)
    args = [
        "prepare_dataset",
        "--train",
        str(source),
        "--dataset-id",
        "demo",
        "--target",
        "y",
        "--problem-type",
        "binary",
        "--output",
        str(output),
    ]
    monkeypatch.setattr(sys, "argv", args)
    runpy.run_module("worker.prepare_dataset", run_name="__main__")
    first = DatasetFacts.model_validate_json(output.read_text(encoding="utf-8"))
    assert first.train is not None and first.train.n_rows == len(data)
    assert first.target == "y" and not first.has_tuning_data
    profile = tmp_path / "profile.json"
    profile.write_text(first.structure.model_dump_json(), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [*args, "--structure-profile", str(profile)])
    runpy.run_module("worker.prepare_dataset", run_name="__main__")
    second = DatasetFacts.model_validate_json(output.read_text(encoding="utf-8"))
    assert second.structure == first.structure
    assert not second.has_tuning_data


def test_external_link(tmp_path: Path) -> None:
    """Ключ не может вывести worker за пределы хранилища."""
    root = tmp_path / "root"
    root.mkdir()
    (root / "link").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="за пределы"):
        resolve_key(root, "link/file.parquet")


def test_invalid_split(tmp_path: Path, data: pd.DataFrame, spec: SplitSpec) -> None:
    """Некорректный ID и несовместимая схема блокируют публикацию."""
    with pytest.raises(ValueError, match="Недопустимый ID"):
        prepare_files(tmp_path, "demo", 0, spec, train=data, test=data)
    with pytest.raises(ValueError, match="test: состав"):
        prepare_files(
            tmp_path, "demo", 1, spec, train=data, test=data.drop(columns="x")
        )


def test_parquet_mismatch(
    tmp_path: Path, data: pd.DataFrame, spec: SplitSpec, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Выявляет искажение значений при обратном чтении Parquet."""
    monkeypatch.setattr(pd, "read_parquet", Mock(return_value=data.assign(x=-1)))
    with pytest.raises(ValueError, match="изменились при записи"):
        prepare_files(tmp_path, "demo", 1, spec, train=data, test=data)


@pytest.mark.parametrize("with_validation", [False, True])
def test_published_split(
    with_validation: bool, tmp_path: Path, data: pd.DataFrame, spec: SplitSpec
) -> None:
    """Запрещает перезапись разбиения и обнаруживает потерю строк в test."""
    train = data.iloc[:25] if with_validation else data.iloc[:30]
    validation = data.iloc[25:30] if with_validation else None
    test = data.iloc[30:]
    files, facts = prepare_files(
        tmp_path, "demo", 1, spec, train=train, validation=validation, test=test
    )
    assert facts.has_tuning_data is with_validation
    with pytest.raises(FileExistsError):
        prepare_files(tmp_path, "demo", 1, spec, train=train, test=test)
    request = TrainingRequest(target="y", task_type="binary")
    inputs = TrainingInput(
        job_id=1,
        split_id=1,
        spec=spec,
        files=files,
        payload=build_worker_payload(facts, request),
    )
    test.iloc[:-1].to_parquet(tmp_path / files.test.path, index=False)
    with pytest.raises(ValueError, match="манифесту"):
        load_test_frame(tmp_path, inputs)
