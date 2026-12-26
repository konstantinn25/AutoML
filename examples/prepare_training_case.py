"""Подготовка синтетического примера для локальных и контейнерных проверок."""

import sys
from pathlib import Path

import pandas as pd
from automl_core.facts import DatasetFacts
from automl_core.training_request import TrainingRequest
from automl_db import chats, configurations, datasets
from automl_db.schemas import SplitSpec
from automl_db.session import DatabaseSettings, make_engine, session_factory
from data_analysis.dataset_analysis import profile_dataset
from sqlalchemy.orm import Session, sessionmaker
from worker.split_storage import prepare_files


def prepare(factory: sessionmaker[Session], tmp_path: Path) -> tuple[int, int]:
    """Публикует выборки и подтверждает конфигурацию бинарной классификации."""
    with factory.begin() as db:
        user = chats.create_user(db, "ml_test", "test-hash")
    raw = pd.DataFrame(
        {
            "event_id": range(180),
            "z": [i % 9 for i in range(180)],
            "a": [i % 7 for i in range(180)],
            "target": [int((i % 9) + (i % 7) > 6) for i in range(180)],
        }
    )
    spec = SplitSpec(
        target="target",
        problem_type="binary",
        method="time",
        split_params={"test_start": 150, "val_start": 120},
    )
    with factory.begin() as db:
        source = datasets.register_dataset(
            db, user, "file.csv", len(raw.to_csv().encode())
        )
        structure = profile_dataset(raw, scope="structure", dataset_version=source.id)
        datasets.publish_structure(
            db, user, DatasetFacts(dataset_id=source.id, structure=structure)
        )
        sid = datasets.create_split(db, user, source.id, spec)
    files, facts = prepare_files(
        tmp_path,
        source.id,
        sid,
        spec,
        train=raw.iloc[:120],
        validation=raw.iloc[120:150],
        test=raw.iloc[150:],
    )
    request = TrainingRequest(
        target="target",
        task_type="binary",
        time_limit=25,
        extra_metrics=["log_loss"],
        eval_metric="accuracy",
        num_cpus=1,
        num_gpus=0,
        excluded_columns=["event_id"],
        excluded_model_types=["CAT", "XGB", "GBM", "FASTAI", "NN_TORCH", "XT", "KNN"],
    )
    with factory.begin() as db:
        datasets.publish_split(db, user, sid, files, facts)
        chat = chats.open_chat(db, user, "demo", source.id, sid)
        cid = configurations.save_draft(db, user, chat.id, request)
        configurations.confirm_configuration(db, user, cid)
    return user, cid


def main() -> None:
    """Создаёт пример только при явном запуске в тестовой БД."""
    settings = DatabaseSettings()
    engine = make_engine(settings)
    try:
        if sys.argv[1:] != ["seed"] or engine.url.database != "automl_test":
            raise RuntimeError("Нужна отдельная база automl_test")
        factory = session_factory(engine)
        user, cid = prepare(factory, settings.storage_root)
        with factory.begin() as db:
            other = chats.create_user(db, "other_test", "test-hash")
        print(user, cid, other)
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
