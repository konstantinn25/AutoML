"""Проверка SD-04, BM-04 и AH-01 в отдельной схеме automl_test."""

import argparse
import json
import math
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from time import monotonic
from uuid import uuid4
from zipfile import ZipFile

import pandas as pd
import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from autogluon.tabular import TabularPredictor
from automl_core.facts import DatasetFacts
from automl_core.training_request import TrainingRequest
from automl_db import chats, configurations, datasets, training
from automl_db.schemas import SplitSpec
from automl_db.session import session_factory
from data_analysis.dataset_analysis import profile_dataset
from dotenv import dotenv_values
from sklearn.metrics import (  # type: ignore[import-untyped]
    accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split  # type: ignore[import-untyped]
from sqlalchemy.orm import Session, sessionmaker
from worker.split_storage import prepare_files, resolve_key
from worker.training_pipeline import run_training_job

ROOT = Path.cwd()
DATA = ROOT / "docs/Datasets"
CASES = {
    "sd04": (
        "student_dropout/predict+students+dropout+and+academic+success.zip",
        (4424, 37),
        ["accuracy", "log_loss"],
    ),
    "bm04": ("bank_marketing/bank+marketing.zip", (45211, 17), ["accuracy"]),
    "ah01": (
        "ames_housing/house-prices-advanced-regression-techniques.zip",
        (1460, 81),
        ["root_mean_squared_error"],
    ),
}


def read_data(case: str, archive: Path) -> pd.DataFrame:
    """Повторяет подготовку из examples с устойчивым к Parquet типом MSSubClass."""
    if case == "sd04":
        df = pd.read_csv(archive, compression="zip", sep=";")
        df.columns = df.columns.str.strip()
        cols = [
            "Marital status",
            "Application mode",
            "Course",
            "Daytime/evening attendance",
            "Previous qualification",
            "Nacionality",
            "Mother's qualification",
            "Father's qualification",
            "Mother's occupation",
            "Father's occupation",
            "Displaced",
            "Educational special needs",
            "Gender",
            "International",
        ]
        df[cols] = df[cols].astype(str)
        return df
    if case == "bm04":
        with (
            ZipFile(archive) as outer,
            ZipFile(BytesIO(outer.read("bank.zip"))) as inner,
            inner.open("bank-full.csv") as f,
        ):
            return pd.read_csv(f, sep=";")
    with ZipFile(archive) as z, z.open("train.csv") as f:
        df = pd.read_csv(f, keep_default_na=False, na_values=["NA"])
    df["MSSubClass"] = df["MSSubClass"].astype(str).astype("category")
    for count, cols in {
        "GarageCars": ["GarageType", "GarageFinish", "GarageQual", "GarageCond"],
        "TotalBsmtSF": [
            "BsmtQual",
            "BsmtCond",
            "BsmtExposure",
            "BsmtFinType1",
            "BsmtFinType2",
        ],
        "Fireplaces": ["FireplaceQu"],
        "PoolArea": ["PoolQC"],
    }.items():
        mask = df[count] == 0
        df.loc[mask, cols] = df.loc[mask, cols].fillna("Absent")
    return df


@contextmanager
def isolated_db() -> Iterator[sessionmaker[Session]]:
    """Работает только с новой схемой локальной тестовой БД."""
    raw = os.getenv("AUTOML_TEST_DATABASE_URL") or dotenv_values(ROOT / ".env").get(
        "AUTOML_TEST_DATABASE_URL"
    )
    if not raw:
        raise ValueError("Нет AUTOML_TEST_DATABASE_URL")
    url = sa.engine.make_url(raw)
    if (
        url.get_backend_name() != "postgresql"
        or url.database != "automl_test"
        or url.host not in ("127.0.0.1", "localhost")
        or url.port != 5433
        or url.query
    ):
        raise ValueError("Нужна локальная automl_test на порту 5433 без параметров URL")
    name = "check_" + uuid4().hex
    admin = sa.create_engine(url)
    engine = sa.create_engine(url, connect_args={"options": f"-csearch_path={name}"})
    try:
        with admin.begin() as conn:
            conn.execute(sa.schema.CreateSchema(name))
        try:
            with engine.begin() as conn:
                if conn.scalar(sa.text("select current_schema()")) != name:
                    raise RuntimeError("Неверная схема")
                cfg = Config(str(ROOT / "alembic.ini"))
                cfg.attributes["connection"] = conn
                command.upgrade(cfg, "head")
            yield session_factory(engine)
        finally:
            engine.dispose()
            with admin.begin() as conn:
                conn.execute(sa.schema.DropSchema(name, cascade=True))
    finally:
        admin.dispose()


def verify(
    case: str, predictor: TabularPredictor, test: pd.DataFrame, features: list[str]
) -> dict[str, float]:
    """Вычисляет метрики sklearn на исходных строках test после загрузки модели."""
    x = test[features]
    y = test[predictor.label]
    pred = predictor.predict(x)
    if len(pred) != len(y) or pred.isna().any():
        raise ValueError("Ошибка предсказаний")
    if case == "ah01":
        return {
            "mean_absolute_error": float(mean_absolute_error(y, pred)),
            "root_mean_squared_error": float(root_mean_squared_error(y, pred)),
        }
    proba = predictor.predict_proba(x)
    scores = {"accuracy": float(accuracy_score(y, pred))}
    if case == "sd04":
        scores["f1_macro"] = float(f1_score(y, pred, average="macro"))
        scores["log_loss"] = float(log_loss(y, proba[sorted(proba.columns)]))
    else:
        scores["roc_auc"] = float(roc_auc_score(y == "yes", proba["yes"]))
    return scores


Dispatch = Callable[[sessionmaker[Session], Path, int, int], tuple[int, int, str]]


def run(case: str, limit: int, cpus: int, *, dispatch: Dispatch | None = None) -> None:
    """Проверяет путь от публикации выборок до повторной оценки модели."""
    filename, shape, extra = CASES[case]
    archive = DATA / filename
    df = read_data(case, archive)
    if df.shape != shape:
        raise ValueError(f"{case}: получено {df.shape}, ожидалось {shape}")
    config = json.loads(
        (ROOT / "examples" / f"{case}.json").read_text(encoding="utf-8")
    )["config"]
    request = TrainingRequest(
        target=config["label"],
        task_type=config["problem_type"],
        eval_metric=config["eval_metric"],
        positive_class=config.get("positive_class"),
        excluded_columns=config["ignored_columns"],
        presets=config["presets"],
        validation_procedure=config["validation_procedure"],
        num_cpus=cpus,
        num_gpus=0,
        time_limit=limit,
        extra_metrics=extra,
        return_leaderboard=True,
        return_feature_importance=True,
    )
    label = request.target
    stratify = df[label] if case != "ah01" else None
    train, test = train_test_split(
        df, test_size=0.2, random_state=42, stratify=stratify
    )
    if not train.index.intersection(test.index).empty or len(train) + len(test) != len(
        df
    ):
        raise ValueError("Ошибка разбиения")
    spec = SplitSpec(
        target=label,
        problem_type=request.task_type,
        method="random" if stratify is None else "stratified",
        split_params={"seed": 42, "test_size": 0.2},
    )
    root = ROOT / "agents" / "checks" / case / uuid4().hex
    root.mkdir(parents=True)
    print(case, "train", train.shape, "test", test.shape, "каталог", root)
    start = monotonic()
    with isolated_db() as factory:
        with factory.begin() as db:
            user = chats.create_user(db, "check_user", "test-hash")
            source = datasets.register_dataset(
                db, user, archive.name, archive.stat().st_size
            )
            dataset_id = source.id
            profile = profile_dataset(df, scope="structure", dataset_version=dataset_id)
            datasets.publish_structure(
                db, user, DatasetFacts(dataset_id=dataset_id, structure=profile)
            )
            sid = datasets.create_split(db, user, dataset_id, spec)
        files, facts = prepare_files(
            root, dataset_id, sid, spec, train=train, test=test
        )
        with factory.begin() as db:
            datasets.publish_split(db, user, sid, files, facts)
            chat = chats.open_chat(db, user, case, dataset_id, sid)
            cid = configurations.save_draft(db, user, chat.id, request)
            configurations.confirm_configuration(db, user, cid)
            if dispatch is None:
                job = training.create_job(db, user, cid, case).job_id
        if dispatch is None:
            print("Запускаю worker", job, flush=True)
            mid = run_training_job(factory, root, job)
            if mid is None or run_training_job(factory, root, job) is not None:
                raise RuntimeError("Ошибка захвата задания")
            task_id = None
        else:
            job, mid, task_id = dispatch(factory, root, user, cid)
        with factory() as db:
            model, metrics, stored = training.get_results(db, user, job)
            report = stored.report or {}
            key = model.model_path
            features = [str(c["name"]) for c in model.feature_schema]
            if (
                model.id != mid
                or stored.status != "completed"
                or key != f"models/{job}/predictor"
            ):
                raise RuntimeError("Ошибка публикации")
            if features != [
                c for c in df.columns if c not in {label, *request.excluded_columns}
            ]:
                raise RuntimeError("Схема признаков отличается от сценария")
            scores = {
                m.metric_name: m.metric_value
                for m in metrics
                if m.dataset_part == "test"
            }
            if [m.metric_name for m in metrics if m.is_primary] != [
                request.eval_metric
            ]:
                raise RuntimeError("Ошибка основной метрики")
            leaders = report.get("leaderboard")
            importance = report.get("feature_importance")
            if (
                not isinstance(leaders, list)
                or not leaders
                or not isinstance(importance, list)
                or not importance
            ):
                raise RuntimeError("Отчёт неполный")
            name = model.name
        predictor = TabularPredictor.load(str(resolve_key(root, key)))
        checked = verify(case, predictor, test, features)
        result = {
            "scenario": case,
            "execution": "celery" if dispatch else "direct",
            "job_id": job,
            "celery_task_id": task_id,
            "model_id": mid,
            "status": stored.status,
            "train": len(train),
            "test": len(test),
            "features": len(features),
            "model": name,
            "path": key,
            "autogluon": version("autogluon.tabular"),
            "metrics_db": scores,
            "metrics_sklearn": checked,
            "seconds": round(monotonic() - start, 2),
            "leaderboard_rows": len(leaders),
            "importance_rows": len(importance),
            "warnings": report.get("warnings", []),
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if scores.keys() != checked.keys() or not all(
            math.isclose(scores[k], v, rel_tol=1e-5, abs_tol=1e-6)
            for k, v in checked.items()
        ):
            raise ValueError("Метрики PostgreSQL и sklearn расходятся")
        result["request"] = request.model_dump(mode="json")
        result["report"] = report
        (root / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
    print("OK", case, root / "result.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--time-limit", type=int, default=600)
    parser.add_argument("--cpus", type=int, default=2)
    args = parser.parse_args()
    run(args.case, args.time_limit, args.cpus)
