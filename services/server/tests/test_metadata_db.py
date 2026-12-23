"""Изолированная схема реального PostgreSQL, локальный Parquet и имитация модели."""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import jwt
import pandas as pd
import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from automl_core.agent_config import TrainingRequest
from automl_core.facts import DatasetFacts
from automl_db import chats, configurations, datasets, history, training
from automl_db.errors import Conflict, NotFound
from automl_db.models import Base, DatasetProfile, Prediction
from automl_db.schemas import (
    FinishedTraining,
    HistoryQuery,
    Metric,
    PredictionResult,
    SplitSpec,
)
from automl_db.session import session_factory
from data_analysis.dataset_analysis import profile_dataset
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from server.api.database import StorageSettings
from server.main import create_app
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker
from worker.split_storage import (
    describe_columns,
    load_fit_frames,
    load_test_frame,
    prepare_files,
)

from tests.conftest import ScriptedChatModel

pytestmark = pytest.mark.integration
SECRET = uuid4().hex + uuid4().hex
SPEC = SplitSpec(
    target="label",
    problem_type="binary",
    method="stratified",
    split_params={"seed": 17},
)
REQUEST = TrainingRequest(
    target="label", task_type="binary", excluded_columns=["event_id"], time_limit=60
)
ROOT = Path(__file__).resolve().parents[3]


class TestURLSettings(BaseSettings):
    """Отдельный адрес из окружения или .env. Основная база не используется."""

    __test__ = False
    model_config = SettingsConfigDict(
        env_file=".env", env_prefix="AUTOML_", extra="ignore"
    )
    test_database_url: SecretStr | None = None


@pytest.fixture()
def engine() -> Iterator[Engine]:
    """Создаёт временную схему. По завершении удаляет только её."""
    url = TestURLSettings().test_database_url
    if not url:
        pytest.fail(
            "Задайте AUTOML_TEST_DATABASE_URL для отдельной БД с суффиксом _test"
        )
    address = sa.engine.make_url(url.get_secret_value())
    if (
        not (address.database or "").endswith("_test")
        or address.get_backend_name() != "postgresql"
    ):
        pytest.fail("Только отдельная PostgreSQL БД с суффиксом _test")
    address = address.set(drivername="postgresql+psycopg")
    name = "automl_" + uuid4().hex
    admin = sa.create_engine(address)
    with admin.begin() as conn:
        conn.execute(sa.schema.CreateSchema(name))
    db = sa.create_engine(address, connect_args={"options": f"-csearch_path={name}"})
    try:
        with db.begin() as conn:
            assert conn.scalar(sa.text("select current_schema()")) == name
            cfg = Config(str(ROOT / "alembic.ini"))
            cfg.attributes["connection"] = conn
            command.upgrade(cfg, "head")
        yield db
    finally:
        db.dispose()
        with admin.begin() as conn:
            conn.execute(sa.schema.DropSchema(name, cascade=True))
        admin.dispose()


@pytest.fixture()
def factory(engine: Engine) -> sessionmaker[Session]:
    """Фабрика коротких транзакций теста."""
    return session_factory(engine)


def _source() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "event_id": range(100),
            "z": pd.Series([2, 4, 7, 9, 10] * 20, dtype="Int64"),
            "a": pd.Categorical(
                ["x", "y"] * 50, categories=["y", "x", "q"], ordered=True
            ),
            "label": [1, 0] * 50,
        }
    )


def _profile(db: Session, user: int, key: str) -> None:
    datasets.register_dataset(db, user, "data.csv", 2048, dataset_id=key)
    datasets.start_profile(db, user, key)
    structure = profile_dataset(_source(), scope="structure", dataset_version=key)
    datasets.publish_structure(
        db, user, DatasetFacts(dataset_id=key, structure=structure)
    )


def _prepare(
    factory: sessionmaker[Session],
    tmp_path: Path,
    user: int,
    key: str,
    *,
    validation: bool = False,
) -> int:
    with factory.begin() as db:
        _profile(db, user, key)
        split = datasets.create_split(db, user, key, SPEC)
        datasets.start_split(db, user, split)
    source = _source()
    files, facts = prepare_files(
        tmp_path,
        key,
        split,
        SPEC,
        train=source.iloc[:70],
        validation=source.iloc[70:80] if validation else None,
        test=source.iloc[80:] if validation else source.iloc[70:],
    )
    with factory.begin() as db:
        datasets.publish_split(db, user, split, files, facts)
    return split


def _user(factory: sessionmaker[Session], name: str) -> int:
    with factory.begin() as db:
        return chats.create_user(db, name, "test-hash")


def _draft(db: Session, user: int, key: str, split: int) -> int:
    chat = chats.open_chat(db, user, "s1", key, split)
    return configurations.save_draft(db, user, chat.id, REQUEST, goal="Цель")


def _job(
    factory: sessionmaker[Session],
    root: Path,
    user: int,
    key: str,
    *,
    validation: bool = False,
) -> int:
    split = _prepare(factory, root, user, key, validation=validation)
    with factory.begin() as db:
        config = _draft(db, user, key, split)
        configurations.confirm_configuration(db, user, config)
        return training.create_job(db, user, config, "start").job_id


def _finish(factory: sessionmaker[Session], root: Path, job_id: int) -> int:
    with factory.begin() as db:
        assert training.claim_job(db, job_id)
        inputs = training.load_training_input(db, job_id)
    train, tuning = load_fit_frames(root, inputs)
    assert (tuning is not None) == inputs.has_tuning_data
    assert len(load_test_frame(root, inputs)) == inputs.files.test.rows
    scores = [
        Metric(
            dataset_part="test",
            metric_name="accuracy",
            metric_value=0.75,
            is_primary=True,
        )
    ]
    result = FinishedTraining(
        name="demo",
        model_path=f"models/{job_id}/predictor",
        feature_schema=describe_columns(train[["z", "a"]]),
        metrics=scores,
        report={"candidates": 2},
    )
    with factory.begin() as db:
        return training.complete_job(db, job_id, result)


def _auth(uid: int, *, seconds: int = 90) -> dict[str, str]:
    token = jwt.encode(
        {"sub": str(uid), "exp": datetime.now(UTC) + timedelta(seconds=seconds)},
        SECRET,
        algorithm="HS256",
    )
    return {"Authorization": f"Bearer {token}"}


def _client(engine: Engine, llm: ScriptedChatModel | None = None) -> TestClient:
    return TestClient(
        create_app(
            engine=engine,
            storage_settings=StorageSettings(jwt_secret=SecretStr(SECRET)),
            llm=llm,
        )
    )


def test_migration_round_trip(engine: Engine) -> None:
    """Первичную миграцию можно откатить и повторить с нуля."""
    with engine.begin() as conn:
        cfg = Config(str(ROOT / "alembic.ini"))
        cfg.attributes["connection"] = conn
        command.downgrade(cfg, "base")
        assert set(sa.inspect(conn).get_table_names()) == {"alembic_version"}
        command.upgrade(cfg, "head")
        command.upgrade(cfg, "head")
        assert set(sa.inspect(conn).get_table_names()) == set(Base.metadata.tables) | {
            "alembic_version"
        }
        assert (
            sum(len(sa.inspect(conn).get_foreign_keys(t)) for t in Base.metadata.tables)
            == 13
        )


def test_job_and_permissions(factory: sessionmaker[Session], tmp_path: Path) -> None:
    """Статусы, владелец, повтор запроса, данные и результаты."""
    user = _user(factory, "u")
    other = _user(factory, "v")
    job = _job(factory, tmp_path, user, "data", validation=True)
    with factory.begin() as db:
        cfg = training.get_job(db, user, job).configuration_id
        retry = training.create_job(db, user, cfg, "start")
        assert retry.job_id == job and not retry.created
        with pytest.raises(NotFound):
            training.create_job(db, other, cfg, "start")
        with pytest.raises(NotFound):
            datasets.get_facts(db, other, "data")
    mid = _finish(factory, tmp_path, job)
    with factory.begin() as db:
        model, metrics, row = training.get_results(db, user, job)
        assert (model.id, metrics[0].metric_value, row.report) == (
            mid,
            0.75,
            {"candidates": 2},
        )
        assert training.list_models(db, user)[0].id == mid
        assert training.list_models(db, other) == []
        assert not training.claim_job(db, job)
        with pytest.raises(Conflict):
            training.fail_job(db, job, "ошибка")
        with pytest.raises(NotFound):
            history.record_prediction(db, other, mid, PredictionResult(prediction=1))
    with pytest.raises(sa.exc.IntegrityError), factory.begin() as db:
        db.add(Prediction(user_id=other, model_id=mid, prediction=0))


def test_scoped_history(
    engine: Engine, factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """JWT, пагинация, фильтры по датам и удаление только своих записей."""
    users = [_user(factory, name) for name in ("ivan", "anna")]
    models = [
        _finish(factory, tmp_path, _job(factory, tmp_path, uid, f"file{uid}"))
        for uid in users
    ]
    uid, other = users
    with factory.begin() as db:
        record = history.record_prediction(
            db, uid, models[0], PredictionResult(prediction="yes")
        )
        history.record_prediction(
            db, uid, models[0], PredictionResult(prediction=False)
        )
        history.record_prediction(
            db, other, models[1], PredictionResult(prediction=0.25)
        )
    with _client(engine) as client:
        for headers in (
            {},
            _auth(uid, seconds=-60),
            _auth(999),
            {"Authorization": "Bearer broken"},
        ):
            assert client.delete("/history", headers=headers).status_code == 401
        auth = _auth(uid)
        assert client.delete("/history?user_id=2", headers=auth).status_code == 422
        assert client.get("/history?limit=0", headers=auth).status_code == 422
        assert client.get("/history?user_id=2", headers=auth).status_code == 422
        assert (
            client.get("/history?date_from=2026-01-01", headers=auth).status_code == 422
        )
        assert client.get("/datasets/file1", headers=_auth(other)).status_code == 404
        assert (
            client.get("/datasets/file1", headers=auth).json()["profile_status"]
            == "ready"
        )
        assert (
            client.get("/datasets/file1/profile", headers=auth).json()["train"] is None
        )
        page = client.get(
            "/history",
            params={
                "model_id": models[0],
                "limit": 1,
                "offset": 1,
                "date_from": record.created_at.isoformat(),
            },
            headers=auth,
        ).json()
        assert page["total"] == 2 and page["items"][0]["id"] == record.id
        assert (
            client.get(
                "/history",
                params={"date_to": record.created_at.isoformat()},
                headers=auth,
            ).json()["total"]
            == 0
        )
        assert (
            client.get("/history", params={"model_id": models[1]}, headers=auth).json()[
                "total"
            ]
            == 0
        )
        assert client.delete("/history", headers=auth).json() == {"deleted_count": 2}
        assert client.delete("/history", headers=auth).json() == {"deleted_count": 0}
        assert client.get("/history", headers=_auth(other)).json()["total"] == 1
    with factory() as db:
        assert history.list_history(db, uid, HistoryQuery()).total == 0
        assert training.get_model(db, uid, models[0]).id == models[0]


def test_version_and_conflict(factory: sessionmaker[Session], tmp_path: Path) -> None:
    """Ревизия, повтор сообщения, свой и чужой профиль, повторное подтверждение."""
    user = _user(factory, "u")
    other = _user(factory, "v")
    split = _prepare(factory, tmp_path, user, "data", validation=True)
    with factory.begin() as db:
        assert chats.get_user_by_login(db, "u") is not None
        with pytest.raises(Conflict):
            chats.create_user(db, "u", "hash")
        chat = chats.open_chat(db, user, "s1", "data", split)
        previous = chat.revision
        assert chats.open_chat(db, other, "s1").id != chat.id
        assert (
            chats.save_messages(db, user, chat.id, previous, [{"text": "a"}])
            == previous + 1
        )
        with pytest.raises(Conflict):
            chats.save_messages(db, user, chat.id, previous, [{"text": "b"}])
        with pytest.raises(NotFound):
            chats.load_messages(db, other, chat.id)
        assert chats.load_messages(db, user, chat.id) == [{"text": "a"}]
        with pytest.raises(Conflict):
            configurations.save_draft(
                db, user, chat.id, REQUEST.model_copy(update={"holdout_frac": 0.1})
            )
        cfg = _draft(db, user, "data", split)
        with pytest.raises(Conflict):
            training.create_job(db, user, cfg, "x")
        next_cfg = _draft(db, user, "data", split)
        assert configurations.get_configuration(db, user, cfg).status == "rejected"
        with pytest.raises(Conflict):
            configurations.confirm_configuration(db, user, cfg)
        configurations.reject_configuration(db, user, next_cfg)
        with pytest.raises(Conflict):
            configurations.confirm_configuration(db, user, next_cfg)
    with pytest.raises(sa.exc.IntegrityError), factory.begin() as db:
        db.add(DatasetProfile(dataset_id="data", facts={}))


def test_chat_survives_restart(
    factory: sessionmaker[Session], engine: Engine, tmp_path: Path
) -> None:
    """Два экземпляра FastAPI видят общую историю и восстанавливают вызов инструмента."""
    user = _user(factory, "u")
    split = _prepare(factory, tmp_path, user, "data")
    params = {
        "session_id": "trial",
        "message": "Нужно обучить модель",
        "dataset_id": "data",
        "split_id": split,
    }
    ask = AIMessage(
        content="",
        tool_calls=[
            {"id": "q1", "name": "ask_user", "args": {"question": "Принять параметры?"}}
        ],
    )
    submit = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "c1",
                "name": "submit_config",
                "args": REQUEST.model_dump(exclude_none=True),
            }
        ],
    )
    with _client(engine, ScriptedChatModel(responses=[ask])) as client:
        assert client.post("/api/v1/chat", json=params).status_code == 401
        result = client.post("/api/v1/chat", json=params, headers=_auth(user))
        assert result.status_code == 200 and result.json()["awaiting_user"]
    llm = ScriptedChatModel(responses=[submit, AIMessage(content="Готово")])
    with _client(engine, llm) as client:
        data = client.post(
            "/api/v1/chat",
            json={"session_id": "trial", "message": "Да"},
            headers=_auth(user),
        ).json()
        assert data["config"]["dataset_id"] == "data"
        cfg = data["configuration_id"]
        assert (
            client.post(
                f"/configurations/{cfg}/confirm", headers=_auth(user)
            ).status_code
            == 204
        )
        assert (
            client.post(
                f"/configurations/{cfg}/confirm", headers=_auth(user)
            ).status_code
            == 409
        )
    with factory.begin() as db:
        chat = chats.open_chat(db, user, "trial")
        restored = chats.load_messages(db, user, chat.id)
        assert any(m.get("tool_call_id") == "q1" for m in restored)
        assert any(
            m.get("tool_call_id") == "c1" and m.get("artifact") for m in restored
        )
        assert configurations.get_configuration(db, user, cfg).status == "confirmed"


def test_two_workers(factory: sessionmaker[Session], tmp_path: Path) -> None:
    """Два запроса создают один ID, а два исполнителя получают один захват."""
    user = _user(factory, "u")
    split = _prepare(factory, tmp_path, user, "data")
    with factory.begin() as db:
        cfg = _draft(db, user, "data", split)
        configurations.confirm_configuration(db, user, cfg)

    def create(_n: int) -> tuple[int, bool]:
        with factory.begin() as db:
            receipt = training.create_job(db, user, cfg, "one")
            return receipt.job_id, receipt.created

    def claim(job_id: int) -> bool:
        with factory.begin() as db:
            return training.claim_job(db, job_id)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(create, range(2)))
        assert sorted(r[1] for r in results) == [False, True]
        job_id = results[0][0]
        assert job_id == results[1][0]
        assert sorted(pool.map(claim, [job_id, job_id])) == [False, True]
    with factory.begin() as db:
        other = _draft(db, user, "data", split)
        configurations.confirm_configuration(db, user, other)
        with pytest.raises(Conflict):
            training.create_job(db, user, other, "one")
        second = training.create_job(db, user, other, "two")
        training.fail_job(db, second.job_id, "Брокер недоступен", before_dispatch=True)
        assert training.get_job(db, user, second.job_id).started_at is None
        training.fail_job(db, job_id, "Ошибка обучения")
        assert training.get_job(db, user, job_id).error_message == "Ошибка обучения"


def test_replaced_file(factory: sessionmaker[Session], tmp_path: Path) -> None:
    """Нельзя тихо убрать внешнюю validation или заменить train без смены ID."""
    user = _user(factory, "u")
    job = _job(factory, tmp_path, user, "data", validation=True)
    with factory.begin() as db:
        assert training.claim_job(db, job)
        inputs = training.load_training_input(db, job)
    train, tuning = load_fit_frames(tmp_path, inputs)
    assert inputs.has_tuning_data and tuning is not None
    assert inputs.files.validation
    (tmp_path / inputs.files.validation.path).unlink()
    with pytest.raises(FileNotFoundError):
        load_fit_frames(tmp_path, inputs)
    train.iloc[::-1].to_parquet(tmp_path / inputs.files.train.path, index=False)
    with pytest.raises(ValueError, match="Отпечаток"):
        load_fit_frames(tmp_path, inputs)


def test_two_targets(factory: sessionmaker[Session], tmp_path: Path) -> None:
    """Один fingerprint не разрешает подмену таргета для другого разбиения."""
    user = _user(factory, "u")
    source = _source().rename(columns={"label": "add_to_cart_flag"})
    source["create_order_flag"] = [0, 0, 0, 1] * 25
    targets = ["add_to_cart_flag", "create_order_flag"]
    with factory.begin() as db:
        datasets.register_dataset(db, user, "events.csv", 4096, dataset_id="sm")
        datasets.publish_structure(
            db,
            user,
            DatasetFacts(
                dataset_id="sm",
                structure=profile_dataset(
                    source, scope="structure", dataset_version="sm"
                ),
            ),
        )
    splits = []
    fingerprints = []
    for target in targets:
        spec = SPEC.model_copy(update={"target": target})
        with factory.begin() as db:
            sid = datasets.create_split(db, user, "sm", spec)
            splits.append(sid)
        files, facts = prepare_files(
            tmp_path, "sm", sid, spec, train=source.iloc[:80], test=source.iloc[80:]
        )
        assert facts.train is not None
        fingerprints.append(facts.train.fingerprint)
        with factory.begin() as db:
            datasets.publish_split(db, user, sid, files, facts)
    assert fingerprints[0] == fingerprints[1]
    with factory.begin() as db:
        first = chats.open_chat(db, user, "first", "sm", splits[0])
        with pytest.raises(Conflict):
            chats.open_chat(db, user, "first", "sm", splits[1])
        with pytest.raises(ValueError):
            configurations.save_draft(
                db,
                user,
                first.id,
                TrainingRequest(target=targets[1], task_type="binary"),
            )
        for i, sid in enumerate(splits):
            assert datasets.get_facts(db, user, "sm", sid).target == targets[i]
            chat = chats.open_chat(db, user, f"chat-{i}", "sm", sid)
            req = TrainingRequest(
                target=targets[i],
                task_type="binary",
                time_limit=60,
                excluded_columns=["event_id", targets[1 - i]],
            )
            cfg = configurations.save_draft(db, user, chat.id, req)
            configurations.confirm_configuration(db, user, cfg)
            job = training.create_job(db, user, cfg, f"key-{i}").job_id
            assert training.claim_job(db, job)
            assert training.load_training_input(db, job).spec.target == targets[i]


def test_failures_and_rollback(factory: sessionmaker[Session], tmp_path: Path) -> None:
    """Ошибки профиля, подготовки и откат всей публикации при внешнем сбое."""
    user = _user(factory, "u")
    with factory.begin() as db:
        datasets.register_dataset(db, user, "wrong.csv", 512, dataset_id="wrong")
        datasets.fail_preparation(db, user, "wrong", "Некорректный заголовок")
        with pytest.raises(Conflict):
            datasets.create_split(db, user, "wrong", SPEC)
        _profile(db, user, "empty")
        sid = datasets.create_split(db, user, "empty", SPEC)
        datasets.fail_preparation(
            db, user, "empty", "Нет размеченных строк", split_id=sid
        )
        assert datasets.get_split(db, user, sid).status == "failed"
    job = _job(factory, tmp_path, user, "valid")
    with factory.begin() as db:
        assert training.claim_job(db, job)
        inputs = training.load_training_input(db, job)
    with pytest.raises(RuntimeError, match="сбой"), factory.begin() as db:
        cols = [col for col in inputs.files.columns if col.name in {"a", "z"}]
        metric = Metric(dataset_part="test", metric_name="f1", metric_value=0.3)
        training.complete_job(
            db,
            job,
            FinishedTraining(
                name="model",
                model_path=f"models/{job}/predictor",
                feature_schema=cols,
                metrics=[metric],
            ),
        )
        raise RuntimeError("сбой")
    with factory() as db:
        assert training.list_models(db, user) == []
        assert training.get_job(db, user, job).status == "running"


def test_real_autogluon_roundtrip(
    factory: sessionmaker[Session], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Обучает маленький Predictor, повторно открывает каталог из БД и сохраняет прогноз."""
    from autogluon.tabular import TabularPredictor
    from worker.automl_backend import train_from_agent_payload
    from worker.split_storage import resolve_key

    monkeypatch.chdir(tmp_path)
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
    user = _user(factory, "ml_test")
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
        job = training.create_job(db, user, cid, "once").job_id
    with factory.begin() as db:
        assert training.claim_job(db, job)
        inputs = training.load_training_input(db, job)
    train, tuning = load_fit_frames(tmp_path, inputs)
    predictor, _, _ = train_from_agent_payload(
        train, inputs.payload, tuning_data=tuning
    )
    key = f"models/{job}/predictor"
    predictor.clone(str(resolve_key(tmp_path, key)))
    test = load_test_frame(tmp_path, inputs)
    score = float(predictor.evaluate(test)["accuracy"])
    columns = describe_columns(train.drop(columns=["event_id", "target"]))
    with factory.begin() as db:
        model_id = training.complete_job(
            db,
            job,
            FinishedTraining(
                name=predictor.model_best,
                model_path=key,
                feature_schema=columns,
                metrics=[
                    Metric(
                        dataset_part="test",
                        metric_name="accuracy",
                        metric_value=score,
                        is_primary=True,
                    )
                ],
            ),
        )
    with factory() as db:
        location = training.get_model(db, user, model_id).model_path
    loaded = TabularPredictor.load(str(resolve_key(tmp_path, location)))
    prediction = loaded.predict(test[["z", "a"]].iloc[:1]).iloc[0].item()
    with factory.begin() as db:
        history.record_prediction(
            db, user, model_id, PredictionResult(prediction=prediction)
        )
    with factory() as db:
        page = history.list_history(db, user, HistoryQuery())
        assert len(page.items) == 1 and page.items[0].prediction == prediction
        assert training.get_job(db, user, job).status == "completed"
        assert training.get_results(db, user, job)[1][0].metric_value == score
