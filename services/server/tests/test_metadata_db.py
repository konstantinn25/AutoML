"""Изолированная схема реального PostgreSQL, локальный Parquet и имитация модели."""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile

import jwt
import pandas as pd
import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from automl_core.facts import DatasetFacts, TaskType
from automl_core.training_request import TrainingRequest
from automl_db import chats, configurations, datasets, history, training
from automl_db.errors import Conflict, NotFound
from automl_db.models import Base, Dataset, DatasetProfile, Prediction
from automl_db.schemas import (
    FinishedTraining,
    HistoryQuery,
    Metric,
    PredictionResult,
    ProfileJob,
    SplitSpec,
)
from automl_db.session import session_factory
from automl_db.split_plan import Shuffle, SplitPlan
from data_analysis.dataset_analysis import profile_dataset
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from server.main import create_app
from server.settings import Settings
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker
from worker.prepare_split import run_split_job
from worker.profiling import run_profile_job
from worker.split_storage import (
    describe_columns,
    load_fit_frames,
    load_test_frame,
    prepare_files,
)
from worker.training_pipeline import run_training_job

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
        db,
        user,
        DatasetFacts(dataset_id=key, structure=structure, has_tuning_data=False),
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
    return configurations.save_draft(
        db, user, chat.id, REQUEST, goal="Оценить вероятность события"
    )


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
            Settings(jwt_secret=SecretStr(SECRET)),
            engine=engine,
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


def test_dialog_phase_migration(engine: Engine, factory: sessionmaker[Session]) -> None:
    """Обновление и откат сохраняют историю нескольких чатов одного датасета."""
    owner = _user(factory, "owner")
    with factory.begin() as db:
        _profile(db, owner, "data")
        for key in ("first", "second"):
            row = chats.open_chat(db, owner, key, "data")
            chats.save_messages(db, owner, row.id, row.revision, [{"content": key}])

    with engine.begin() as conn:
        cfg = Config(str(ROOT / "alembic.ini"))
        cfg.attributes["connection"] = conn
        command.downgrade(cfg, "0001")
        assert "phase" not in {
            c["name"] for c in sa.inspect(conn).get_columns("chat_sessions")
        }
        command.upgrade(cfg, "head")

    with factory.begin() as db:
        for key in ("first", "second"):
            row = chats.open_chat(db, owner, key, "data")
            assert row.phase is None
            assert chats.load_messages(db, owner, row.id) == [{"content": key}]


def test_dialog_phase_constraints(factory: sessionmaker[Session]) -> None:
    """Ограничения фаз действуют только для диалогов с указанной фазой."""
    owner = _user(factory, "owner")
    with factory.begin() as db:
        _profile(db, owner, "data")
        chats.open_chat(db, owner, "legacy", "data")
        row = chats.open_chat(db, owner, "active", "data")
        row.phase = "discussion"
        chat_id = row.id

    with factory.begin() as db:
        chat = chats.get_chat(db, owner, chat_id)
        assert chat.phase == "discussion"
        chat.phase = "config_ready"

    with pytest.raises(sa.exc.IntegrityError), factory.begin() as db:
        chats.open_chat(db, owner, "duplicate", "data").phase = "training"
    with pytest.raises(sa.exc.IntegrityError), factory.begin() as db:
        chats.get_chat(db, owner, chat_id).phase = "invalid"
    with pytest.raises(sa.exc.IntegrityError), factory.begin() as db:
        chats.open_chat(db, owner, "unbound").phase = "discussion"
    with factory() as db:
        assert chats.get_chat(db, owner, chat_id).phase == "config_ready"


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
        with pytest.raises(NotFound):
            training.get_results(db, other, job)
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
            assert client.delete("/api/v1/history", headers=headers).status_code == 401
        auth = _auth(uid)
        assert (
            client.delete("/api/v1/history?user_id=2", headers=auth).status_code == 422
        )
        assert client.get("/api/v1/history?limit=0", headers=auth).status_code == 422
        assert client.get("/api/v1/history?user_id=2", headers=auth).status_code == 422
        assert (
            client.get("/api/v1/history?date_from=2026-01-01", headers=auth).status_code
            == 422
        )
        assert (
            client.get("/api/v1/datasets/file1", headers=_auth(other)).status_code
            == 404
        )
        assert (
            client.get("/api/v1/datasets/file1", headers=auth).json()["profile_status"]
            == "ready"
        )
        assert (
            client.get("/api/v1/datasets/file1/profile", headers=auth).json()["train"]
            is None
        )
        page = client.get(
            "/api/v1/history",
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
                "/api/v1/history",
                params={"date_to": record.created_at.isoformat()},
                headers=auth,
            ).json()["total"]
            == 0
        )
        assert (
            client.get(
                "/api/v1/history", params={"model_id": models[1]}, headers=auth
            ).json()["total"]
            == 0
        )
        assert client.delete("/api/v1/history", headers=auth).json() == {
            "deleted_count": 2
        }
        assert client.delete("/api/v1/history", headers=auth).json() == {
            "deleted_count": 0
        }
        assert client.get("/api/v1/history", headers=_auth(other)).json()["total"] == 1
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
        assert (
            client.post(
                "/api/v1/chat", json={"dialog_id": "trial", "message": "x"}
            ).status_code
            == 401
        )
        session = client.post(
            "/api/v1/datasets/data/dialogs",
            params={"split_id": split},
            headers=_auth(user),
        ).json()
        sid = session["dialog_id"]
        result = client.post(
            "/api/v1/chat",
            json={"dialog_id": sid, "message": "Нужно обучить модель"},
            headers=_auth(user),
        )
        assert result.status_code == 200 and result.json()["awaiting_user"]
    llm = ScriptedChatModel(responses=[submit, AIMessage(content="Готово")])
    with _client(engine, llm) as client:
        data = client.post(
            "/api/v1/chat",
            json={"dialog_id": sid, "message": "Да"},
            headers=_auth(user),
        ).json()
        assert data["config"]["dataset_id"] == "data"
        cfg = data["configuration_id"]
        assert (
            client.post(
                f"/api/v1/configurations/{cfg}/confirm", headers=_auth(user)
            ).status_code
            == 204
        )
        assert (
            client.post(
                f"/api/v1/configurations/{cfg}/confirm", headers=_auth(user)
            ).status_code
            == 409
        )
    with factory.begin() as db:
        chat = chats.open_chat(db, user, sid)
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


@pytest.mark.parametrize(
    ("regression", "include_tables"), [(False, True), (False, False), (True, True)]
)
def test_real_autogluon_roundtrip(
    engine: Engine,
    factory: sessionmaker[Session],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    regression: bool,
    include_tables: bool,
) -> None:
    """Обучает маленький Predictor, повторно открывает каталог из БД и сохраняет прогноз."""
    from autogluon.tabular import TabularPredictor
    from automl_db.schemas import ForwardRequest
    from worker.prediction import predict_one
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
    if regression:
        raw["target"] = raw["z"] * 2.5 + raw["a"] + raw["event_id"] % 3
    task: TaskType = "regression" if regression else "binary"
    primary = "root_mean_squared_error" if regression else "accuracy"
    extra = "mean_absolute_error" if regression else "log_loss"
    spec = SplitSpec(
        target="target",
        problem_type=task,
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
        task_type=task,
        time_limit=25,
        extra_metrics=[extra],
        return_leaderboard=include_tables,
        return_feature_importance=include_tables,
        eval_metric=primary,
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

    model_id = run_training_job(factory, tmp_path, job)
    assert model_id is not None
    assert run_training_job(factory, tmp_path, job) is None

    with factory() as db:
        published = training.get_model(db, user, model_id)
        location = published.model_path

    assert location == f"models/{job}/predictor"
    loaded = TabularPredictor.load(str(resolve_key(tmp_path, location)))
    test = raw.iloc[150:]
    predictions = loaded.predict(test[["z", "a"]])
    if regression:
        errors = predictions - test["target"]
        score = float((errors**2).mean() ** 0.5)
    else:
        score = float((predictions == test["target"]).mean())
    prediction = predictions.iloc[0].item()
    forward_request = ForwardRequest(
        model_id=model_id,
        features={"a": int(test["a"].iloc[0]), "z": int(test["z"].iloc[0])},
        return_probabilities=not regression,
    )
    result = predict_one(tmp_path, published, forward_request)
    assert result.prediction == prediction
    with factory.begin() as db:
        history.record_prediction(db, user, model_id, result)

    with factory() as db:
        page = history.list_history(db, user, HistoryQuery())
        assert len(page.items) == 1 and page.items[0].prediction == prediction
        assert page.items[0].probabilities == result.probabilities
        assert training.get_job(db, user, job).status == "completed"
        _, metrics, stored = training.get_results(db, user, job)
        by_name = {m.metric_name: m for m in metrics}
        assert set(by_name) == {primary, extra}
        assert by_name[primary].is_primary
        assert by_name[primary].metric_value == pytest.approx(score)
        assert not by_name[extra].is_primary
        assert by_name[extra].metric_value >= 0
        if regression:
            assert by_name[extra].metric_value == pytest.approx(
                float(errors.abs().mean())
            )
        assert stored.report is not None
        assert "warnings" in stored.report
        assert ("leaderboard" in stored.report) == include_tables
        assert ("feature_importance" in stored.report) == include_tables
        if include_tables:
            assert stored.report["leaderboard"]
            assert stored.report["feature_importance"]

    with _client(engine) as client:
        response = client.get(f"/training/{job}/results", headers=_auth(user))
        assert response.status_code == 200
        data = response.json()
        assert data["model_id"] == model_id
        assert data["metrics"] == [m.model_dump(mode="json") for m in metrics]
        report = data["report"]
        assert bool(report["feature_importance"]) == include_tables
        assert bool(report["leaderboard"]) == include_tables
        analysis = report["error_analysis"]
        assert analysis["rows"] == len(test)
        if regression:
            assert analysis["bias"] == pytest.approx(float(errors.mean()))
            assert analysis["p90_absolute_error"] == pytest.approx(
                float(errors.abs().quantile(0.9))
            )
        else:
            assert analysis["error_rate"] == pytest.approx(1 - score)


def test_training_directory_conflict(
    factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """Занятый каталог приводит к отказу без перезаписи файлов."""
    user = _user(factory, "conflict")
    job = _job(factory, tmp_path, user, "existing")
    directory = tmp_path / "models" / str(job) / "predictor"
    directory.mkdir(parents=True)
    marker = directory / "marker.txt"
    marker.write_text("original", encoding="utf-8")

    with pytest.raises(FileExistsError):
        run_training_job(factory, tmp_path, job)

    assert marker.read_text(encoding="utf-8") == "original"
    assert run_training_job(factory, tmp_path, job) is None
    with factory() as db:
        status = training.get_job(db, user, job)
        assert status.status == "failed"
        assert (
            status.error_message
            == "Каталог запуска уже существует. Перезапись запрещена."
        )
        assert training.list_models(db, user) == []


def test_training_failure_message(
    factory: sessionmaker[Session], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Технические подробности ошибки обучения не попадают в БД."""
    from unittest.mock import Mock

    from worker import training_pipeline

    user = _user(factory, "failed_fit")
    job = _job(factory, tmp_path, user, "bad_fit")
    error = RuntimeError("private-row /private/data")
    monkeypatch.setattr(training_pipeline, "train_model", Mock(side_effect=error))
    with pytest.raises(RuntimeError) as caught:
        run_training_job(factory, tmp_path, job)
    assert caught.value is error
    with factory() as db:
        status = training.get_job(db, user, job)
        assert status.status == "failed"
        assert status.error_message == "Не удалось обучить модель AutoGluon."
        assert status.finished_at is not None
        assert training.list_models(db, user) == []


def test_training_publication_rollback(
    factory: sessionmaker[Session], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Сбой перед commit откатывает публикацию и сохраняет отказ отдельно."""
    from unittest.mock import Mock

    from worker import training_pipeline

    user = _user(factory, "rollback_fit")
    job = _job(factory, tmp_path, user, "rollback")
    predictor = Mock(path=tmp_path / "models" / str(job) / "predictor")
    predictor.predict.return_value = pd.Series([1, 0] * 15)
    monkeypatch.setattr(
        training_pipeline,
        "train_model",
        Mock(return_value=predictor),
    )
    evaluation = {"model": "RF", "metric": "accuracy", "value": 0.75}
    monkeypatch.setattr(
        training_pipeline, "evaluate_predictor", Mock(return_value=evaluation)
    )
    complete = training.complete_job

    def interrupt(db: Session, job_id: int, result: FinishedTraining) -> int:
        complete(db, job_id, result)
        raise RuntimeError("before commit")

    monkeypatch.setattr(training, "complete_job", interrupt)
    with pytest.raises(RuntimeError, match="before commit"):
        run_training_job(factory, tmp_path, job)
    with factory() as db:
        status = training.get_job(db, user, job)
        assert status.status == "failed"
        assert (
            status.error_message
            == "Не удалось сохранить результаты обучения в базе данных."
        )
        assert training.list_models(db, user) == []


def test_upload_dataset(
    engine: Engine, factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """Загружает CSV и ZIP, сверяет исходники и доступ двух владельцев."""
    owner = _user(factory, "uploader")
    other = _user(factory, "reader")
    auth = _auth(owner)
    raw = b"x;label\n3;1\n4;0\n"
    buf = BytesIO()
    with ZipFile(buf, "w") as archive:
        archive.writestr("a.csv", raw)
        archive.writestr("folder/b.csv", b"a,b\n1,2\n")
    settings = Settings(storage_root=tmp_path, jwt_secret=SecretStr(SECRET))
    with TestClient(
        create_app(settings, engine=engine, enqueue_profile=lambda _job: None)
    ) as client:
        for name, content in [("data.CSV", raw), ("batch.zip", buf.getvalue())]:
            response = client.post(
                "/api/v1/datasets",
                files={"file": (name, content)},
                headers=auth,
                data={"member": "a.csv"} if name.endswith(".zip") else {},
            )
            assert response.status_code == 201
            key = response.json()["dataset_id"]
            assert response.json() == {"dataset_id": key, "profile_status": "pending"}
            url = f"/api/v1/datasets/{key}"
            meta = client.get(url, headers=auth)
            assert meta.status_code == 200
            assert meta.json()["id"] == key
            assert meta.json()["size_bytes"] == len(content)
            assert meta.json()["original_name"] == name
            assert "source_path" not in meta.json()
            assert client.get(url, headers=_auth(other)).status_code == 404
            assert client.get(f"{url}/profile", headers=auth).status_code == 409
            with factory() as db:
                row = datasets.get_dataset(db, owner, key)
                assert (tmp_path / row.source_path).read_bytes() == content


def test_upload_rejected(
    engine: Engine, factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """Отказ до публикации не оставляет файла или записи о загрузке."""
    owner = _user(factory, "uploader")
    auth = _auth(owner)
    buf = BytesIO()
    with ZipFile(buf, "w") as archive:
        archive.writestr("readme.txt", "no tables")
    settings = Settings(storage_root=tmp_path, jwt_secret=SecretStr(SECRET))
    with TestClient(create_app(settings, engine=engine)) as client:
        files = {"file": ("sample.csv", b"x,y\n1,2")}
        assert client.post("/api/v1/datasets", files=files).status_code == 401
        assert client.post("/api/v1/datasets", headers=auth).status_code == 422
        for name, content in [
            ("empty.csv", b""),
            ("bad.csv", b"x,x\n1,2"),
            ("a.txt", b"x,y\n1,2"),
            ("bad.zip", b"broken"),
            ("empty.zip", buf.getvalue()),
        ]:
            response = client.post(
                "/api/v1/datasets", files={"file": (name, content)}, headers=auth
            )
            assert response.status_code == 400
        assert not list(tmp_path.iterdir())
        # Не удастся создать каталог для публикации. Вставка должна откатиться.
        (tmp_path / "datasets").write_text("occupied", encoding="utf-8")
        failed = client.post("/api/v1/datasets", files=files, headers=auth)
        assert failed.status_code == 503
        assert (tmp_path / "datasets").read_text(encoding="utf-8") == "occupied"
    with factory() as db:
        assert db.scalar(sa.select(sa.func.count()).select_from(Dataset)) == 0


@pytest.mark.parametrize("extension", ["csv", "zip"])
def test_profile_after_upload(
    engine: Engine, factory: sessionmaker[Session], tmp_path: Path, extension: str
) -> None:
    """Обработчик получает зафиксированную загрузку и публикует читаемый снимок."""
    owner = _user(factory, "owner")
    auth = _auth(owner)
    other = _auth(_user(factory, "second"))
    settings = Settings(storage_root=tmp_path, jwt_secret=SecretStr(SECRET))
    delivered: list[ProfileJob] = []

    def process(job: ProfileJob) -> None:
        delivered.append(ProfileJob.model_validate_json(job.model_dump_json()))
        run_profile_job(factory, tmp_path, delivered[0])

    raw = b"feature;label\n3;1\n4;0\n"
    if extension == "zip":
        buf = BytesIO()
        with ZipFile(buf, "w") as archive:
            archive.writestr("folder/only.csv", raw)
        raw = buf.getvalue()
    app = create_app(settings, engine=engine, enqueue_profile=process)
    with TestClient(app) as client:
        upload = client.post(
            "/api/v1/datasets",
            files={"file": (f"sample.{extension}", raw)},
            headers=auth,
        )
        assert upload.status_code == 201
        key = upload.json()["dataset_id"]
        assert upload.json()["profile_status"] == "pending"
        assert delivered == [ProfileJob(user_id=owner, dataset_id=key, sep=";")]
        url = f"/api/v1/datasets/{key}"
        assert client.get(url, headers=auth).json()["profile_status"] == "ready"
        assert client.get(f"{url}/profile", headers=other).status_code == 404

    # После перезапуска ни исходный файл, ни отправитель для чтения уже не нужны.
    with factory() as db:
        source = datasets.get_dataset(db, owner, key).source_path
    (tmp_path / source).unlink()
    with _client(engine) as client:
        result = client.get(f"{url}/profile", headers=auth)
        assert result.status_code == 200
        facts = DatasetFacts.model_validate(result.json())
        assert facts.dataset_id == facts.structure.dataset_version == key
        assert facts.train is None and facts.target is None
        assert facts.structure.scope == "structure"
        assert facts.structure.source_n_rows == 2
        assert set(facts.structure.columns) == {"feature", "label"}


def test_profile_zip(
    engine: Engine, factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """Проверяет выбор таблицы, изоляцию и конкурентную доставку одного задания."""
    owner = _user(factory, "owner")
    other = _user(factory, "second")
    auth = _auth(owner)
    pending: list[ProfileJob] = []
    settings = Settings(storage_root=tmp_path, jwt_secret=SecretStr(SECRET))
    app = create_app(settings, engine=engine, enqueue_profile=pending.append)
    buf = BytesIO()
    with ZipFile(buf, "w") as archive:
        archive.writestr("first.csv", b"a,b\n1,2")
        archive.writestr("folder/train.csv", b"x\ty\n1\t2\n3\t4")
    files = {"file": ("batch.zip", buf.getvalue())}
    with TestClient(app) as client:
        for member in ("", "absent.csv"):
            response = client.post(
                "/api/v1/datasets", files=files, data={"member": member}, headers=auth
            )
            assert response.status_code == 400
        assert not pending and not list(tmp_path.iterdir())
        response = client.post(
            "/api/v1/datasets",
            files=files,
            data={"member": "folder/train.csv"},
            headers=auth,
        )
        assert response.status_code == 201
        key = response.json()["dataset_id"]
        job = pending.pop()
        assert job.member == "folder/train.csv" and job.sep == "\t"
        url = f"/api/v1/datasets/{key}/profile"
        assert client.get(url, headers=auth).status_code == 409
        wrong_owner = job.model_copy(update={"user_id": other})
        with pytest.raises(NotFound):
            run_profile_job(factory, tmp_path, wrong_owner)
        with ThreadPoolExecutor(max_workers=2) as pool:
            calls = [
                pool.submit(run_profile_job, factory, tmp_path, job) for _ in range(2)
            ]
            assert sorted(call.result() for call in calls) == [False, True]
        assert not run_profile_job(factory, tmp_path, job)
        profile = client.get(url, headers=auth).json()["structure"]
        assert set(profile["columns"]) == {"x", "y"}
        assert profile["n_rows"] == 2
    with factory() as db:
        assert db.scalar(sa.select(sa.func.count()).select_from(DatasetProfile)) == 1


@pytest.mark.parametrize("failure", ["csv", "missing", "send"])
def test_profile_failure(
    engine: Engine, factory: sessionmaker[Session], tmp_path: Path, failure: str
) -> None:
    """Сбой после ответа 201 не оставляет ложного готового снимка."""
    owner = _user(factory, "owner")
    auth = _auth(owner)
    settings = Settings(storage_root=tmp_path, jwt_secret=SecretStr(SECRET))
    jobs: list[ProfileJob] = []

    def process(job: ProfileJob) -> None:
        jobs.append(job)
        if failure == "send":
            raise RuntimeError("private message")
        if failure == "missing":
            with factory() as db:
                key = datasets.get_dataset(db, owner, job.dataset_id).source_path
            (tmp_path / key).unlink()
        run_profile_job(factory, tmp_path, job)

    app = create_app(settings, engine=engine, enqueue_profile=process)
    raw = b"x,y\n1,2\n3,4,5\n" if failure == "csv" else b"x,y\n1,2\n"
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/datasets", files={"file": ("file.csv", raw)}, headers=auth
        )
        assert response.status_code == 201
        url = "/api/v1/datasets/" + response.json()["dataset_id"]
        meta = client.get(url, headers=auth).json()
        assert meta["profile_status"] == "failed"
        assert meta["error_message"] and "private message" not in meta["error_message"]
        assert str(tmp_path) not in meta["error_message"]
        assert client.get(f"{url}/profile", headers=auth).status_code == 409
        assert not run_profile_job(factory, tmp_path, jobs[0])
    with factory() as db:
        assert db.scalar(sa.select(sa.func.count()).select_from(DatasetProfile)) == 0


def test_split_job(factory: sessionmaker[Session], tmp_path: Path) -> None:
    """От зарегистрированного файла до конфигурации чата и чтения worker."""
    owner = _user(factory, "preparer")
    other = _user(factory, "reader")
    source = _source().drop(columns="event_id")
    source["a"] = ["x", "y", "z", "x"] * 25
    raw = source.to_csv(index=False).encode()
    with factory.begin() as db:
        row = datasets.register_dataset(db, owner, "data.csv", len(raw))
        key, path = row.id, tmp_path / row.source_path
    path.parent.mkdir(parents=True)
    path.write_bytes(raw)
    job = ProfileJob(user_id=owner, dataset_id=key, sep=",")
    assert run_profile_job(factory, tmp_path, job)
    plan = SplitPlan(
        target="label",
        problem_type="binary",
        features=["z", "a"],
        rule=Shuffle(method="stratified"),
    )
    with factory.begin() as db:
        chats.open_chat(db, owner, "preparation", key)
        sid = datasets.create_split(db, owner, key, plan.spec())
    with pytest.raises(NotFound):
        run_split_job(factory, tmp_path, other, sid)
    assert run_split_job(factory, tmp_path, owner, sid)
    assert not run_split_job(factory, tmp_path, owner, sid)
    request = TrainingRequest(target="label", task_type="binary", time_limit=60)
    with factory.begin() as db:
        saved = datasets.get_split(db, owner, sid)
        assert saved.status == "ready" and saved.split_params["excluded_rows"] == 0
        assert saved.split_params["source_rows"] == len(source)
        chat = chats.open_chat(db, owner, "preparation", key, sid)
        with pytest.raises(Conflict):
            configurations.save_draft(
                db, owner, chat.id, request.model_copy(update={"holdout_frac": 0.1})
            )
        cfg = configurations.save_draft(db, owner, chat.id, request)
        configurations.confirm_configuration(db, owner, cfg)
        training_id = training.create_job(db, owner, cfg, "test-inputs").job_id
        another = datasets.create_split(db, owner, key, plan.spec())
    assert run_split_job(factory, tmp_path, owner, another)
    with factory.begin() as db:
        assert training.claim_job(db, training_id)
        inputs = training.load_training_input(db, training_id)
        assert inputs.split_id == sid and inputs.has_tuning_data
    train, tuning = load_fit_frames(tmp_path, inputs)
    assert tuning is not None
    assert (len(train), len(tuning), inputs.files.test.rows) == (70, 10, 20)
    assert set(train) == {"a", "z", "label"}


def test_split_failed(factory: sessionmaker[Session], tmp_path: Path) -> None:
    """Пропавший исходник оставляет failed без публикации файлов и фактов."""
    owner = _user(factory, "preparer")
    plan = SplitPlan(
        target="label",
        problem_type="binary",
        features=["a"],
        rule=Shuffle(method="random"),
    )
    with factory.begin() as db:
        _profile(db, owner, "missing")
        sid = datasets.create_split(db, owner, "missing", plan.spec())
    with pytest.raises(ValueError):
        run_split_job(factory, tmp_path, owner, sid)
    with factory() as db:
        split = datasets.get_split(db, owner, sid)
        assert split.status == "failed" and split.error_message
        assert split.train_path is None
        with pytest.raises(Conflict):
            datasets.get_facts(db, owner, "missing", sid)
    assert not run_split_job(factory, tmp_path, owner, sid)


def test_dispatch_after_commit(factory: sessionmaker[Session], tmp_path: Path) -> None:
    """Подтверждает видимость задания из другой сессии в момент отправки."""
    from unittest.mock import Mock

    from automl_core.training_queue import TRAINING_TASK
    from automl_db.models import TrainingJob
    from server.training_dispatch import enqueue_training

    user = _user(factory, "dispatcher")
    sid = _prepare(factory, tmp_path, user, "dispatch")
    with factory.begin() as db:
        cid = _draft(db, user, "dispatch", sid)
        configurations.confirm_configuration(db, user, cid)

    def publish(
        name: str, *, kwargs: dict[str, int], task_id: str, retry: bool
    ) -> None:
        assert name == TRAINING_TASK and not retry
        with factory() as other:
            row = other.get(TrainingJob, kwargs["job_id"])
            assert row is not None and row.status == "pending"
            assert row.celery_task_id == task_id

    client = Mock()
    client.send_task.side_effect = publish
    first = enqueue_training(
        factory, client, user_id=user, configuration_id=cid, idempotency_key="start"
    )
    second = enqueue_training(
        factory, client, user_id=user, configuration_id=cid, idempotency_key="start"
    )
    assert first.created and not second.created
    assert first.job_id == second.job_id
    client.send_task.assert_called_once()


def test_recover_dispatch(factory: sessionmaker[Session], tmp_path: Path) -> None:
    """Два конкурирующих повтора после таймаута публикуют только одну копию."""
    from unittest.mock import Mock

    from server.training_dispatch import (
        DispatchUncertain,
        enqueue_training,
        redispatch_training,
    )

    owner = _user(factory, "recover")
    other = _user(factory, "other")
    sid = _prepare(factory, tmp_path, owner, "recover")
    with factory.begin() as db:
        cid = _draft(db, owner, "recover", sid)
        configurations.confirm_configuration(db, owner, cid)

    client = Mock()
    client.send_task.side_effect = TimeoutError()
    with pytest.raises(DispatchUncertain) as caught:
        enqueue_training(
            factory, client, user_id=owner, configuration_id=cid, idempotency_key="demo"
        )
    error = caught.value
    job = error.job_id

    def retry(user: int, task_id: str) -> bool:
        return redispatch_training(
            factory, client, user_id=user, job_id=job, expected_task_id=task_id
        )

    assert not retry(other, error.task_id)
    with pytest.raises(DispatchUncertain) as again:
        retry(owner, error.task_id)
    assert again.value.job_id == job and again.value.task_id != error.task_id
    client.send_task.side_effect = None
    assert not retry(owner, error.task_id)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(retry, [owner, owner], [again.value.task_id] * 2))
    assert sorted(results) == [False, True]
    assert client.send_task.call_count == 3
    latest = client.send_task.call_args.kwargs["task_id"]
    assert latest != again.value.task_id
    assert client.send_task.call_args.kwargs["kwargs"] == {"job_id": job}
    with factory.begin() as db:
        assert training.claim_job(db, job)
        assert not training.claim_job(db, job)
    assert not retry(owner, latest)
    with factory.begin() as db:
        training.fail_job(db, job, "Ошибка обучения")
    assert not retry(owner, latest)
    assert client.send_task.call_count == 3


def test_pending_job_guards(factory: sessionmaker[Session], tmp_path: Path) -> None:
    """Проверяет доступ к ожидающему заданию и отклонение неверных параметров."""
    owner = _user(factory, "owner")
    other = _user(factory, "other")
    job = _job(factory, tmp_path, owner, "pending")
    with factory.begin() as db:
        cfg = training.get_job(db, owner, job).configuration_id
        for key in ("   ", "x" * 129):
            with pytest.raises(ValueError, match="Ключ запроса"):
                training.create_job(db, owner, cfg, key)
        with pytest.raises(NotFound):
            training.get_job(db, other, job)
        with pytest.raises(NotFound):
            training.load_training_input(db, -1)
        with pytest.raises(Conflict, match="running"):
            training.load_training_input(db, job)
        with pytest.raises(Conflict, match="не опубликован"):
            training.get_results(db, owner, job)
        with pytest.raises(ValueError, match="причину"):
            training.fail_job(db, job, "  ", before_dispatch=True)
        assert training.get_job(db, owner, job).status == "pending"


@pytest.mark.parametrize(("old", "new"), [("", "b"), ("a", ""), ("a", "a")])
def test_invalid_attempt_ids(
    factory: sessionmaker[Session], old: str, new: str
) -> None:
    """Для повторной отправки требуются два разных непустых ID."""
    with factory() as db, pytest.raises(ValueError, match="ID попыток"):
        training.reserve_redispatch(db, 1, 1, old, new)


def test_wrong_dataset_in_payload(
    factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """Worker отказывается обучаться на данных чужой версии."""
    owner = _user(factory, "owner")
    job = _job(factory, tmp_path, owner, "original")
    with factory() as db:
        assert training.claim_job(db, job)
        cid = training.get_job(db, owner, job).configuration_id
        config = configurations.get_configuration(db, owner, cid)
        assert config.worker_payload is not None
        with db.no_autoflush:
            config.worker_payload = {**config.worker_payload, "dataset_id": "different"}
            with pytest.raises(Conflict, match="сохранённым данным"):
                training.load_training_input(db, job)


@pytest.mark.parametrize("wrong_schema", [True, False])
def test_reject_wrong_model(
    factory: sessionmaker[Session], tmp_path: Path, wrong_schema: bool
) -> None:
    """Чужой каталог и изменённый порядок признаков блокируют публикацию."""
    owner = _user(factory, "owner")
    job = _job(factory, tmp_path, owner, "model")
    with factory.begin() as db:
        assert training.claim_job(db, job)
        inputs = training.load_training_input(db, job)
        columns = [col for col in inputs.files.columns if col.name in {"a", "z"}]
        result = FinishedTraining(
            name="model",
            model_path=f"models/{job if wrong_schema else job + 1}/predictor",
            feature_schema=columns[::-1] if wrong_schema else columns,
            metrics=[
                Metric(dataset_part="test", metric_name="accuracy", metric_value=0.75)
            ],
        )
        with pytest.raises(
            ValueError, match="Схема признаков" if wrong_schema else "Каталог модели"
        ):
            training.complete_job(db, job, result)
        assert training.list_models(db, owner) == []
        assert training.get_job(db, owner, job).status == "running"


def test_timeout_after_delivery(factory: sessionmaker[Session], tmp_path: Path) -> None:
    """Потеря подтверждения после доставки не должна запускать второе обучение."""
    from unittest.mock import Mock

    from server.training_dispatch import (
        DispatchUncertain,
        enqueue_training,
        redispatch_training,
    )

    owner = _user(factory, "owner")
    sid = _prepare(factory, tmp_path, owner, "delivered")
    with factory.begin() as db:
        cid = _draft(db, owner, "delivered", sid)
        configurations.confirm_configuration(db, owner, cid)

    def deliver(_name: str, *, kwargs: dict[str, int], **_options: object) -> None:
        _finish(factory, tmp_path, kwargs["job_id"])
        raise TimeoutError("Нет подтверждения")

    client = Mock()
    client.send_task.side_effect = deliver
    with pytest.raises(DispatchUncertain) as caught:
        enqueue_training(
            factory, client, user_id=owner, configuration_id=cid, idempotency_key="demo"
        )
    error = caught.value
    assert not redispatch_training(
        factory,
        client,
        user_id=owner,
        job_id=error.job_id,
        expected_task_id=error.task_id,
    )
    client.send_task.assert_called_once()
    with factory() as db:
        assert training.get_job(db, owner, error.job_id).status == "completed"
        assert len(training.list_models(db, owner)) == 1


def test_training_status_owner(
    engine: Engine, factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """Чужой номер запуска не раскрывает его наличие или статус."""
    owner = _user(factory, "owner")
    other = _user(factory, "visitor")
    job = _job(factory, tmp_path, owner, "status")
    path = f"/training/{job}"
    with _client(engine) as client:
        response = client.get(path, headers=_auth(owner))
        assert response.status_code == 200
        assert response.json()["id"] == job
        assert response.json()["status"] == "pending"
        denied = client.get(path, headers=_auth(other))
        missing = client.get(f"/training/{job + 1}", headers=_auth(owner))
        assert denied.status_code == missing.status_code == 404
        assert denied.json() == missing.json()
        assert client.get(path, headers=_auth(owner, seconds=-60)).status_code == 401
        _finish(factory, tmp_path, job)
        assert client.get(path, headers=_auth(owner)).json()["status"] == "completed"


def test_training_start_api(
    engine: Engine,
    factory: sessionmaker[Session],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Настоящие JWT и PostgreSQL, подменена только отправка в Celery."""
    from unittest.mock import MagicMock

    from automl_core.training_queue import TRAINING_TASK
    from server.api import training as routes

    broker = MagicMock()
    monkeypatch.setattr(routes, "create_celery_client", lambda: broker)
    owner = _user(factory, "starter")
    other = _user(factory, "other")
    sid = _prepare(factory, tmp_path, owner, "start")
    with factory.begin() as db:
        cid = _draft(db, owner, "start", sid)
    body = {"configuration_id": cid}
    headers = {**_auth(owner), "Idempotency-Key": "first"}
    with _client(engine) as client:
        assert client.post("/training", json=body, headers=headers).status_code == 409
        with factory.begin() as db:
            configurations.confirm_configuration(db, owner, cid)
        denied = client.post(
            "/training", json=body, headers={**headers, **_auth(other)}
        )
        assert denied.status_code == 404
        broker.send_task.assert_not_called()

        first = client.post("/training", json=body, headers=headers)
        assert first.status_code == 202
        job = first.json()["job_id"]
        assert first.json() == {"job_id": job, "created": True}
        assert first.headers["location"] == f"/training/{job}"
        assert (
            client.get(first.headers["location"], headers=headers).json()["status"]
            == "pending"
        )
        repeat = client.post("/training", json=body, headers=headers)
        assert repeat.status_code == 200
        assert repeat.json() == {"job_id": job, "created": False}
        broker.send_task.assert_called_once()
        assert broker.send_task.call_args.args == (TRAINING_TASK,)
        assert broker.send_task.call_args.kwargs["kwargs"] == {"job_id": job}

        broker.send_task.side_effect = TimeoutError("private-error")
        headers["Idempotency-Key"] = "second"
        failed = client.post("/training", json=body, headers=headers)
        assert failed.status_code == 503
        assert "private-error" not in failed.text
        pending = failed.json()["detail"]["job_id"]
        assert pending != job
        assert failed.headers["location"] == f"/training/{pending}"
        assert (
            client.get(f"/training/{pending}", headers=headers).json()["status"]
            == "pending"
        )
        again = client.post("/training", json=body, headers=headers)
        assert again.json() == {"job_id": pending, "created": False}
        assert broker.send_task.call_count == 2


def test_training_results_owner(
    engine: Engine, factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """Результаты видны только владельцу и только после публикации."""
    owner = _user(factory, "author")
    other = _user(factory, "reader")
    job = _job(factory, tmp_path, owner, "results")
    path = f"/training/{job}/results"
    headers = _auth(owner)
    with _client(engine) as client:
        assert client.get(path, headers=headers).status_code == 409
        model = _finish(factory, tmp_path, job)
        denied = client.get(path, headers=_auth(other))
        missing = client.get(f"/training/{job + 1}/results", headers=headers)
        assert denied.status_code == missing.status_code == 404
        assert denied.json() == missing.json()
        response = client.get(path, headers=headers)
        assert response.status_code == 200
        data = response.json()
        assert data["job_id"] == job
        assert data["model_id"] == model
        assert data["model_name"] == "demo"
        assert data["report"]["error_analysis"] is None
        assert "model_path" not in data and "celery_task_id" not in data


def test_training_results_unpublished(
    engine: Engine, factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """Во время обучения и после сбоя нет опубликованного результата."""
    owner = _user(factory, "runner")
    job = _job(factory, tmp_path, owner, "unpublished")
    path = f"/training/{job}/results"
    headers = _auth(owner)
    with factory.begin() as db:
        assert training.claim_job(db, job)
    with _client(engine) as client:
        assert client.get(path, headers=headers).status_code == 409
        with factory.begin() as db:
            training.fail_job(db, job, "Обучение прервано")
        assert client.get(path, headers=headers).status_code == 409
        status = client.get(f"/training/{job}", headers=headers).json()
        assert status["status"] == "failed"
        assert status["error_message"] == "Обучение прервано"


def test_models_owner(
    engine: Engine, factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """Проверяет публикацию, изоляцию пользователей и связь модели с отчётом."""
    owner = _user(factory, "model_owner")
    other = _user(factory, "another_owner")
    headers = _auth(owner)
    job = _job(factory, tmp_path, owner, "first")
    with _client(engine) as client:
        empty = client.get("/models", headers=headers)
        assert empty.status_code == 200 and empty.json() == []
        first = _finish(factory, tmp_path, job)
        with factory.begin() as db:
            cfg = training.get_job(db, owner, job).configuration_id
            next_job = training.create_job(db, owner, cfg, "again").job_id
        second = _finish(factory, tmp_path, next_job)
        foreign = _finish(factory, tmp_path, _job(factory, tmp_path, other, "foreign"))
        response = client.get(f"/models?user_id={other}", headers=headers)
        assert response.status_code == 200
        models = response.json()
        assert [(m["model_id"], m["job_id"]) for m in models] == [
            (second, next_job),
            (first, job),
        ]
        assert [c["name"] for c in models[0]["feature_schema"]] == ["z", "a"]
        report = client.get(f"/training/{models[0]['job_id']}/results", headers=headers)
        assert report.json()["model_id"] == second
        theirs = client.get("/models", headers=_auth(other))
        assert [m["model_id"] for m in theirs.json()] == [foreign]
        assert (
            client.get("/models", headers=_auth(owner, seconds=-60)).status_code == 401
        )


def test_training_partial_leaderboard(
    factory: sessionmaker[Session], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Если нет score_val, сохраняется только исходная метрика для test."""
    from unittest.mock import Mock

    from worker import training_pipeline

    owner = _user(factory, "partial")
    job = _job(factory, tmp_path, owner, "partial")
    predictor = Mock(path=tmp_path / "models" / str(job) / "predictor")
    predictor.predict.return_value = pd.Series([1, 0] * 15)
    convert = predictor.eval_metric.convert_score_to_original
    convert.side_effect = lambda scores: -scores
    table = pd.DataFrame({"model": ["RF"], "score_test": [-0.25]})
    evaluation = {
        "model": "RF",
        "metric": "log_loss",
        "value": 0.25,
        "leaderboard": table,
    }
    monkeypatch.setattr(training_pipeline, "train_model", Mock(return_value=predictor))
    monkeypatch.setattr(
        training_pipeline, "evaluate_predictor", Mock(return_value=evaluation)
    )

    mid = run_training_job(factory, tmp_path, job)
    with factory() as db:
        model, _, stored = training.get_results(db, owner, job)
        assert model.id == mid
        assert stored.report is not None
        assert stored.report["leaderboard"] == [{"model": "RF", "score_test": 0.25}]
    convert.assert_called_once()
    assert table["score_test"].tolist() == [-0.25]


def test_forward_owner(
    engine: Engine,
    factory: sessionmaker[Session],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Только успешный прогноз владельца попадает в его историю."""
    from unittest.mock import MagicMock

    from celery import exceptions
    from server.api import forward

    owner = _user(factory, "forecast")
    other = _user(factory, "outsider")
    model_id = _finish(factory, tmp_path, _job(factory, tmp_path, owner, "forecast"))
    body = {
        "model_id": model_id,
        "features": {"z": 6, "a": 3},
        "return_probabilities": True,
    }
    broker = MagicMock()
    monkeypatch.setattr(forward, "create_celery_client", lambda: broker)
    with _client(engine) as client:
        assert (
            client.post("/forward", json=body, headers=_auth(other)).status_code == 404
        )
        broker.send_task.assert_not_called()
        result = broker.send_task.return_value.get
        prediction = {
            "prediction": 1,
            "probabilities": [
                {"label": 0, "probability": 0.1},
                {"label": 1, "probability": 0.9},
            ],
        }
        result.side_effect = [
            exceptions.TimeoutError(),
            {"error": "invalid_features"},
            {"error": "not_found"},
            prediction,
        ]
        for code in (504, 422, 404):
            assert (
                client.post("/forward", json=body, headers=_auth(owner)).status_code
                == code
            )
        assert client.get("/history", headers=_auth(owner)).json()["total"] == 0
        response = client.post("/forward", json=body, headers=_auth(owner))
        assert response.status_code == 200
        assert response.json() == {"model_id": model_id, **prediction}
        page = client.get("/history", headers=_auth(owner)).json()
        assert page["total"] == 1
        item = page["items"][0]
        assert item["model_id"] == model_id
        assert item["probabilities"] == prediction["probabilities"]
        assert item["prediction"] == 1
        assert "features" not in item
        assert client.get("/history", headers=_auth(other)).json()["total"] == 0


def test_history_bounds(engine: Engine, factory: sessionmaker[Session]) -> None:
    """Слишком большие числа отклоняются до выполнения запроса истории."""
    headers = _auth(_user(factory, "bounds"))
    with _client(engine) as client:
        for field in ("offset", "model_id"):
            valid = client.get("/history", params={field: 2**63 - 1}, headers=headers)
            assert valid.status_code == 200
            assert valid.json()["items"] == []
            response = client.get("/history", params={field: 2**63}, headers=headers)
            assert response.status_code == 422


@pytest.mark.parametrize("failed", [False, True])
def test_web_training_dispatch(
    engine: Engine,
    factory: sessionmaker[Session],
    failed: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Вход, CSV, разбиение и запуск задания из веб-диалога с реальной БД."""
    import re
    from unittest.mock import MagicMock

    from automl_core.training_queue import TRAINING_TASK
    from server.service import worker

    broker = MagicMock()
    monkeypatch.setattr(worker, "create_celery_client", lambda: broker)
    llm = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "task",
                        "name": "submit_task",
                        "args": {"target": "label", "problem_type": "binary"},
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "config",
                        "name": "submit_config",
                        "args": {"target": "label", "task_type": "binary"},
                    }
                ],
            ),
        ]
    )
    settings = Settings(
        storage_root=tmp_path,
        jwt_secret=SecretStr(SECRET),
        auth_username="web_demo",
        auth_password=SecretStr("test-only"),
    )
    credentials = {"username": "web_demo", "password": "test-only"}
    raw = "z,a,label\n" + "".join(
        f"{i % 7},{i % 9},{int(i % 9 + i % 7 > 6)}\n" for i in range(180)
    )
    with TestClient(create_app(settings, engine=engine, llm=llm)) as client:
        token = client.post("/api/v1/token", json=credentials).json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        assert client.post("/login", data=credentials).status_code == 200
        upload = client.post("/chat/dialogs", files={"file": ("demo.csv", raw)})
        match = re.search(r"/chat/dialogs/([0-9a-f-]{36})", upload.text)
        assert match
        path = match.group(0)
        assert (
            client.post(
                path + "/messages", data={"message": "Классификация"}
            ).status_code
            == 200
        )
        assert "Конфигурация готова" in client.post(path + "/confirm-task").text
        launched = client.post(path + "/launch-training")
        broker.send_task.assert_called_once()
        assert broker.send_task.call_args.args == (TRAINING_TASK,)
        job_id = broker.send_task.call_args.kwargs["kwargs"]["job_id"]
        assert f"Задание №{job_id}" in launched.text
        assert (
            client.get(f"/training/{job_id}", headers=headers).json()["status"]
            == "pending"
        )
        assert (
            client.post(
                f"/api/v1/chat/{match[1]}/launch-training", headers=headers
            ).status_code
            == 409
        )
        broker.send_task.assert_called_once()

        card = path + "/training"
        assert "Задание в очереди" in launched.text
        assert 'hx-trigger="every 3s"' in client.get(card).text
        if failed:
            with factory.begin() as db:
                assert training.claim_job(db, job_id)
            assert "Выполняется обучение" in client.get(card).text
            with factory.begin() as db:
                training.fail_job(db, job_id, "Ошибка <fit>")
            expected = "Ошибка &lt;fit&gt;"
        else:
            model_id = _finish(factory, tmp_path, job_id)
            expected = "Обучение завершено"
            result = client.get(card).text
            assert "demo" in result and f"№{model_id}" in result
            assert "accuracy" in result and "0.75" in result

        final = client.get(card)
        assert expected in final.text and "hx-trigger" not in final.text
        assert expected in client.get("/chat", params={"dialog": match[1]}).text
        other = _user(factory, "outsider")
        client.cookies.clear()
        assert client.get(card, follow_redirects=False).status_code == 303
        client.cookies.set(
            "automl_access_token", _auth(other)["Authorization"].split()[1]
        )
        assert client.get(card).status_code == 403
