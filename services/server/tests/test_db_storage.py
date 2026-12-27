"""Интеграционные тесты хранилищ на PostgreSQL и диалога в режиме БД."""

import asyncio
from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

import pandas as pd
import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from automl_core.facts import DatasetFacts
from automl_core.training_request import TrainingRequest
from automl_db import chats, configurations
from automl_db.datasets import (
    create_split,
    get_split,
    publish_structure,
    register_dataset,
    start_profile,
)
from automl_db.session import session_factory
from automl_db.split_plan import Shuffle, SplitPlan
from data_analysis.dataset_analysis import profile_dataset
from langchain_core.messages import AIMessage
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from server.service.dialog import DialogService
from server.service.errors import DialogOwnershipError, InvalidDialogStateError
from server.service.graphs import FreshGraphBuilder
from server.service.prepare import DbSplitPreparer
from server.service.worker import WorkerStub
from server.storage.datasets import DbDatasetStore
from server.storage.dialogs import DbDialogStore
from server.storage.messages import DbMessagesStore
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker
from worker.prepare_split import run_split_job

from tests.conftest import ScriptedChatModel

pytestmark = pytest.mark.integration
SECRET = uuid4().hex + uuid4().hex
ROOT = Path(__file__).resolve().parents[3]

_SUBMIT_TASK = AIMessage(
    content="",
    tool_calls=[
        {
            "name": "submit_task",
            "args": {"target": "label", "problem_type": "binary"},
            "id": "task1",
        }
    ],
)

_SPEC = SplitPlan(
    target="label",
    problem_type="binary",
    features=["a"],
    rule=Shuffle(method="stratified", seed=17),
).spec()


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
        _ = conn.execute(sa.schema.CreateSchema(name))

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
            _ = conn.execute(sa.schema.DropSchema(name, cascade=True))

        admin.dispose()


@pytest.fixture()
def factory(engine: Engine) -> sessionmaker[Session]:
    """Фабрика коротких транзакций теста."""
    return session_factory(engine)


def _user(factory: sessionmaker[Session], name: str) -> int:
    """Регистрирует пользователя и возвращает его номер."""
    with factory.begin() as db:
        return chats.create_user(db, name, "test-hash")


def _ready_dataset(
    factory: sessionmaker[Session], root: Path, user: int, key: str
) -> None:
    """Регистрирует загрузку с разделителем и публикует структурный профиль."""
    source = pd.DataFrame({"a": range(100), "label": [0, 1] * 50})
    raw = source.to_csv(index=False).encode()

    with factory.begin() as db:
        row = register_dataset(db, user, "data.csv", len(raw), dataset_id=key, sep=",")

        _ = start_profile(db, user, key)

        publish_structure(
            db,
            user,
            DatasetFacts(
                dataset_id=key,
                structure=profile_dataset(
                    source, scope="structure", dataset_version=key
                ),
                has_tuning_data=False,
            ),
        )

    path = root / row.source_path
    path.parent.mkdir(parents=True)

    _ = path.write_bytes(raw)


def _prepared_split(
    factory: sessionmaker[Session], root: Path, user: int, key: str
) -> int:
    """Готовит и публикует одну версию выборок, возвращает её номер."""
    _ready_dataset(factory, root, user, key)
    with factory.begin() as db:
        split_id = create_split(db, user, key, _SPEC)

    assert run_split_job(factory, root, user, split_id)

    return split_id


def test_dialog_store_roundtrip(factory: sessionmaker[Session]) -> None:
    """Диалоги БД: создание пары, повтор, чтение, смена фазы."""
    store = DbDialogStore()
    user = _user(factory, "u")

    with factory.begin() as db:
        _ = register_dataset(db, user, "data.csv", 128, dataset_id="s1")

    with factory.begin() as db:
        created = store.get_or_create(db, user, "s1")

    with factory.begin() as db:
        again = store.get_or_create(db, user, "s1")

    assert again.dialog_id == created.dialog_id

    with factory.begin() as db:
        loaded = store.get(db, created.dialog_id)
    assert loaded is not None
    assert (loaded.user_id, loaded.dataset_id, loaded.status) == (
        user,
        "s1",
        "discussion",
    )

    with factory.begin() as db:
        updated = store.update_status(db, created.dialog_id, "configuring")
    assert updated.status == "configuring"

    with pytest.raises(KeyError), factory.begin() as db:
        _ = store.update_status(db, "missing", "configuring")


def test_dialog_store_keeps_ui_phases(factory: sessionmaker[Session]) -> None:
    """Фазы интерфейса config_ready и training сохраняются и читаются из БД."""
    store = DbDialogStore()
    user = _user(factory, "u")

    with factory.begin() as db:
        _ = register_dataset(db, user, "data.csv", 128, dataset_id="ph")

    with factory.begin() as db:
        created = store.get_or_create(db, user, "ph")

    for status in ("config_ready", "training", "configuring"):
        with factory.begin() as db:
            updated = store.update_status(db, created.dialog_id, status)

        assert updated.status == status

        with factory.begin() as db:
            loaded = store.get(db, created.dialog_id)

        assert loaded is not None
        assert loaded.status == status


def test_dialog_store_lists_owner_dialogs_in_order(
    factory: sessionmaker[Session],
) -> None:
    """Список диалогов БД фильтруется по владельцу и хранит порядок создания."""
    store = DbDialogStore()
    user = _user(factory, "u")
    stranger = _user(factory, "other")

    with factory.begin() as db:
        _ = register_dataset(db, user, "data.csv", 128, dataset_id="first")
        _ = register_dataset(db, stranger, "data.csv", 128, dataset_id="foreign")
        _ = register_dataset(db, user, "data.csv", 128, dataset_id="second")

    with factory.begin() as db:
        first = store.get_or_create(db, user, "first")

    with factory.begin() as db:
        second = store.get_or_create(db, user, "second")

    with factory.begin() as db:
        _ = store.get_or_create(db, stranger, "foreign")

    with factory.begin() as db:
        dialogs = store.list_for_user(db, user)

    assert [record.dialog_id for record in dialogs] == [
        first.dialog_id,
        second.dialog_id,
    ]
    assert [record.dataset_id for record in dialogs] == ["first", "second"]


def test_chat_store_saves_history_and_draft(
    factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """История БД читается обратно, черновик подтверждается после сохранения"""
    messages_store = DbMessagesStore()
    dialogs = DbDialogStore()

    user = _user(factory, "u")
    split = _prepared_split(factory, tmp_path, user, "c1")

    with factory.begin() as db:
        session = dialogs.get_or_create(db, user, "c1", split_id=split)

    with factory.begin() as db:
        config_id = messages_store.save(
            db,
            user,
            session.dialog_id,
            [AIMessage(content="Вопрос?")],
            draft=TrainingRequest(target="label", task_type="binary", time_limit=60),
        )
    assert config_id is not None

    with factory.begin() as db:
        history = messages_store.load_history(db, user, session.dialog_id)
    assert [str(message.content) for message in history] == ["Вопрос?"]

    with factory.begin() as db:
        configurations.confirm_configuration(db, user, config_id)
        assert configurations.get_configuration(db, user, config_id).status == (
            "confirmed"
        )

    other = _user(factory, "other")
    with pytest.raises(LookupError), factory.begin() as db:
        _ = dialogs.get_or_create(db, other, "c1")

    with factory.begin() as db:
        assert messages_store.load_history(db, other, session.dialog_id) == []
        with pytest.raises(LookupError):
            _ = messages_store.save(db, other, session.dialog_id, [])


def test_dataset_store_reads_owner_facts(
    factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """Датасеты БД: факты владельца, чужой доступ и путь исходника на томе"""
    store = DbDatasetStore(tmp_path)
    user = _user(factory, "u")

    _ready_dataset(factory, tmp_path, user, "d1")

    with factory.begin() as db:
        record = store.get(db, "d1", user)

    assert record is not None
    assert record.owner_id == user
    assert record.facts.train is None
    assert record.raw_data_path is not None and record.raw_data_path.is_file()

    with factory.begin() as db:
        assert store.get(db, "d1", user + 1) is None
        assert store.get(db, "absent", user) is None


def test_dialog_db_flow_prepares_split(
    factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """Двухфазный цикл в режиме БД: постановка, подтверждение и публикация split"""
    user = _user(factory, "u")
    _ready_dataset(factory, tmp_path, user, "flow")

    dialog = DialogService(
        messages=DbMessagesStore(),
        dialogs=DbDialogStore(),
        datasets=DbDatasetStore(tmp_path),
        graphs=FreshGraphBuilder(
            lambda: ScriptedChatModel(responses=[_SUBMIT_TASK]), 8
        ),
        preparer=DbSplitPreparer(factory, tmp_path).prepare,
        worker=WorkerStub(),
    )

    with factory.begin() as db:
        session = dialog.start_dialog(db, user, "flow")
    assert session.status == "discussion"

    with pytest.raises(InvalidDialogStateError):
        _ = asyncio.run(dialog.confirm_task(factory, session.dialog_id, user))

    result = asyncio.run(
        dialog.run_turn(factory, session.dialog_id, user, "Поставь задачу")
    )
    assert result.task is not None and result.task.target == "label"

    with pytest.raises(DialogOwnershipError):
        _ = asyncio.run(dialog.confirm_task(factory, session.dialog_id, user + 1))

    updated = asyncio.run(dialog.confirm_task(factory, session.dialog_id, user))
    assert updated.status == "configuring"
    assert updated.split_id is not None

    with factory.begin() as db:
        split = get_split(db, user, updated.split_id)
        assert split.status == "ready"

        record = DbDatasetStore(tmp_path).get(
            db, "flow", user, split_id=updated.split_id
        )

    assert record is not None and record.facts.train is not None


def test_dialog_db_flow_rejects_unprepared_profile(
    factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """Старт сессии без готового структурного профиля отклоняется."""
    from server.service.errors import DatasetNotReadyError

    user = _user(factory, "u")
    with factory.begin() as db:
        _ = register_dataset(db, user, "data.csv", 128, dataset_id="raw")

    dialog = DialogService(
        messages=DbMessagesStore(),
        dialogs=DbDialogStore(),
        datasets=DbDatasetStore(tmp_path),
        graphs=FreshGraphBuilder(
            lambda: ScriptedChatModel(responses=[_SUBMIT_TASK]), 8
        ),
        preparer=DbSplitPreparer(factory, tmp_path).prepare,
        worker=WorkerStub(),
    )

    with factory.begin() as db, pytest.raises(DatasetNotReadyError):
        _ = dialog.start_dialog(db, user, "raw")


def test_run_split_job_rejects_repeated_delivery(
    factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """Повторная доставка задания не публикует выборки второй раз."""
    user = _user(factory, "u")
    split = _prepared_split(factory, tmp_path, user, "again")

    assert not run_split_job(factory, tmp_path, user, split)
