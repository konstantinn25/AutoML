"""Декларативные модели общего хранилища PostgreSQL."""

from datetime import datetime

import sqlalchemy as sa
from pydantic import JsonValue
from sqlalchemy.dialects.postgresql import JSON, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Общие метаданные для ORM и Alembic."""

    metadata = sa.MetaData(
        naming_convention={
            "pk": "pk_%(table_name)s",
            "fk": "fk_%(table_name)s_%(column_0_name)s",
            "uq": "uq_%(table_name)s_%(column_0_name)s",
        }
    )


class User(Base):
    """Учётная запись."""

    __tablename__ = "users"
    __table_args__ = (
        sa.CheckConstraint("length(trim(login)) > 0", name="ck_users_login"),
        sa.CheckConstraint("length(password_hash) > 0", name="ck_users_password_hash"),
    )

    id: Mapped[int] = mapped_column(sa.BigInteger, sa.Identity(), primary_key=True)
    login: Mapped[str] = mapped_column(sa.String(128), unique=True)
    password_hash: Mapped[str] = mapped_column(sa.Text)
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True), server_default=sa.text("CURRENT_TIMESTAMP")
    )


class Dataset(Base):
    """Исходная загрузка."""

    __tablename__ = "datasets"
    __table_args__ = (
        sa.CheckConstraint("length(trim(id)) > 0", name="ck_datasets_id"),
        sa.CheckConstraint(
            "length(original_name) > 0", name="ck_datasets_original_name"
        ),
        sa.CheckConstraint("length(source_path) > 0", name="ck_datasets_source_path"),
        sa.CheckConstraint("size_bytes > 0", name="ck_datasets_size_bytes"),
        sa.CheckConstraint(
            "profile_status IN ('pending', 'running', 'ready', 'failed')",
            name="ck_datasets_profile_status",
        ),
        sa.UniqueConstraint("id", "user_id", name="uq_datasets_owner"),
        sa.CheckConstraint(
            "sep IS NULL OR sep IN (',', ';', chr(9))",
            name="ck_datasets_sep",
        ),
        sa.CheckConstraint(
            (
                "(profile_status = 'failed'"
                " AND error_message IS NOT NULL"
                " AND length(trim(error_message)) > 0)"
                " OR (profile_status <> 'failed'"
                " AND error_message IS NULL)"
            ),
            name="ck_datasets_error",
        ),
        sa.Index(
            "ix_datasets_user_time", "user_id", sa.desc("created_at"), sa.desc("id")
        ),
    )

    id: Mapped[str] = mapped_column(sa.String(128), primary_key=True)
    user_id: Mapped[int] = mapped_column(sa.BigInteger, sa.ForeignKey("users.id"))
    original_name: Mapped[str] = mapped_column(sa.Text)
    source_path: Mapped[str] = mapped_column(sa.Text, unique=True)
    size_bytes: Mapped[int] = mapped_column(sa.BigInteger)
    sep: Mapped[str | None] = mapped_column(sa.String(1))
    member: Mapped[str | None] = mapped_column(sa.Text)
    profile_status: Mapped[str] = mapped_column(
        sa.String(12), server_default=sa.text("'pending'")
    )
    error_message: Mapped[str | None] = mapped_column(sa.Text)
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True), server_default=sa.text("CURRENT_TIMESTAMP")
    )


class DatasetSplit(Base):
    """Версия подготовленных выборок."""

    __tablename__ = "dataset_splits"
    __table_args__ = (
        sa.CheckConstraint("length(trim(target)) > 0", name="ck_dataset_splits_target"),
        sa.CheckConstraint(
            "problem_type IN ('binary', 'multiclass', 'regression')",
            name="ck_dataset_splits_problem_type",
        ),
        sa.CheckConstraint(
            "method IN ('random', 'stratified', 'group', 'time')",
            name="ck_dataset_splits_method",
        ),
        sa.CheckConstraint(
            "jsonb_typeof(split_params) = 'object'",
            name="ck_dataset_splits_split_params",
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'running', 'ready', 'failed')",
            name="ck_dataset_splits_status",
        ),
        sa.UniqueConstraint("dataset_id", "id", name="uq_split_dataset"),
        sa.CheckConstraint(
            (
                "(status = 'failed'"
                " AND error_message IS NOT NULL"
                " AND length(trim(error_message)) > 0)"
                " OR (status <> 'failed'"
                " AND error_message IS NULL)"
            ),
            name="ck_split_error",
        ),
        sa.CheckConstraint(
            (
                "(status = 'ready'"
                " AND train_path IS NOT NULL"
                " AND length(train_path) > 0"
                " AND test_path IS NOT NULL"
                " AND length(test_path) > 0"
                " AND train_path <> test_path"
                " AND train_rows IS NOT NULL"
                " AND train_rows > 0"
                " AND test_rows IS NOT NULL"
                " AND test_rows > 0"
                " AND train_fingerprint IS NOT NULL"
                " AND length(train_fingerprint) = 64"
                " AND column_schema IS NOT NULL"
                " AND jsonb_typeof(column_schema) = 'array'"
                " AND jsonb_array_length(column_schema) > 0"
                " AND ((validation_path IS NULL"
                " AND validation_rows IS NULL)"
                " OR (validation_path IS NOT NULL"
                " AND length(validation_path) > 0"
                " AND validation_rows IS NOT NULL"
                " AND validation_rows > 0"
                " AND validation_path <> train_path"
                " AND validation_path <> test_path)))"
                " OR (status <> 'ready'"
                " AND train_path IS NULL"
                " AND test_path IS NULL"
                " AND validation_path IS NULL"
                " AND train_rows IS NULL"
                " AND test_rows IS NULL"
                " AND validation_rows IS NULL"
                " AND train_fingerprint IS NULL"
                " AND column_schema IS NULL)"
            ),
            name="ck_split_publication",
        ),
    )

    id: Mapped[int] = mapped_column(sa.BigInteger, sa.Identity(), primary_key=True)
    dataset_id: Mapped[str] = mapped_column(
        sa.String(128), sa.ForeignKey("datasets.id")
    )
    target: Mapped[str] = mapped_column(sa.Text)
    problem_type: Mapped[str] = mapped_column(sa.String(16))
    method: Mapped[str] = mapped_column(sa.String(16))
    split_params: Mapped[dict[str, JsonValue]] = mapped_column(JSONB(none_as_null=True))
    status: Mapped[str] = mapped_column(
        sa.String(12), server_default=sa.text("'pending'")
    )
    train_path: Mapped[str | None] = mapped_column(sa.Text)
    validation_path: Mapped[str | None] = mapped_column(sa.Text)
    test_path: Mapped[str | None] = mapped_column(sa.Text)
    train_rows: Mapped[int | None] = mapped_column(sa.BigInteger)
    validation_rows: Mapped[int | None] = mapped_column(sa.BigInteger)
    test_rows: Mapped[int | None] = mapped_column(sa.BigInteger)
    train_fingerprint: Mapped[str | None] = mapped_column(sa.String(64))
    column_schema: Mapped[list[dict[str, JsonValue]] | None] = mapped_column(
        JSONB(none_as_null=True)
    )
    error_message: Mapped[str | None] = mapped_column(sa.Text)
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True), server_default=sa.text("CURRENT_TIMESTAMP")
    )


class DatasetProfile(Base):
    """Снимок структуры или фактов train."""

    __tablename__ = "dataset_profiles"
    __table_args__ = (
        sa.CheckConstraint(
            "schema_version > 0", name="ck_dataset_profiles_schema_version"
        ),
        sa.CheckConstraint(
            "json_typeof(facts) = 'object'", name="ck_dataset_profiles_facts"
        ),
        sa.ForeignKeyConstraint(
            ["dataset_id", "split_id"],
            ["dataset_splits.dataset_id", "dataset_splits.id"],
            name="fk_profile_split",
        ),
        sa.UniqueConstraint("dataset_id", "split_id", name="uq_profile_split"),
        sa.Index(
            "uq_profile_structure",
            "dataset_id",
            unique=True,
            postgresql_where=sa.text("split_id IS NULL"),
        ),
    )

    id: Mapped[int] = mapped_column(sa.BigInteger, sa.Identity(), primary_key=True)
    dataset_id: Mapped[str] = mapped_column(
        sa.String(128), sa.ForeignKey("datasets.id")
    )
    split_id: Mapped[int | None] = mapped_column(sa.BigInteger)
    schema_version: Mapped[int] = mapped_column(sa.Integer, server_default=sa.text("1"))
    facts: Mapped[dict[str, JsonValue]] = mapped_column(JSON(none_as_null=True))
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True), server_default=sa.text("CURRENT_TIMESTAMP")
    )


class ChatSession(Base):
    """Чат и закреплённая версия данных."""

    __tablename__ = "chat_sessions"
    __table_args__ = (
        sa.CheckConstraint(
            "length(trim(session_id)) > 0", name="ck_chat_sessions_session_id"
        ),
        sa.CheckConstraint("revision >= 0", name="ck_chat_sessions_revision"),
        sa.CheckConstraint(
            "status IN ('discussion', 'awaiting_confirmation', 'configuring', "
            "'config_ready', 'training')",
            name="ck_chat_sessions_status",
        ),
        sa.UniqueConstraint("user_id", "session_id", name="uq_chat_public_id"),
        sa.UniqueConstraint("id", "user_id", "split_id", name="uq_chat_binding"),
        sa.ForeignKeyConstraint(
            ["dataset_id", "user_id"],
            ["datasets.id", "datasets.user_id"],
            name="fk_chat_dataset",
        ),
        sa.ForeignKeyConstraint(
            ["dataset_id", "split_id"],
            ["dataset_profiles.dataset_id", "dataset_profiles.split_id"],
            name="fk_chat_profile",
        ),
        sa.CheckConstraint(
            "split_id IS NULL OR dataset_id IS NOT NULL", name="ck_chat_binding"
        ),
        sa.CheckConstraint(
            "phase IS NULL OR (dataset_id IS NOT NULL AND phase IN "
            "('discussion','awaiting_confirmation','configuring','config_ready','training'))",
            name="ck_dialog_phase",
        ),
        sa.Index(
            "uq_dialog_dataset",
            "user_id",
            "dataset_id",
            unique=True,
            postgresql_where=sa.text("phase IS NOT NULL"),
        ),
        sa.Index("ix_chat_profile", "dataset_id", "split_id"),
    )

    id: Mapped[int] = mapped_column(sa.BigInteger, sa.Identity(), primary_key=True)
    user_id: Mapped[int] = mapped_column(sa.BigInteger, sa.ForeignKey("users.id"))
    phase: Mapped[str | None] = mapped_column(sa.String(32))
    session_id: Mapped[str] = mapped_column(sa.Text)
    dataset_id: Mapped[str | None] = mapped_column(sa.String(128))
    split_id: Mapped[int | None] = mapped_column(sa.BigInteger)
    status: Mapped[str] = mapped_column(
        sa.String(24), server_default=sa.text("'discussion'")
    )
    revision: Mapped[int] = mapped_column(sa.BigInteger, server_default=sa.text("0"))
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True), server_default=sa.text("CURRENT_TIMESTAMP")
    )


class Message(Base):
    """Сообщение в истории чата."""

    __tablename__ = "messages"
    __table_args__ = (
        sa.CheckConstraint("seq_no >= 1", name="ck_messages_seq_no"),
        sa.CheckConstraint(
            "jsonb_typeof(message) = 'object'", name="ck_messages_message"
        ),
    )

    chat_session_id: Mapped[int] = mapped_column(
        sa.BigInteger,
        sa.ForeignKey("chat_sessions.id", ondelete="CASCADE"),
        primary_key=True,
    )
    seq_no: Mapped[int] = mapped_column(sa.BigInteger, primary_key=True)
    message: Mapped[dict[str, JsonValue]] = mapped_column(JSONB(none_as_null=True))
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True), server_default=sa.text("CURRENT_TIMESTAMP")
    )


class Configuration(Base):
    """Версия проверенной конфигурации."""

    __tablename__ = "configurations"
    __table_args__ = (
        sa.CheckConstraint("version_no >= 1", name="ck_configurations_version_no"),
        sa.CheckConstraint(
            "jsonb_typeof(request_data) = 'object'",
            name="ck_configurations_request_data",
        ),
        sa.CheckConstraint(
            "jsonb_typeof(worker_payload) = 'object'",
            name="ck_configurations_worker_payload",
        ),
        sa.CheckConstraint(
            "status IN ('draft', 'confirmed', 'rejected')",
            name="ck_configurations_status",
        ),
        sa.ForeignKeyConstraint(
            ["chat_session_id", "user_id", "split_id"],
            ["chat_sessions.id", "chat_sessions.user_id", "chat_sessions.split_id"],
            name="fk_config_chat",
        ),
        sa.UniqueConstraint("chat_session_id", "version_no", name="uq_config_version"),
        sa.UniqueConstraint("id", "user_id", name="uq_config_owner"),
        sa.CheckConstraint(
            (
                "(status = 'confirmed'"
                " AND confirmed_at IS NOT NULL"
                " AND confirmed_at >= created_at)"
                " OR (status <> 'confirmed'"
                " AND confirmed_at IS NULL)"
            ),
            name="ck_config_confirmation",
        ),
        sa.Index(
            "uq_config_draft",
            "chat_session_id",
            unique=True,
            postgresql_where=sa.text("status = 'draft'"),
        ),
    )

    id: Mapped[int] = mapped_column(sa.BigInteger, sa.Identity(), primary_key=True)
    chat_session_id: Mapped[int] = mapped_column(sa.BigInteger)
    user_id: Mapped[int] = mapped_column(sa.BigInteger)
    split_id: Mapped[int] = mapped_column(sa.BigInteger)
    version_no: Mapped[int] = mapped_column(sa.Integer)
    goal: Mapped[str | None] = mapped_column(sa.Text)
    request_data: Mapped[dict[str, JsonValue]] = mapped_column(JSONB(none_as_null=True))
    worker_payload: Mapped[dict[str, JsonValue]] = mapped_column(
        JSONB(none_as_null=True)
    )
    status: Mapped[str] = mapped_column(
        sa.String(12), server_default=sa.text("'draft'")
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True), server_default=sa.text("CURRENT_TIMESTAMP")
    )
    confirmed_at: Mapped[datetime | None] = mapped_column(sa.DateTime(timezone=True))


class TrainingJob(Base):
    """Одна попытка обучения."""

    __tablename__ = "training_jobs"
    __table_args__ = (
        sa.CheckConstraint(
            "length(trim(idempotency_key)) > 0", name="ck_training_jobs_idempotency_key"
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'failed')",
            name="ck_training_jobs_status",
        ),
        sa.CheckConstraint(
            "report IS NULL OR jsonb_typeof(report) = 'object'",
            name="ck_training_jobs_report",
        ),
        sa.ForeignKeyConstraint(
            ["configuration_id", "user_id"],
            ["configurations.id", "configurations.user_id"],
            name="fk_job_configuration",
        ),
        sa.UniqueConstraint("user_id", "idempotency_key", name="uq_job_key"),
        sa.UniqueConstraint("id", "user_id", name="uq_job_owner"),
        sa.CheckConstraint(
            (
                "(started_at IS NULL"
                " OR started_at >= created_at)"
                " AND (finished_at IS NULL"
                " OR finished_at >= COALESCE(started_at, created_at))"
            ),
            name="ck_job_clock",
        ),
        sa.CheckConstraint(
            (
                "(status = 'pending'"
                " AND started_at IS NULL"
                " AND finished_at IS NULL"
                " AND error_message IS NULL)"
                " OR (status = 'running'"
                " AND started_at IS NOT NULL"
                " AND finished_at IS NULL"
                " AND error_message IS NULL)"
                " OR (status = 'completed'"
                " AND started_at IS NOT NULL"
                " AND finished_at IS NOT NULL"
                " AND error_message IS NULL)"
                " OR (status = 'failed'"
                " AND finished_at IS NOT NULL"
                " AND error_message IS NOT NULL"
                " AND length(trim(error_message)) > 0)"
            ),
            name="ck_job_lifecycle",
        ),
        sa.Index("ix_job_configuration", "configuration_id"),
        sa.Index("ix_jobs_user_time", "user_id", sa.desc("created_at"), sa.desc("id")),
    )

    id: Mapped[int] = mapped_column(sa.BigInteger, sa.Identity(), primary_key=True)
    user_id: Mapped[int] = mapped_column(sa.BigInteger)
    configuration_id: Mapped[int] = mapped_column(sa.BigInteger)
    idempotency_key: Mapped[str] = mapped_column(sa.String(128))
    celery_task_id: Mapped[str | None] = mapped_column(sa.String(128), unique=True)
    status: Mapped[str] = mapped_column(
        sa.String(12), server_default=sa.text("'pending'")
    )
    error_message: Mapped[str | None] = mapped_column(sa.Text)
    report: Mapped[dict[str, JsonValue] | None] = mapped_column(
        JSONB(none_as_null=True)
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True), server_default=sa.text("CURRENT_TIMESTAMP")
    )
    started_at: Mapped[datetime | None] = mapped_column(sa.DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(sa.DateTime(timezone=True))


class Model(Base):
    """Опубликованный каталог Predictor."""

    __tablename__ = "models"
    __table_args__ = (
        sa.CheckConstraint("length(trim(name)) > 0", name="ck_models_name"),
        sa.CheckConstraint("length(model_path) > 0", name="ck_models_model_path"),
        sa.CheckConstraint(
            "jsonb_typeof(feature_schema) = 'array' AND jsonb_array_length(feature_schema) > 0",
            name="ck_models_feature_schema",
        ),
        sa.ForeignKeyConstraint(
            ["training_job_id", "user_id"],
            ["training_jobs.id", "training_jobs.user_id"],
            name="fk_model_job",
        ),
        sa.UniqueConstraint("id", "user_id", name="uq_model_owner"),
        sa.Index(
            "ix_models_user_time", "user_id", sa.desc("created_at"), sa.desc("id")
        ),
    )

    id: Mapped[int] = mapped_column(sa.BigInteger, sa.Identity(), primary_key=True)
    training_job_id: Mapped[int] = mapped_column(sa.BigInteger, unique=True)
    user_id: Mapped[int] = mapped_column(sa.BigInteger)
    name: Mapped[str] = mapped_column(sa.Text)
    model_path: Mapped[str] = mapped_column(sa.Text, unique=True)
    feature_schema: Mapped[list[dict[str, JsonValue]]] = mapped_column(
        JSONB(none_as_null=True)
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True), server_default=sa.text("CURRENT_TIMESTAMP")
    )


class TrainingMetric(Base):
    """Оценка на отдельной выборке."""

    __tablename__ = "training_metrics"
    __table_args__ = (
        sa.CheckConstraint(
            "dataset_part IN ('validation', 'test')",
            name="ck_training_metrics_dataset_part",
        ),
        sa.CheckConstraint(
            "length(trim(metric_name)) > 0", name="ck_training_metrics_metric_name"
        ),
        sa.Index(
            "uq_metrics_primary",
            "model_id",
            "dataset_part",
            unique=True,
            postgresql_where=sa.text("is_primary"),
        ),
    )

    model_id: Mapped[int] = mapped_column(
        sa.BigInteger, sa.ForeignKey("models.id"), primary_key=True
    )
    dataset_part: Mapped[str] = mapped_column(sa.String(12), primary_key=True)
    metric_name: Mapped[str] = mapped_column(sa.Text, primary_key=True)
    metric_value: Mapped[float] = mapped_column(sa.Double)
    is_primary: Mapped[bool] = mapped_column(
        sa.Boolean, server_default=sa.text("FALSE")
    )


class Prediction(Base):
    """Предсказание для одного наблюдения."""

    __tablename__ = "predictions"
    __table_args__ = (
        sa.CheckConstraint(
            "jsonb_typeof(prediction) IN ('number', 'string', 'boolean')",
            name="ck_predictions_prediction",
        ),
        sa.CheckConstraint(
            "probabilities IS NULL OR jsonb_typeof(probabilities) = 'array'",
            name="ck_predictions_probabilities",
        ),
        sa.ForeignKeyConstraint(
            ["model_id", "user_id"],
            ["models.id", "models.user_id"],
            name="fk_prediction_model",
        ),
        sa.Index(
            "ix_predictions_user_time", "user_id", sa.desc("created_at"), sa.desc("id")
        ),
        sa.Index(
            "ix_predictions_user_model_time",
            "user_id",
            "model_id",
            sa.desc("created_at"),
            sa.desc("id"),
        ),
    )

    id: Mapped[int] = mapped_column(sa.BigInteger, sa.Identity(), primary_key=True)
    user_id: Mapped[int] = mapped_column(sa.BigInteger)
    model_id: Mapped[int] = mapped_column(sa.BigInteger)
    prediction: Mapped[str | bool | int | float] = mapped_column(
        JSONB(none_as_null=True)
    )
    probabilities: Mapped[list[dict[str, JsonValue]] | None] = mapped_column(
        JSONB(none_as_null=True)
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True), server_default=sa.text("CURRENT_TIMESTAMP")
    )
