"""Первичная схема метаданных AutoML.

Revision ID: 0001
Revises:
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    """Применяет версию схемы."""
    op.create_table(
        "users",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("login", sa.String(length=128), nullable=False),
        sa.Column("password_hash", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.CheckConstraint("length(password_hash) > 0", name="ck_users_password_hash"),
        sa.CheckConstraint("length(trim(login)) > 0", name="ck_users_login"),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_users")),
        sa.UniqueConstraint("login", name=op.f("uq_users_login")),
    )
    op.create_table(
        "datasets",
        sa.Column("id", sa.String(length=128), nullable=False),
        sa.Column("user_id", sa.BigInteger(), nullable=False),
        sa.Column("original_name", sa.Text(), nullable=False),
        sa.Column("source_path", sa.Text(), nullable=False),
        sa.Column("size_bytes", sa.BigInteger(), nullable=False),
        sa.Column(
            "profile_status",
            sa.String(length=12),
            server_default=sa.text("'pending'"),
            nullable=False,
        ),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("sep", sa.String(length=1), nullable=True),
        sa.Column("member", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "(profile_status = 'failed' AND error_message IS NOT NULL AND length(trim(error_message)) > 0) OR (profile_status <> 'failed' AND error_message IS NULL)",
            name="ck_datasets_error",
        ),
        sa.CheckConstraint(
            "profile_status IN ('pending', 'running', 'ready', 'failed')",
            name="ck_datasets_profile_status",
        ),
        sa.CheckConstraint(
            "length(original_name) > 0", name="ck_datasets_original_name"
        ),
        sa.CheckConstraint("length(source_path) > 0", name="ck_datasets_source_path"),
        sa.CheckConstraint("length(trim(id)) > 0", name="ck_datasets_id"),
        sa.CheckConstraint("size_bytes > 0", name="ck_datasets_size_bytes"),
        sa.ForeignKeyConstraint(
            ["user_id"], ["users.id"], name=op.f("fk_datasets_user_id")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_datasets")),
        sa.UniqueConstraint("id", "user_id", name="uq_datasets_owner"),
        sa.UniqueConstraint("source_path", name=op.f("uq_datasets_source_path")),
    )
    op.create_index(
        "ix_datasets_user_time",
        "datasets",
        ["user_id", sa.literal_column("created_at DESC"), sa.literal_column("id DESC")],
        unique=False,
    )
    op.create_table(
        "dataset_splits",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("dataset_id", sa.String(length=128), nullable=False),
        sa.Column("target", sa.Text(), nullable=False),
        sa.Column("problem_type", sa.String(length=16), nullable=False),
        sa.Column("method", sa.String(length=16), nullable=False),
        sa.Column(
            "split_params",
            postgresql.JSONB(none_as_null=True, astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column(
            "status",
            sa.String(length=12),
            server_default=sa.text("'pending'"),
            nullable=False,
        ),
        sa.Column("train_path", sa.Text(), nullable=True),
        sa.Column("validation_path", sa.Text(), nullable=True),
        sa.Column("test_path", sa.Text(), nullable=True),
        sa.Column("train_rows", sa.BigInteger(), nullable=True),
        sa.Column("validation_rows", sa.BigInteger(), nullable=True),
        sa.Column("test_rows", sa.BigInteger(), nullable=True),
        sa.Column("train_fingerprint", sa.String(length=64), nullable=True),
        sa.Column(
            "column_schema",
            postgresql.JSONB(none_as_null=True, astext_type=sa.Text()),
            nullable=True,
        ),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "(status = 'failed' AND error_message IS NOT NULL AND length(trim(error_message)) > 0) OR (status <> 'failed' AND error_message IS NULL)",
            name="ck_split_error",
        ),
        sa.CheckConstraint(
            "(status = 'ready' AND train_path IS NOT NULL AND length(train_path) > 0 AND test_path IS NOT NULL AND length(test_path) > 0 AND train_path <> test_path AND train_rows IS NOT NULL AND train_rows > 0 AND test_rows IS NOT NULL AND test_rows > 0 AND train_fingerprint IS NOT NULL AND length(train_fingerprint) = 64 AND column_schema IS NOT NULL AND jsonb_typeof(column_schema) = 'array' AND jsonb_array_length(column_schema) > 0 AND ((validation_path IS NULL AND validation_rows IS NULL) OR (validation_path IS NOT NULL AND length(validation_path) > 0 AND validation_rows IS NOT NULL AND validation_rows > 0 AND validation_path <> train_path AND validation_path <> test_path))) OR (status <> 'ready' AND train_path IS NULL AND test_path IS NULL AND validation_path IS NULL AND train_rows IS NULL AND test_rows IS NULL AND validation_rows IS NULL AND train_fingerprint IS NULL AND column_schema IS NULL)",
            name="ck_split_publication",
        ),
        sa.CheckConstraint(
            "jsonb_typeof(split_params) = 'object'",
            name="ck_dataset_splits_split_params",
        ),
        sa.CheckConstraint(
            "method IN ('random', 'stratified', 'group', 'time')",
            name="ck_dataset_splits_method",
        ),
        sa.CheckConstraint(
            "problem_type IN ('binary', 'multiclass', 'regression')",
            name="ck_dataset_splits_problem_type",
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'running', 'ready', 'failed')",
            name="ck_dataset_splits_status",
        ),
        sa.CheckConstraint("length(trim(target)) > 0", name="ck_dataset_splits_target"),
        sa.ForeignKeyConstraint(
            ["dataset_id"], ["datasets.id"], name=op.f("fk_dataset_splits_dataset_id")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_dataset_splits")),
        sa.UniqueConstraint("dataset_id", "id", name="uq_split_dataset"),
    )
    op.create_table(
        "dataset_profiles",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("dataset_id", sa.String(length=128), nullable=False),
        sa.Column("split_id", sa.BigInteger(), nullable=True),
        sa.Column(
            "schema_version", sa.Integer(), server_default=sa.text("1"), nullable=False
        ),
        sa.Column(
            "facts",
            postgresql.JSON(none_as_null=True, astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "json_typeof(facts) = 'object'", name="ck_dataset_profiles_facts"
        ),
        sa.CheckConstraint(
            "schema_version > 0", name="ck_dataset_profiles_schema_version"
        ),
        sa.ForeignKeyConstraint(
            ["dataset_id", "split_id"],
            ["dataset_splits.dataset_id", "dataset_splits.id"],
            name="fk_profile_split",
        ),
        sa.ForeignKeyConstraint(
            ["dataset_id"], ["datasets.id"], name=op.f("fk_dataset_profiles_dataset_id")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_dataset_profiles")),
        sa.UniqueConstraint("dataset_id", "split_id", name="uq_profile_split"),
    )
    op.create_index(
        "uq_profile_structure",
        "dataset_profiles",
        ["dataset_id"],
        unique=True,
        postgresql_where=sa.text("split_id IS NULL"),
    )
    op.create_table(
        "chat_sessions",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("user_id", sa.BigInteger(), nullable=False),
        sa.Column("session_id", sa.Text(), nullable=False),
        sa.Column("dataset_id", sa.String(length=128), nullable=True),
        sa.Column("split_id", sa.BigInteger(), nullable=True),
        sa.Column(
            "status",
            sa.String(length=24),
            server_default=sa.text("'discussion'"),
            nullable=False,
        ),
        sa.Column(
            "revision", sa.BigInteger(), server_default=sa.text("0"), nullable=False
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "length(trim(session_id)) > 0", name="ck_chat_sessions_session_id"
        ),
        sa.CheckConstraint("revision >= 0", name="ck_chat_sessions_revision"),
        sa.CheckConstraint(
            "status IN ('discussion', 'awaiting_confirmation', 'configuring', "
            "'config_ready', 'training')",
            name="ck_chat_sessions_status",
        ),
        sa.CheckConstraint(
            "split_id IS NULL OR dataset_id IS NOT NULL", name="ck_chat_binding"
        ),
        sa.ForeignKeyConstraint(
            ["dataset_id", "split_id"],
            ["dataset_profiles.dataset_id", "dataset_profiles.split_id"],
            name="fk_chat_profile",
        ),
        sa.ForeignKeyConstraint(
            ["dataset_id", "user_id"],
            ["datasets.id", "datasets.user_id"],
            name="fk_chat_dataset",
        ),
        sa.ForeignKeyConstraint(
            ["user_id"], ["users.id"], name=op.f("fk_chat_sessions_user_id")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_chat_sessions")),
        sa.UniqueConstraint("id", "user_id", "split_id", name="uq_chat_binding"),
        sa.UniqueConstraint("user_id", "session_id", name="uq_chat_public_id"),
    )
    op.create_index(
        "ix_chat_profile", "chat_sessions", ["dataset_id", "split_id"], unique=False
    )
    op.create_table(
        "configurations",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("chat_session_id", sa.BigInteger(), nullable=False),
        sa.Column("user_id", sa.BigInteger(), nullable=False),
        sa.Column("split_id", sa.BigInteger(), nullable=False),
        sa.Column("version_no", sa.Integer(), nullable=False),
        sa.Column("goal", sa.Text(), nullable=True),
        sa.Column(
            "request_data",
            postgresql.JSONB(none_as_null=True, astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column(
            "worker_payload",
            postgresql.JSONB(none_as_null=True, astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column(
            "status",
            sa.String(length=12),
            server_default=sa.text("'draft'"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.Column("confirmed_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "(status = 'confirmed' AND confirmed_at IS NOT NULL AND confirmed_at >= created_at) OR (status <> 'confirmed' AND confirmed_at IS NULL)",
            name="ck_config_confirmation",
        ),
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
        sa.CheckConstraint("version_no >= 1", name="ck_configurations_version_no"),
        sa.ForeignKeyConstraint(
            ["chat_session_id", "user_id", "split_id"],
            ["chat_sessions.id", "chat_sessions.user_id", "chat_sessions.split_id"],
            name="fk_config_chat",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_configurations")),
        sa.UniqueConstraint("chat_session_id", "version_no", name="uq_config_version"),
        sa.UniqueConstraint("id", "user_id", name="uq_config_owner"),
    )
    op.create_index(
        "uq_config_draft",
        "configurations",
        ["chat_session_id"],
        unique=True,
        postgresql_where=sa.text("status = 'draft'"),
    )
    op.create_table(
        "messages",
        sa.Column("chat_session_id", sa.BigInteger(), nullable=False),
        sa.Column("seq_no", sa.BigInteger(), nullable=False),
        sa.Column(
            "message",
            postgresql.JSONB(none_as_null=True, astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "jsonb_typeof(message) = 'object'", name="ck_messages_message"
        ),
        sa.CheckConstraint("seq_no >= 1", name="ck_messages_seq_no"),
        sa.ForeignKeyConstraint(
            ["chat_session_id"],
            ["chat_sessions.id"],
            name=op.f("fk_messages_chat_session_id"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("chat_session_id", "seq_no", name=op.f("pk_messages")),
    )
    op.create_table(
        "training_jobs",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("user_id", sa.BigInteger(), nullable=False),
        sa.Column("configuration_id", sa.BigInteger(), nullable=False),
        sa.Column("idempotency_key", sa.String(length=128), nullable=False),
        sa.Column("celery_task_id", sa.String(length=128), nullable=True),
        sa.Column(
            "status",
            sa.String(length=12),
            server_default=sa.text("'pending'"),
            nullable=False,
        ),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column(
            "report",
            postgresql.JSONB(none_as_null=True, astext_type=sa.Text()),
            nullable=True,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "(status = 'pending' AND started_at IS NULL AND finished_at IS NULL AND error_message IS NULL) OR (status = 'running' AND started_at IS NOT NULL AND finished_at IS NULL AND error_message IS NULL) OR (status = 'completed' AND started_at IS NOT NULL AND finished_at IS NOT NULL AND error_message IS NULL) OR (status = 'failed' AND finished_at IS NOT NULL AND error_message IS NOT NULL AND length(trim(error_message)) > 0)",
            name="ck_job_lifecycle",
        ),
        sa.CheckConstraint(
            "report IS NULL OR jsonb_typeof(report) = 'object'",
            name="ck_training_jobs_report",
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'failed')",
            name="ck_training_jobs_status",
        ),
        sa.CheckConstraint(
            "(started_at IS NULL OR started_at >= created_at) AND (finished_at IS NULL OR finished_at >= COALESCE(started_at, created_at))",
            name="ck_job_clock",
        ),
        sa.CheckConstraint(
            "length(trim(idempotency_key)) > 0", name="ck_training_jobs_idempotency_key"
        ),
        sa.ForeignKeyConstraint(
            ["configuration_id", "user_id"],
            ["configurations.id", "configurations.user_id"],
            name="fk_job_configuration",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_training_jobs")),
        sa.UniqueConstraint(
            "celery_task_id", name=op.f("uq_training_jobs_celery_task_id")
        ),
        sa.UniqueConstraint("id", "user_id", name="uq_job_owner"),
        sa.UniqueConstraint("user_id", "idempotency_key", name="uq_job_key"),
    )
    op.create_index(
        "ix_job_configuration", "training_jobs", ["configuration_id"], unique=False
    )
    op.create_index(
        "ix_jobs_user_time",
        "training_jobs",
        ["user_id", sa.literal_column("created_at DESC"), sa.literal_column("id DESC")],
        unique=False,
    )
    op.create_table(
        "models",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("training_job_id", sa.BigInteger(), nullable=False),
        sa.Column("user_id", sa.BigInteger(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("model_path", sa.Text(), nullable=False),
        sa.Column(
            "feature_schema",
            postgresql.JSONB(none_as_null=True, astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "jsonb_typeof(feature_schema) = 'array' AND jsonb_array_length(feature_schema) > 0",
            name="ck_models_feature_schema",
        ),
        sa.CheckConstraint("length(model_path) > 0", name="ck_models_model_path"),
        sa.CheckConstraint("length(trim(name)) > 0", name="ck_models_name"),
        sa.ForeignKeyConstraint(
            ["training_job_id", "user_id"],
            ["training_jobs.id", "training_jobs.user_id"],
            name="fk_model_job",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_models")),
        sa.UniqueConstraint("id", "user_id", name="uq_model_owner"),
        sa.UniqueConstraint("model_path", name=op.f("uq_models_model_path")),
        sa.UniqueConstraint("training_job_id", name=op.f("uq_models_training_job_id")),
    )
    op.create_index(
        "ix_models_user_time",
        "models",
        ["user_id", sa.literal_column("created_at DESC"), sa.literal_column("id DESC")],
        unique=False,
    )
    op.create_table(
        "predictions",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("user_id", sa.BigInteger(), nullable=False),
        sa.Column("model_id", sa.BigInteger(), nullable=False),
        sa.Column(
            "prediction",
            postgresql.JSONB(none_as_null=True, astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column(
            "probabilities",
            postgresql.JSONB(none_as_null=True, astext_type=sa.Text()),
            nullable=True,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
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
        sa.PrimaryKeyConstraint("id", name=op.f("pk_predictions")),
    )
    op.create_index(
        "ix_predictions_user_model_time",
        "predictions",
        [
            "user_id",
            "model_id",
            sa.literal_column("created_at DESC"),
            sa.literal_column("id DESC"),
        ],
        unique=False,
    )
    op.create_index(
        "ix_predictions_user_time",
        "predictions",
        ["user_id", sa.literal_column("created_at DESC"), sa.literal_column("id DESC")],
        unique=False,
    )
    op.create_table(
        "training_metrics",
        sa.Column("model_id", sa.BigInteger(), nullable=False),
        sa.Column("dataset_part", sa.String(length=12), nullable=False),
        sa.Column("metric_name", sa.Text(), nullable=False),
        sa.Column("metric_value", sa.Double(), nullable=False),
        sa.Column(
            "is_primary", sa.Boolean(), server_default=sa.text("FALSE"), nullable=False
        ),
        sa.CheckConstraint(
            "dataset_part IN ('validation', 'test')",
            name="ck_training_metrics_dataset_part",
        ),
        sa.CheckConstraint(
            "length(trim(metric_name)) > 0", name="ck_training_metrics_metric_name"
        ),
        sa.ForeignKeyConstraint(
            ["model_id"], ["models.id"], name=op.f("fk_training_metrics_model_id")
        ),
        sa.PrimaryKeyConstraint(
            "model_id", "dataset_part", "metric_name", name=op.f("pk_training_metrics")
        ),
    )
    op.create_index(
        "uq_metrics_primary",
        "training_metrics",
        ["model_id", "dataset_part"],
        unique=True,
        postgresql_where=sa.text("is_primary"),
    )


def downgrade() -> None:
    """Откатывает версию схемы."""
    op.drop_index(
        "uq_metrics_primary",
        table_name="training_metrics",
        postgresql_where=sa.text("is_primary"),
    )
    op.drop_table("training_metrics")
    op.drop_index("ix_predictions_user_time", table_name="predictions")
    op.drop_index("ix_predictions_user_model_time", table_name="predictions")
    op.drop_table("predictions")
    op.drop_index("ix_models_user_time", table_name="models")
    op.drop_table("models")
    op.drop_index("ix_jobs_user_time", table_name="training_jobs")
    op.drop_index("ix_job_configuration", table_name="training_jobs")
    op.drop_table("training_jobs")
    op.drop_table("messages")
    op.drop_index(
        "uq_config_draft",
        table_name="configurations",
        postgresql_where=sa.text("status = 'draft'"),
    )
    op.drop_table("configurations")
    op.drop_index("ix_chat_profile", table_name="chat_sessions")
    op.drop_table("chat_sessions")
    op.drop_index(
        "uq_profile_structure",
        table_name="dataset_profiles",
        postgresql_where=sa.text("split_id IS NULL"),
    )
    op.drop_table("dataset_profiles")
    op.drop_table("dataset_splits")
    op.drop_index("ix_datasets_user_time", table_name="datasets")
    op.drop_table("datasets")
    op.drop_table("users")
