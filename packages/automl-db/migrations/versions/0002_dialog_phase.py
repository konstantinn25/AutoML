"""Фаза диалога и уникальность сессии по владельцу и датасету."""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"


def upgrade() -> None:
    """Старые чаты остаются без фазы."""
    op.add_column("chat_sessions", sa.Column("phase", sa.String(32)))
    op.create_check_constraint(
        "ck_dialog_phase",
        "chat_sessions",
        "phase IS NULL OR (dataset_id IS NOT NULL AND phase IN "
        "('discussion','awaiting_confirmation','configuring','config_ready','training'))",
    )
    op.create_index(
        "uq_dialog_dataset",
        "chat_sessions",
        ["user_id", "dataset_id"],
        unique=True,
        postgresql_where=sa.text("phase IS NOT NULL"),
    )


def downgrade() -> None:
    """Удаляет фазы, сохраняя диалоги и сообщения."""
    op.drop_index("uq_dialog_dataset", table_name="chat_sessions")
    op.drop_constraint("ck_dialog_phase", "chat_sessions", type_="check")
    op.drop_column("chat_sessions", "phase")
