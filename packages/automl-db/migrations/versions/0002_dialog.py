"""Параметры CSV и фаза диалога для обеих опубликованных версий 0001."""

from alembic import op

revision = "0002"
down_revision = "0001"


def upgrade() -> None:
    """Сохраняет существующие профили и диалоги при обновлении."""
    op.execute("ALTER TABLE datasets ADD COLUMN IF NOT EXISTS sep varchar(1)")
    op.execute("ALTER TABLE datasets ADD COLUMN IF NOT EXISTS member text")
    op.execute(
        "ALTER TABLE chat_sessions ADD COLUMN IF NOT EXISTS status varchar(24) NOT NULL DEFAULT 'discussion'"
    )
    op.execute(
        "ALTER TABLE chat_sessions DROP CONSTRAINT IF EXISTS ck_chat_sessions_status"
    )
    op.create_check_constraint(
        "ck_chat_sessions_status",
        "chat_sessions",
        "status IN ('discussion', 'awaiting_confirmation', 'configuring', 'config_ready', 'training')",
    )


def downgrade() -> None:
    """Возвращает исходную схему до добавления фазы диалога."""
    op.drop_constraint("ck_chat_sessions_status", "chat_sessions", type_="check")
    op.drop_column("chat_sessions", "status")
    op.drop_column("datasets", "member")
    op.drop_column("datasets", "sep")
