"""Статус сессии диалога и параметры чтения исходника.

Revision ID: 0002
Revises: 0001
"""

import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    """Применяет версию схемы."""
    op.add_column(
        "chat_sessions",
        sa.Column(
            "status",
            sa.String(length=24),
            server_default=sa.text("'discussion'"),
            nullable=False,
        ),
    )
    op.create_check_constraint(
        "ck_chat_sessions_status",
        "chat_sessions",
        "status IN ('discussion', 'awaiting_confirmation', 'configuring')",
    )
    op.add_column("datasets", sa.Column("sep", sa.String(length=1), nullable=True))
    op.add_column("datasets", sa.Column("member", sa.Text(), nullable=True))


def downgrade() -> None:
    """Откатывает версию схемы."""
    op.drop_column("datasets", "member")
    op.drop_column("datasets", "sep")
    op.drop_constraint("ck_chat_sessions_status", "chat_sessions", type_="check")
    op.drop_column("chat_sessions", "status")
