"""Add durable completed-candle delivery outbox."""

from alembic import op
import sqlalchemy as sa

revision = "0008_completed_candle_outbox"
down_revision = "0007_layer1_feature_batches"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "completed_candle_outbox",
        sa.Column("event_key", sa.String(length=64), nullable=False),
        sa.Column("payload_json", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("created_at_utc", sa.String(length=40), nullable=False),
        sa.Column("available_at_utc", sa.String(length=40), nullable=False),
        sa.Column("timeframe", sa.String(length=8), nullable=False),
        sa.Column("lease_token", sa.String(length=32), nullable=True),
        sa.Column("lease_until_utc", sa.String(length=40), nullable=True),
        sa.Column("delivered_at_utc", sa.String(length=40), nullable=True),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint("event_key"),
    )
    op.create_index(
        "ix_completed_candle_outbox_status_available",
        "completed_candle_outbox",
        ["status", "available_at_utc", "created_at_utc"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_completed_candle_outbox_status_available",
        table_name="completed_candle_outbox",
    )
    op.drop_table("completed_candle_outbox")
