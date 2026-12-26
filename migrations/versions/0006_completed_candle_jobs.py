"""Add durable completed-candle scheduling jobs."""

from alembic import op
import sqlalchemy as sa

revision = "0006_completed_candle_jobs"
down_revision = "0005_layer1_assessments"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "completed_candle_jobs",
        sa.Column("job_key", sa.String(length=64), nullable=False),
        sa.Column("symbol", sa.String(length=20), nullable=False),
        sa.Column("timeframe", sa.String(length=12), nullable=False),
        sa.Column("source", sa.String(length=100), nullable=False),
        sa.Column("open_time_utc", sa.String(length=40), nullable=False),
        sa.Column("close_time_utc", sa.String(length=40), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("lease_token", sa.String(length=36), nullable=True),
        sa.Column("lease_until_utc", sa.String(length=40), nullable=True),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("created_at_utc", sa.String(length=40), nullable=False),
        sa.Column("completed_at_utc", sa.String(length=40), nullable=True),
        sa.PrimaryKeyConstraint("job_key"),
    )
    op.create_index(
        "ix_completed_candle_jobs_status_lease",
        "completed_candle_jobs",
        ["status", "lease_until_utc"],
        unique=False,
    )
    op.create_index(
        "ix_completed_candle_jobs_symbol_close",
        "completed_candle_jobs",
        ["symbol", "close_time_utc"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_completed_candle_jobs_symbol_close",
        table_name="completed_candle_jobs",
    )
    op.drop_index(
        "ix_completed_candle_jobs_status_lease",
        table_name="completed_candle_jobs",
    )
    op.drop_table("completed_candle_jobs")
