"""Persist immutable Layer 1 feature batches."""

from alembic import op
import sqlalchemy as sa

revision = "0007_layer1_feature_batches"
down_revision = "0006_completed_candle_jobs"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "layer1_feature_batches",
        sa.Column("batch_id", sa.String(length=64), nullable=False),
        sa.Column("symbol", sa.String(length=20), nullable=False),
        sa.Column("timeframe", sa.String(length=20), nullable=False),
        sa.Column("reference_time_utc", sa.String(length=40), nullable=False),
        sa.Column("available_at_utc", sa.String(length=40), nullable=False),
        sa.Column("evaluated_at_utc", sa.String(length=40), nullable=False),
        sa.Column("payload_json", sa.Text(), nullable=False),
        sa.Column("payload_digest", sa.String(length=64), nullable=False),
        sa.Column("persisted_at_utc", sa.String(length=40), nullable=False),
        sa.PrimaryKeyConstraint("batch_id"),
    )
    op.create_index(
        "ix_layer1_feature_batches_symbol_reference",
        "layer1_feature_batches",
        ["symbol", "timeframe", "reference_time_utc"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_layer1_feature_batches_symbol_reference",
        table_name="layer1_feature_batches",
    )
    op.drop_table("layer1_feature_batches")
