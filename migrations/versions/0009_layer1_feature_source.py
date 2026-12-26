"""Bind persisted Layer 1 feature batches to their source feed."""

from alembic import op
import sqlalchemy as sa

revision = "0009_layer1_feature_source"
down_revision = "0008_completed_candle_outbox"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "layer1_feature_batches",
        sa.Column(
            "source",
            sa.String(length=100),
            nullable=False,
            server_default="legacy-unknown",
        ),
    )
    op.drop_index(
        "ix_layer1_feature_batches_symbol_reference",
        table_name="layer1_feature_batches",
    )
    op.create_index(
        "ix_layer1_feature_batches_source_reference",
        "layer1_feature_batches",
        ["symbol", "timeframe", "source", "reference_time_utc"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_layer1_feature_batches_source_reference",
        table_name="layer1_feature_batches",
    )
    op.create_index(
        "ix_layer1_feature_batches_symbol_reference",
        "layer1_feature_batches",
        ["symbol", "timeframe", "reference_time_utc"],
        unique=False,
    )
    op.drop_column("layer1_feature_batches", "source")
