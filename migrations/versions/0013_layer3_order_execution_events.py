"""Persist append-only Layer 3 OMS execution snapshots."""

from alembic import op
import sqlalchemy as sa

revision = "0013_layer3_order_execution_events"
down_revision = "0012_layer3_entry_decisions"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "layer3_order_execution_events",
        sa.Column("sequence_id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("event_digest", sa.String(length=64), nullable=False),
        sa.Column("authorization_id", sa.String(length=150), nullable=False),
        sa.Column("proposal_id", sa.String(length=64), nullable=False),
        sa.Column("broker_order_id", sa.String(length=150), nullable=True),
        sa.Column("state", sa.String(length=24), nullable=False),
        sa.Column("filled_quantity", sa.String(length=80), nullable=False),
        sa.Column("updated_at_utc", sa.String(length=40), nullable=False),
        sa.Column("payload_json", sa.Text(), nullable=False),
        sa.Column("payload_digest", sa.String(length=64), nullable=False),
        sa.Column("persisted_at_utc", sa.String(length=40), nullable=False),
        sa.ForeignKeyConstraint(
            ["proposal_id"],
            ["layer3_entry_decisions.proposal_id"],
        ),
        sa.PrimaryKeyConstraint("sequence_id"),
        sa.UniqueConstraint("event_digest"),
    )
    op.create_index(
        "ix_layer3_order_events_authorization_sequence",
        "layer3_order_execution_events",
        ["authorization_id", "sequence_id"],
        unique=False,
    )
    op.create_index(
        "ix_layer3_order_events_proposal",
        "layer3_order_execution_events",
        ["proposal_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_layer3_order_events_proposal",
        table_name="layer3_order_execution_events",
    )
    op.drop_index(
        "ix_layer3_order_events_authorization_sequence",
        table_name="layer3_order_execution_events",
    )
    op.drop_table("layer3_order_execution_events")
