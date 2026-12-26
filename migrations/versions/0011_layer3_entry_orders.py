"""Persist Layer 3 proposals and OMS order lifecycle."""

from alembic import op
import sqlalchemy as sa

revision = "0011_layer3_entry_orders"
down_revision = "0010_layer2_phase_assessments"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "layer3_entry_proposals",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("proposal_id", sa.String(length=64), nullable=False),
        sa.Column("symbol", sa.String(length=20), nullable=False),
        sa.Column("source", sa.String(length=100), nullable=False),
        sa.Column("reference_time_utc", sa.String(length=40), nullable=False),
        sa.Column("model_id", sa.String(length=100), nullable=False),
        sa.Column("model_version", sa.String(length=100), nullable=False),
        sa.Column("model_artifact_sha256", sa.String(length=64), nullable=False),
        sa.Column("payload_json", sa.Text(), nullable=False),
        sa.Column("payload_sha256", sa.String(length=64), nullable=False),
        sa.Column("persisted_at_utc", sa.String(length=40), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("proposal_id", name="uq_layer3_entry_proposal_id"),
    )
    op.create_index(
        "ix_layer3_entry_proposals_lookup",
        "layer3_entry_proposals",
        ["symbol", "source", "reference_time_utc"],
        unique=False,
    )
    op.create_table(
        "layer3_order_lifecycles",
        sa.Column("client_order_id", sa.String(length=128), nullable=False),
        sa.Column("proposal_id", sa.String(length=64), nullable=False),
        sa.Column("risk_authorization_id", sa.String(length=128), nullable=False),
        sa.Column("risk_authorization_sha256", sa.String(length=64), nullable=False),
        sa.Column("requested_quantity", sa.String(length=80), nullable=False),
        sa.Column("filled_quantity", sa.String(length=80), nullable=False),
        sa.Column("average_fill_price", sa.String(length=80), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("execution_ids_json", sa.Text(), nullable=False),
        sa.Column("updated_at_utc", sa.String(length=40), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(
            ["proposal_id"],
            ["layer3_entry_proposals.proposal_id"],
        ),
        sa.PrimaryKeyConstraint("client_order_id"),
        sa.UniqueConstraint("proposal_id", name="uq_layer3_order_proposal"),
        sa.UniqueConstraint(
            "risk_authorization_id",
            name="uq_layer3_order_risk_authorization",
        ),
    )
    op.create_index(
        "ix_layer3_order_status_updated",
        "layer3_order_lifecycles",
        ["status", "updated_at_utc"],
        unique=False,
    )
    op.create_table(
        "layer3_execution_fills",
        sa.Column("execution_id", sa.String(length=128), nullable=False),
        sa.Column("client_order_id", sa.String(length=128), nullable=False),
        sa.Column("quantity", sa.String(length=80), nullable=False),
        sa.Column("price", sa.String(length=80), nullable=False),
        sa.Column("executed_at_utc", sa.String(length=40), nullable=False),
        sa.ForeignKeyConstraint(
            ["client_order_id"],
            ["layer3_order_lifecycles.client_order_id"],
        ),
        sa.PrimaryKeyConstraint("execution_id"),
    )


def downgrade() -> None:
    op.drop_table("layer3_execution_fills")
    op.drop_index(
        "ix_layer3_order_status_updated",
        table_name="layer3_order_lifecycles",
    )
    op.drop_table("layer3_order_lifecycles")
    op.drop_index(
        "ix_layer3_entry_proposals_lookup",
        table_name="layer3_entry_proposals",
    )
    op.drop_table("layer3_entry_proposals")
