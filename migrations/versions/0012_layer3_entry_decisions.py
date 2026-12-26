"""Persist immutable Layer 3 entry decisions and proposed limit orders."""

from alembic import op
import sqlalchemy as sa

revision = "0012_layer3_entry_decisions"
down_revision = "0011_layer2_model_manifests"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "layer3_entry_decisions",
        sa.Column("decision_id", sa.String(length=64), nullable=False),
        sa.Column("source_assessment_id", sa.String(length=64), nullable=False),
        sa.Column("layer2_decision_id", sa.String(length=64), nullable=False),
        sa.Column("proposal_id", sa.String(length=64), nullable=True),
        sa.Column("symbol", sa.String(length=20), nullable=False),
        sa.Column("reference_time_utc", sa.String(length=40), nullable=False),
        sa.Column("available_at_utc", sa.String(length=40), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("payload_json", sa.Text(), nullable=False),
        sa.Column("payload_digest", sa.String(length=64), nullable=False),
        sa.Column("persisted_at_utc", sa.String(length=40), nullable=False),
        sa.ForeignKeyConstraint(
            ["source_assessment_id"],
            ["layer1_assessments.assessment_id"],
        ),
        sa.ForeignKeyConstraint(
            ["layer2_decision_id"],
            ["layer2_phase_decisions.decision_id"],
        ),
        sa.PrimaryKeyConstraint("decision_id"),
        sa.UniqueConstraint("proposal_id"),
    )
    op.create_index(
        "ix_layer3_entry_decisions_symbol_reference",
        "layer3_entry_decisions",
        ["symbol", "reference_time_utc"],
        unique=False,
    )
    op.create_index(
        "ix_layer3_entry_decisions_layer2",
        "layer3_entry_decisions",
        ["layer2_decision_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_layer3_entry_decisions_layer2",
        table_name="layer3_entry_decisions",
    )
    op.drop_index(
        "ix_layer3_entry_decisions_symbol_reference",
        table_name="layer3_entry_decisions",
    )
    op.drop_table("layer3_entry_decisions")
