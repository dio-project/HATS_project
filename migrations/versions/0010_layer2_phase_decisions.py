"""Persist immutable Layer 2 market-phase decisions."""

from alembic import op
import sqlalchemy as sa

revision = "0010_layer2_phase_decisions"
down_revision = "0009_layer1_feature_source"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "layer2_phase_decisions",
        sa.Column("decision_id", sa.String(length=64), nullable=False),
        sa.Column("source_assessment_id", sa.String(length=160), nullable=False),
        sa.Column("symbol", sa.String(length=20), nullable=False),
        sa.Column("reference_time_utc", sa.String(length=40), nullable=False),
        sa.Column("available_at_utc", sa.String(length=40), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("published_phase", sa.String(length=32), nullable=True),
        sa.Column("model_id", sa.String(length=100), nullable=False),
        sa.Column("model_version", sa.String(length=100), nullable=False),
        sa.Column("payload_json", sa.Text(), nullable=False),
        sa.Column("payload_digest", sa.String(length=64), nullable=False),
        sa.Column("persisted_at_utc", sa.String(length=40), nullable=False),
        sa.ForeignKeyConstraint(
            ["source_assessment_id"],
            ["layer1_assessments.assessment_id"],
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("decision_id"),
    )
    op.create_index(
        "ix_layer2_phase_symbol_reference",
        "layer2_phase_decisions",
        ["symbol", "reference_time_utc"],
        unique=False,
    )
    op.create_index(
        "ix_layer2_phase_source_assessment",
        "layer2_phase_decisions",
        ["source_assessment_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_layer2_phase_source_assessment",
        table_name="layer2_phase_decisions",
    )
    op.drop_index(
        "ix_layer2_phase_symbol_reference",
        table_name="layer2_phase_decisions",
    )
    op.drop_table("layer2_phase_decisions")
