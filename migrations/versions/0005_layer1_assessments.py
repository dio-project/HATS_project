"""Create append-only Layer 1 assessment and transition tables."""

from alembic import op
import sqlalchemy as sa

revision = "0005_layer1_assessments"
down_revision = "0004_merge_heads"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "layer1_assessments",
        sa.Column("assessment_id", sa.String(length=160), nullable=False),
        sa.Column("schema_version", sa.Integer(), nullable=False),
        sa.Column("symbol", sa.String(length=20), nullable=False),
        sa.Column("reference_time_utc", sa.String(length=40), nullable=False),
        sa.Column("available_at_utc", sa.String(length=40), nullable=False),
        sa.Column("availability", sa.String(length=16), nullable=False),
        sa.Column("feature_set_version", sa.String(length=40), nullable=False),
        sa.Column("model_bundle_version", sa.String(length=100), nullable=False),
        sa.Column("payload_json", sa.Text(), nullable=False),
        sa.Column("payload_digest", sa.String(length=64), nullable=False),
        sa.Column("persisted_at_utc", sa.String(length=40), nullable=False),
        sa.PrimaryKeyConstraint("assessment_id"),
    )
    op.create_index(
        "ix_layer1_assessments_symbol_reference",
        "layer1_assessments",
        ["symbol", "reference_time_utc"],
        unique=False,
    )
    op.create_index(
        "ix_layer1_assessments_symbol_available",
        "layer1_assessments",
        ["symbol", "available_at_utc"],
        unique=False,
    )
    op.create_table(
        "layer1_transition_events",
        sa.Column("event_id", sa.String(length=300), nullable=False),
        sa.Column("symbol", sa.String(length=20), nullable=False),
        sa.Column("event_type", sa.String(length=60), nullable=False),
        sa.Column("dimension", sa.String(length=40), nullable=False),
        sa.Column("timeframe", sa.String(length=20), nullable=True),
        sa.Column("reference_time_utc", sa.String(length=40), nullable=False),
        sa.Column("available_at_utc", sa.String(length=40), nullable=False),
        sa.Column("previous_assessment_id", sa.String(length=160), nullable=False),
        sa.Column("current_assessment_id", sa.String(length=160), nullable=False),
        sa.Column("payload_json", sa.Text(), nullable=False),
        sa.Column("payload_digest", sa.String(length=64), nullable=False),
        sa.Column("persisted_at_utc", sa.String(length=40), nullable=False),
        sa.ForeignKeyConstraint(
            ["previous_assessment_id"],
            ["layer1_assessments.assessment_id"],
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["current_assessment_id"],
            ["layer1_assessments.assessment_id"],
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("event_id"),
    )
    op.create_index(
        "ix_layer1_transition_symbol_reference",
        "layer1_transition_events",
        ["symbol", "reference_time_utc"],
        unique=False,
    )
    op.create_index(
        "ix_layer1_transition_current_assessment",
        "layer1_transition_events",
        ["current_assessment_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_layer1_transition_current_assessment",
        table_name="layer1_transition_events",
    )
    op.drop_index(
        "ix_layer1_transition_symbol_reference",
        table_name="layer1_transition_events",
    )
    op.drop_table("layer1_transition_events")
    op.drop_index(
        "ix_layer1_assessments_symbol_available",
        table_name="layer1_assessments",
    )
    op.drop_index(
        "ix_layer1_assessments_symbol_reference",
        table_name="layer1_assessments",
    )
    op.drop_table("layer1_assessments")
