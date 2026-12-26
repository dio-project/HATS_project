"""Persist Layer 3 causal execution feature vectors."""

from alembic import op
import sqlalchemy as sa

revision = "0014_layer3_feature_vectors"
down_revision = "0013_layer3_order_execution_events"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "layer3_feature_vectors",
        sa.Column("vector_id", sa.String(length=64), nullable=False),
        sa.Column("source_assessment_id", sa.String(length=64), nullable=False),
        sa.Column("layer2_decision_id", sa.String(length=64), nullable=False),
        sa.Column("symbol", sa.String(length=20), nullable=False),
        sa.Column("schema_version", sa.String(length=40), nullable=False),
        sa.Column("layer1_feature_set_version", sa.String(length=40), nullable=False),
        sa.Column("reference_time_utc", sa.String(length=40), nullable=False),
        sa.Column("available_at_utc", sa.String(length=40), nullable=False),
        sa.Column("quote_source", sa.String(length=100), nullable=False),
        sa.Column("quote_time_utc", sa.String(length=40), nullable=False),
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
        sa.PrimaryKeyConstraint("vector_id"),
    )
    op.create_index(
        "ix_layer3_feature_vectors_symbol_reference",
        "layer3_feature_vectors",
        ["symbol", "reference_time_utc"],
        unique=False,
    )
    op.create_index(
        "ix_layer3_feature_vectors_layer2",
        "layer3_feature_vectors",
        ["layer2_decision_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_layer3_feature_vectors_layer2",
        table_name="layer3_feature_vectors",
    )
    op.drop_index(
        "ix_layer3_feature_vectors_symbol_reference",
        table_name="layer3_feature_vectors",
    )
    op.drop_table("layer3_feature_vectors")
