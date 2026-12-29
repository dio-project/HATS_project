"""Persist causal Layer 2 feature vectors."""

from alembic import op
import sqlalchemy as sa

revision = "0016_layer2_feature_vectors"
down_revision = "0015_layer3_decision_feature_fk"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "layer2_feature_vectors",
        sa.Column("vector_id", sa.String(length=64), nullable=False),
        sa.Column("source_assessment_id", sa.String(length=160), nullable=False),
        sa.Column("symbol", sa.String(length=20), nullable=False),
        sa.Column("schema_version", sa.String(length=40), nullable=False),
        sa.Column("layer1_feature_set_version", sa.String(length=40), nullable=False),
        sa.Column("reference_time_utc", sa.String(length=40), nullable=False),
        sa.Column("available_at_utc", sa.String(length=40), nullable=False),
        sa.Column("payload_json", sa.Text(), nullable=False),
        sa.Column("payload_digest", sa.String(length=64), nullable=False),
        sa.Column("persisted_at_utc", sa.String(length=40), nullable=False),
        sa.ForeignKeyConstraint(
            ["source_assessment_id"],
            ["layer1_assessments.assessment_id"],
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("vector_id"),
    )
    op.create_index(
        "ix_layer2_feature_vectors_symbol_reference",
        "layer2_feature_vectors",
        ["symbol", "reference_time_utc"],
        unique=False,
    )
    op.create_index(
        "ix_layer2_feature_vectors_source_assessment",
        "layer2_feature_vectors",
        ["source_assessment_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_layer2_feature_vectors_source_assessment",
        table_name="layer2_feature_vectors",
    )
    op.drop_index(
        "ix_layer2_feature_vectors_symbol_reference",
        table_name="layer2_feature_vectors",
    )
    op.drop_table("layer2_feature_vectors")
