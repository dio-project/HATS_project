"""Persist immutable Layer 2 phase assessments."""

from alembic import op
import sqlalchemy as sa

revision = "0010_layer2_phase_assessments"
down_revision = "0009_layer1_feature_source"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "layer2_phase_assessments",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("symbol", sa.String(length=20), nullable=False),
        sa.Column("source", sa.String(length=100), nullable=False),
        sa.Column("timeframe", sa.String(length=8), nullable=False),
        sa.Column("reference_time_utc", sa.String(length=40), nullable=False),
        sa.Column("available_at_utc", sa.String(length=40), nullable=False),
        sa.Column("model_id", sa.String(length=100), nullable=False),
        sa.Column("model_version", sa.String(length=100), nullable=False),
        sa.Column("model_artifact_sha256", sa.String(length=64), nullable=False),
        sa.Column("feature_digest", sa.String(length=64), nullable=False),
        sa.Column("publication_status", sa.String(length=20), nullable=False),
        sa.Column("published_phase", sa.String(length=40), nullable=True),
        sa.Column("payload_json", sa.Text(), nullable=False),
        sa.Column("payload_sha256", sa.String(length=64), nullable=False),
        sa.Column("persisted_at_utc", sa.String(length=40), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "symbol",
            "source",
            "timeframe",
            "reference_time_utc",
            "model_id",
            "model_version",
            "model_artifact_sha256",
            name="uq_layer2_phase_assessment_identity",
        ),
    )
    op.create_index(
        "ix_layer2_phase_assessments_lookup",
        "layer2_phase_assessments",
        ["symbol", "source", "timeframe", "reference_time_utc"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_layer2_phase_assessments_lookup",
        table_name="layer2_phase_assessments",
    )
    op.drop_table("layer2_phase_assessments")
