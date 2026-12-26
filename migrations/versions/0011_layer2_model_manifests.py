"""Persist immutable Layer 2 model artifact manifests and lifecycle."""

from alembic import op
import sqlalchemy as sa

revision = "0011_layer2_model_manifests"
down_revision = "0010_layer2_phase_decisions"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "layer2_model_manifests",
        sa.Column("manifest_digest", sa.String(length=64), nullable=False),
        sa.Column("model_id", sa.String(length=100), nullable=False),
        sa.Column("model_version", sa.String(length=100), nullable=False),
        sa.Column("artifact_sha256", sa.String(length=64), nullable=False),
        sa.Column("state", sa.String(length=16), nullable=False),
        sa.Column("trained_at_utc", sa.String(length=40), nullable=False),
        sa.Column("approved_at_utc", sa.String(length=40), nullable=True),
        sa.Column("payload_json", sa.Text(), nullable=False),
        sa.Column("payload_digest", sa.String(length=64), nullable=False),
        sa.Column("persisted_at_utc", sa.String(length=40), nullable=False),
        sa.PrimaryKeyConstraint("manifest_digest"),
    )
    op.create_index(
        "ix_layer2_model_manifest_model_state",
        "layer2_model_manifests",
        ["model_id", "state", "persisted_at_utc"],
        unique=False,
    )
    op.create_index(
        "ix_layer2_model_manifest_artifact",
        "layer2_model_manifests",
        ["artifact_sha256"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_layer2_model_manifest_artifact",
        table_name="layer2_model_manifests",
    )
    op.drop_index(
        "ix_layer2_model_manifest_model_state",
        table_name="layer2_model_manifests",
    )
    op.drop_table("layer2_model_manifests")
