"""Index Layer 2 phase history by immutable model version."""

from alembic import op

revision = "0018_layer2_phase_history_index"
down_revision = "0017_merge_layer2_feature_and_layer4"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_index(
        "ix_layer2_phase_model_reference",
        "layer2_phase_decisions",
        ["model_id", "model_version", "reference_time_utc"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_layer2_phase_model_reference",
        table_name="layer2_phase_decisions",
    )
