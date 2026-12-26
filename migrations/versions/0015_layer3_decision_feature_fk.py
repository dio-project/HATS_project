"""Link Layer 3 decisions to their immutable feature vectors."""

from alembic import op
import sqlalchemy as sa

revision = "0015_layer3_decision_feature_fk"
down_revision = "0014_layer3_feature_vectors"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "layer3_entry_decisions",
        sa.Column("feature_vector_id", sa.String(length=64), nullable=True),
    )
    op.create_foreign_key(
        "fk_layer3_entry_decisions_feature_vector",
        "layer3_entry_decisions",
        "layer3_feature_vectors",
        ["feature_vector_id"],
        ["vector_id"],
    )
    op.create_index(
        "ix_layer3_entry_decisions_feature_vector",
        "layer3_entry_decisions",
        ["feature_vector_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_layer3_entry_decisions_feature_vector",
        table_name="layer3_entry_decisions",
    )
    op.drop_constraint(
        "fk_layer3_entry_decisions_feature_vector",
        "layer3_entry_decisions",
        type_="foreignkey",
    )
    op.drop_column("layer3_entry_decisions", "feature_vector_id")
