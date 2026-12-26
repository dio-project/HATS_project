"""Link Layer 3 decisions to their immutable feature vectors."""

from alembic import op
import sqlalchemy as sa

revision = "0015_layer3_decision_feature_fk"
down_revision = "0014_layer3_feature_vectors"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("layer3_entry_decisions") as batch_op:
        batch_op.add_column(
            sa.Column("feature_vector_id", sa.String(length=64), nullable=True),
        )
        batch_op.create_foreign_key(
            "fk_layer3_entry_decisions_feature_vector",
            "layer3_feature_vectors",
            ["feature_vector_id"],
            ["vector_id"],
        )
        batch_op.create_index(
            "ix_layer3_entry_decisions_feature_vector",
            ["feature_vector_id"],
            unique=False,
        )


def downgrade() -> None:
    with op.batch_alter_table("layer3_entry_decisions") as batch_op:
        batch_op.drop_index("ix_layer3_entry_decisions_feature_vector")
        batch_op.drop_constraint(
            "fk_layer3_entry_decisions_feature_vector",
            type_="foreignkey",
        )
        batch_op.drop_column("feature_vector_id")
