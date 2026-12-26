"""Persist operator-managed manual blackout configurations."""

from alembic import op
import sqlalchemy as sa

revision = "0013_layer4_manual_blackouts"
down_revision = "0012_layer4_risk_authorizations"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "layer4_manual_blackout_configurations",
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("config_sha256", sa.String(length=64), nullable=False),
        sa.Column("payload_json", sa.Text(), nullable=False),
        sa.Column("updated_at_utc", sa.String(length=40), nullable=False),
        sa.PrimaryKeyConstraint("version"),
    )
    op.create_index(
        "ix_layer4_manual_blackout_configurations_updated",
        "layer4_manual_blackout_configurations",
        ["updated_at_utc"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_layer4_manual_blackout_configurations_updated",
        table_name="layer4_manual_blackout_configurations",
    )
    op.drop_table("layer4_manual_blackout_configurations")
