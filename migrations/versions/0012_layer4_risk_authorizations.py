"""Persist Layer 4 risk authorizations and one-time consumption."""

from alembic import op
import sqlalchemy as sa

revision = "0012_layer4_risk_authorizations"
down_revision = "0011_layer3_entry_orders"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "layer4_risk_authorizations",
        sa.Column("authorization_id", sa.String(length=32), nullable=False),
        sa.Column("authorization_sha256", sa.String(length=64), nullable=False),
        sa.Column("proposal_id", sa.String(length=64), nullable=False),
        sa.Column("account_id", sa.String(length=128), nullable=False),
        sa.Column("payload_json", sa.Text(), nullable=False),
        sa.Column("issued_at_utc", sa.String(length=40), nullable=False),
        sa.Column("expires_at_utc", sa.String(length=40), nullable=False),
        sa.Column("consumed_at_utc", sa.String(length=40), nullable=True),
        sa.Column("consumed_by_order_id", sa.String(length=128), nullable=True),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.PrimaryKeyConstraint("authorization_id"),
    )
    op.create_index(
        "ix_layer4_risk_authorizations_proposal",
        "layer4_risk_authorizations",
        ["proposal_id", "issued_at_utc"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_layer4_risk_authorizations_proposal",
        table_name="layer4_risk_authorizations",
    )
    op.drop_table("layer4_risk_authorizations")
