"""Persist Layer 4 risk decisions and authorizations."""

from alembic import op
import sqlalchemy as sa

revision = "0016_layer4_risk_authorizations"
down_revision = "0015_layer3_decision_feature_fk"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "layer4_authorizations",
        sa.Column("authorization_id", sa.String(length=64), nullable=False),
        sa.Column("proposal_id", sa.String(length=64), nullable=False),
        sa.Column("account_snapshot_id", sa.String(length=150), nullable=False),
        sa.Column("policy_version", sa.String(length=100), nullable=False),
        sa.Column("symbol", sa.String(length=20), nullable=False),
        sa.Column("side", sa.String(length=8), nullable=False),
        sa.Column("quantity", sa.String(length=80), nullable=False),
        sa.Column("limit_price", sa.String(length=80), nullable=False),
        sa.Column("stop_loss_price", sa.String(length=80), nullable=False),
        sa.Column("take_profit_price", sa.String(length=80), nullable=False),
        sa.Column("risk_amount_account", sa.String(length=80), nullable=False),
        sa.Column("notional_amount_account", sa.String(length=80), nullable=False),
        sa.Column("margin_required_account", sa.String(length=80), nullable=False),
        sa.Column("created_at_utc", sa.String(length=40), nullable=False),
        sa.Column("expires_at_utc", sa.String(length=40), nullable=False),
        sa.Column("payload_json", sa.Text(), nullable=False),
        sa.Column("payload_digest", sa.String(length=64), nullable=False),
        sa.Column("persisted_at_utc", sa.String(length=40), nullable=False),
        sa.ForeignKeyConstraint(
            ["proposal_id"],
            ["layer3_entry_decisions.proposal_id"],
        ),
        sa.PrimaryKeyConstraint("authorization_id"),
        sa.UniqueConstraint("proposal_id"),
    )
    op.create_index(
        "ix_layer4_authorizations_symbol_created",
        "layer4_authorizations",
        ["symbol", "created_at_utc"],
        unique=False,
    )
    op.create_table(
        "layer4_risk_decisions",
        sa.Column("decision_id", sa.String(length=64), nullable=False),
        sa.Column("proposal_id", sa.String(length=64), nullable=False),
        sa.Column("authorization_id", sa.String(length=64), nullable=True),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("evaluated_at_utc", sa.String(length=40), nullable=False),
        sa.Column("payload_json", sa.Text(), nullable=False),
        sa.Column("payload_digest", sa.String(length=64), nullable=False),
        sa.Column("persisted_at_utc", sa.String(length=40), nullable=False),
        sa.ForeignKeyConstraint(
            ["proposal_id"],
            ["layer3_entry_decisions.proposal_id"],
        ),
        sa.ForeignKeyConstraint(
            ["authorization_id"],
            ["layer4_authorizations.authorization_id"],
        ),
        sa.PrimaryKeyConstraint("decision_id"),
    )
    op.create_index(
        "ix_layer4_risk_decisions_proposal_time",
        "layer4_risk_decisions",
        ["proposal_id", "evaluated_at_utc"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_layer4_risk_decisions_proposal_time",
        table_name="layer4_risk_decisions",
    )
    op.drop_table("layer4_risk_decisions")
    op.drop_index(
        "ix_layer4_authorizations_symbol_created",
        table_name="layer4_authorizations",
    )
    op.drop_table("layer4_authorizations")
