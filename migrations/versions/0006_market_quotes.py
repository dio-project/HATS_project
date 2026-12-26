"""Create canonical bid/ask quote storage."""

from alembic import op
import sqlalchemy as sa

revision = "0006_market_quotes"
down_revision = "0005_layer1_assessments"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "market_quotes",
        sa.Column("quote_key", sa.String(length=64), nullable=False),
        sa.Column("schema_version", sa.Integer(), nullable=False),
        sa.Column("symbol", sa.String(length=20), nullable=False),
        sa.Column("timestamp_utc", sa.String(length=40), nullable=False),
        sa.Column("bid", sa.String(length=40), nullable=False),
        sa.Column("ask", sa.String(length=40), nullable=False),
        sa.Column("source", sa.String(length=100), nullable=False),
        sa.Column("sequence", sa.Integer(), nullable=True),
        sa.Column("source_timestamp", sa.String(length=100), nullable=True),
        sa.Column("source_timezone", sa.String(length=100), nullable=True),
        sa.Column("ingested_at", sa.String(length=40), nullable=False),
        sa.PrimaryKeyConstraint("quote_key"),
    )
    op.create_index(
        "ix_market_quotes_symbol_time",
        "market_quotes",
        ["symbol", "timestamp_utc"],
        unique=False,
    )
    op.create_index(
        "ix_market_quotes_source_time",
        "market_quotes",
        ["symbol", "source", "timestamp_utc"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_market_quotes_source_time", table_name="market_quotes")
    op.drop_index("ix_market_quotes_symbol_time", table_name="market_quotes")
    op.drop_table("market_quotes")
