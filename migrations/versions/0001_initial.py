"""Create sources, posts and sentiment predictions.

Revision ID: 0001_initial
Revises:
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table("data_sources",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("dataset_version", sa.String(128), nullable=False),
        sa.Column("metadata", sa.JSON().with_variant(postgresql.JSONB(), "postgresql"), nullable=False),
        sa.UniqueConstraint("name", "dataset_version", name="uq_source_name_version"))
    op.create_table("posts",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("source_id", sa.Uuid(), sa.ForeignKey("data_sources.id", ondelete="RESTRICT"), nullable=False),
        sa.Column("source_record_key", sa.String(256), nullable=False),
        sa.Column("original_source_id", sa.String(256)),
        sa.Column("dataset_split", sa.String(16)),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("original_timestamp", sa.DateTime(timezone=True)),
        sa.Column("ingested_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("ground_truth_label", sa.Integer()),
        sa.UniqueConstraint("source_id", "source_record_key", name="uq_post_source_record"),
        sa.CheckConstraint("length(trim(text)) > 0", name="ck_post_nonblank_text"),
        sa.CheckConstraint("ground_truth_label IS NULL OR ground_truth_label IN (0,1,2)", name="ck_post_ground_truth"),
        sa.CheckConstraint("dataset_split IS NULL OR dataset_split IN ('train','validation','test')", name="ck_post_split"))
    op.create_index("ix_posts_source_split", "posts", ["source_id", "dataset_split"])
    op.create_index("ix_posts_original_timestamp", "posts", ["original_timestamp"])
    op.create_table("sentiment_predictions",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("post_id", sa.Uuid(), sa.ForeignKey("posts.id", ondelete="CASCADE"), nullable=False),
        sa.Column("model_id", sa.String(64), nullable=False),
        sa.Column("sentiment", sa.String(16), nullable=False),
        sa.Column("negative_score", sa.Float(), nullable=False),
        sa.Column("neutral_score", sa.Float(), nullable=False),
        sa.Column("positive_score", sa.Float(), nullable=False),
        sa.Column("predicted_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("artifact_version", sa.String(80), nullable=False),
        sa.CheckConstraint("sentiment IN ('negative','neutral','positive')", name="ck_prediction_sentiment"),
        sa.CheckConstraint("negative_score >= 0 AND negative_score <= 1 AND neutral_score >= 0 AND neutral_score <= 1 AND positive_score >= 0 AND positive_score <= 1", name="ck_prediction_score_range"),
        sa.CheckConstraint("negative_score + neutral_score + positive_score BETWEEN 0.999 AND 1.001", name="ck_prediction_score_sum"))
    op.create_index("ix_predictions_post_id", "sentiment_predictions", ["post_id"])
    op.create_index("ix_predictions_model_sentiment", "sentiment_predictions", ["model_id", "sentiment"])


def downgrade() -> None:
    op.drop_table("sentiment_predictions")
    op.drop_table("posts")
    op.drop_table("data_sources")
