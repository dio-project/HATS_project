"""Append-only registry for versioned Layer 2 model manifests."""
from __future__ import annotations

import hashlib
import json

from sqlalchemy import Index, String, Text, select
from sqlalchemy.orm import Mapped, mapped_column

from hats_api.layer2.manifest import Layer2ModelManifest, Layer2ModelState
from hats_api.storage import Base, ConfigStore, utc_now


class Layer2ModelRegistryError(RuntimeError):
    """Base class for model-manifest registry errors."""


class Layer2ModelRegistryConflict(Layer2ModelRegistryError):
    """An immutable model version conflicts with an existing registry record."""


class Layer2ModelManifestRecord(Base):
    __tablename__ = "layer2_model_manifests"
    __table_args__ = (
        Index(
            "ix_layer2_model_manifest_model_state",
            "model_id",
            "state",
            "persisted_at_utc",
        ),
        Index(
            "ix_layer2_model_manifest_artifact",
            "artifact_sha256",
        ),
    )

    manifest_digest: Mapped[str] = mapped_column(String(64), primary_key=True)
    model_id: Mapped[str] = mapped_column(String(100), nullable=False)
    model_version: Mapped[str] = mapped_column(String(100), nullable=False)
    artifact_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    state: Mapped[str] = mapped_column(String(16), nullable=False)
    trained_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    approved_at_utc: Mapped[str | None] = mapped_column(String(40), nullable=True)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    payload_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    persisted_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)


def _canonical_payload(manifest: Layer2ModelManifest) -> tuple[str, str]:
    serialized = json.dumps(
        manifest.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return serialized, hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _same_artifact_lineage(
    previous: Layer2ModelManifest,
    current: Layer2ModelManifest,
) -> bool:
    immutable_fields = (
        "model_family",
        "model_id",
        "model_version",
        "artifact_sha256",
        "feature_schema_version",
        "feature_count",
        "layer1_feature_set_version",
        "label_method",
        "label_version",
        "label_policy_digest",
        "target_window_bars",
        "calibration_version",
        "training_data_digest",
        "validation_data_digest",
        "test_data_digest",
        "evaluation_report_digest",
        "training_config_digest",
        "training_sample_count",
        "validation_sample_count",
        "test_sample_count",
        "training_end_time_utc",
        "validation_start_time_utc",
        "validation_end_time_utc",
        "test_start_time_utc",
        "test_end_time_utc",
        "trained_at_utc",
        "classes",
    )
    return all(
        getattr(previous, field) == getattr(current, field)
        for field in immutable_fields
    )


_ALLOWED_TRANSITIONS = {
    Layer2ModelState.CANDIDATE: {
        Layer2ModelState.SHADOW,
        Layer2ModelState.RETIRED,
    },
    Layer2ModelState.SHADOW: {
        Layer2ModelState.APPROVED,
        Layer2ModelState.RETIRED,
    },
    Layer2ModelState.APPROVED: {Layer2ModelState.RETIRED},
    Layer2ModelState.RETIRED: set(),
}


class Layer2ModelManifestStore:
    """Append-only model lifecycle registry; state changes create new manifests."""

    def __init__(self, store: ConfigStore) -> None:
        if not isinstance(store, ConfigStore):
            raise TypeError("store must be a ConfigStore")
        self.store = store
        Base.metadata.create_all(self.store.engine)

    def register(self, manifest: Layer2ModelManifest) -> str:
        if not isinstance(manifest, Layer2ModelManifest):
            raise TypeError("manifest must be a Layer2ModelManifest")
        payload_json, digest = _canonical_payload(manifest)
        with self.store.session() as session:
            existing = session.get(Layer2ModelManifestRecord, digest)
            if existing is not None:
                if existing.payload_digest != digest:
                    raise Layer2ModelRegistryConflict(
                        "model manifest digest is already bound to a different payload"
                    )
                return "existing"

            previous_record = session.scalar(
                select(Layer2ModelManifestRecord)
                .where(
                    Layer2ModelManifestRecord.model_id == manifest.model_id,
                    Layer2ModelManifestRecord.model_version == manifest.model_version,
                )
                .order_by(Layer2ModelManifestRecord.persisted_at_utc.desc())
                .limit(1)
            )
            if previous_record is None:
                if manifest.state is not Layer2ModelState.CANDIDATE:
                    raise Layer2ModelRegistryConflict(
                        "a model version must be registered as candidate first"
                    )
            else:
                previous = Layer2ModelManifest.model_validate_json(
                    previous_record.payload_json
                )
                if not _same_artifact_lineage(previous, manifest):
                    raise Layer2ModelRegistryConflict(
                        "model artifact and training provenance are immutable within a version"
                    )
                if manifest.state not in _ALLOWED_TRANSITIONS[previous.state]:
                    raise Layer2ModelRegistryConflict(
                        f"invalid model lifecycle transition: "
                        f"{previous.state.value} -> {manifest.state.value}"
                    )

            session.add(
                Layer2ModelManifestRecord(
                    manifest_digest=digest,
                    model_id=manifest.model_id,
                    model_version=manifest.model_version,
                    artifact_sha256=manifest.artifact_sha256,
                    state=manifest.state.value,
                    trained_at_utc=manifest.trained_at_utc.isoformat(),
                    approved_at_utc=(
                        manifest.approved_at_utc.isoformat()
                        if manifest.approved_at_utc is not None
                        else None
                    ),
                    payload_json=payload_json,
                    payload_digest=digest,
                    persisted_at_utc=utc_now().isoformat(),
                )
            )
            return "stored"

    def get(self, manifest_digest: str) -> Layer2ModelManifest | None:
        with self.store.session() as session:
            record = session.get(Layer2ModelManifestRecord, manifest_digest)
            return (
                Layer2ModelManifest.model_validate_json(record.payload_json)
                if record is not None
                else None
            )

    def get_current_version(
        self,
        *,
        model_id: str,
        model_version: str,
    ) -> Layer2ModelManifest | None:
        """Return the latest lifecycle state for one immutable model version."""
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        if not isinstance(model_version, str) or not model_version.strip():
            raise ValueError("model_version must be a non-empty string")
        with self.store.session() as session:
            record = session.scalar(
                select(Layer2ModelManifestRecord)
                .where(
                    Layer2ModelManifestRecord.model_id == model_id.strip(),
                    Layer2ModelManifestRecord.model_version == model_version.strip(),
                )
                .order_by(Layer2ModelManifestRecord.persisted_at_utc.desc())
                .limit(1)
            )
        return (
            Layer2ModelManifest.model_validate_json(record.payload_json)
            if record is not None
            else None
        )

    def get_approved(self, *, model_id: str) -> Layer2ModelManifest | None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        with self.store.session() as session:
            records = session.scalars(
                select(Layer2ModelManifestRecord)
                .where(Layer2ModelManifestRecord.model_id == model_id.strip())
                .order_by(Layer2ModelManifestRecord.persisted_at_utc.desc())
            ).all()
        latest_by_version: dict[str, Layer2ModelManifestRecord] = {}
        for record in records:
            latest_by_version.setdefault(record.model_version, record)
        approved = [
            record
            for record in latest_by_version.values()
            if record.state == Layer2ModelState.APPROVED.value
        ]
        if not approved:
            return None
        latest_approved = max(
            approved,
            key=lambda record: record.approved_at_utc or "",
        )
        return Layer2ModelManifest.model_validate_json(latest_approved.payload_json)

    def get_history(self, *, model_id: str) -> list[Layer2ModelManifest]:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        with self.store.session() as session:
            records = session.scalars(
                select(Layer2ModelManifestRecord)
                .where(Layer2ModelManifestRecord.model_id == model_id.strip())
                .order_by(
                    Layer2ModelManifestRecord.persisted_at_utc.asc(),
                    Layer2ModelManifestRecord.manifest_digest.asc(),
                )
            ).all()
        return [
            Layer2ModelManifest.model_validate_json(record.payload_json)
            for record in records
        ]
