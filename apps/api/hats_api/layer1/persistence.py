"""Append-only persistence for immutable Layer 1 assessments and transition events."""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import (
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    select,
)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Mapped, mapped_column

from hats_api.layer1.contracts import Layer1Assessment
from hats_api.layer1.transitions import Layer1TransitionEvent
from hats_api.storage import Base, ConfigStore, utc_now


class Layer1PersistenceError(RuntimeError):
    """Base class for Layer 1 persistence failures."""


class Layer1PersistenceConflict(Layer1PersistenceError):
    """An immutable ID already exists with a different canonical payload."""


class Layer1AssessmentNotFound(Layer1PersistenceError):
    """A transition references an assessment that has not been persisted."""


@dataclass(frozen=True, slots=True)
class Layer1PersistenceResult:
    assessment_status: str
    events_stored: int
    events_existing: int


class Layer1AssessmentRecord(Base):
    __tablename__ = "layer1_assessments"
    __table_args__ = (
        Index(
            "ix_layer1_assessments_symbol_reference",
            "symbol",
            "reference_time_utc",
        ),
        Index(
            "ix_layer1_assessments_symbol_available",
            "symbol",
            "available_at_utc",
        ),
    )

    assessment_id: Mapped[str] = mapped_column(String(160), primary_key=True)
    schema_version: Mapped[int] = mapped_column(Integer, nullable=False)
    symbol: Mapped[str] = mapped_column(String(20), nullable=False)
    reference_time_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    available_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    availability: Mapped[str] = mapped_column(String(16), nullable=False)
    feature_set_version: Mapped[str] = mapped_column(String(40), nullable=False)
    model_bundle_version: Mapped[str] = mapped_column(String(100), nullable=False)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    payload_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    persisted_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)


class Layer1TransitionRecord(Base):
    __tablename__ = "layer1_transition_events"
    __table_args__ = (
        Index(
            "ix_layer1_transition_symbol_reference",
            "symbol",
            "reference_time_utc",
        ),
        Index(
            "ix_layer1_transition_current_assessment",
            "current_assessment_id",
        ),
    )

    event_id: Mapped[str] = mapped_column(String(300), primary_key=True)
    symbol: Mapped[str] = mapped_column(String(20), nullable=False)
    event_type: Mapped[str] = mapped_column(String(60), nullable=False)
    dimension: Mapped[str] = mapped_column(String(40), nullable=False)
    timeframe: Mapped[str | None] = mapped_column(String(20), nullable=True)
    reference_time_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    available_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    previous_assessment_id: Mapped[str] = mapped_column(
        ForeignKey("layer1_assessments.assessment_id", ondelete="RESTRICT"),
        nullable=False,
    )
    current_assessment_id: Mapped[str] = mapped_column(
        ForeignKey("layer1_assessments.assessment_id", ondelete="RESTRICT"),
        nullable=False,
    )
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    payload_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    persisted_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)


def _utc(value: datetime, field: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    return value.astimezone(UTC)


def _symbol(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("symbol must be a string")
    normalized = value.strip().upper()
    if not re.fullmatch(r"[A-Z0-9._-]{3,20}", normalized):
        raise ValueError("symbol must be a normalized instrument identifier")
    return normalized


def _canonical_payload(payload: dict) -> tuple[str, str]:
    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return serialized, hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _assessment_payload(assessment: Layer1Assessment) -> tuple[str, str]:
    return _canonical_payload(assessment.model_dump(mode="json"))


def _class_value(value) -> str | None:
    return value.value if value is not None else None


def _event_payload(event: Layer1TransitionEvent) -> tuple[str, str]:
    payload = {
        "event_id": event.event_id,
        "symbol": event.symbol,
        "event_type": event.event_type.value,
        "dimension": event.dimension.value,
        "timeframe": event.timeframe.value if event.timeframe is not None else None,
        "previous_assessment_id": event.previous_assessment_id,
        "current_assessment_id": event.current_assessment_id,
        "reference_time_utc": event.reference_time_utc.isoformat(),
        "available_at_utc": event.available_at_utc.isoformat(),
        "previous_candidate_class": _class_value(event.previous_candidate_class),
        "current_candidate_class": _class_value(event.current_candidate_class),
        "previous_published_class": _class_value(event.previous_published_class),
        "current_published_class": _class_value(event.current_published_class),
        "previous_relationship": _class_value(event.previous_relationship),
        "current_relationship": _class_value(event.current_relationship),
        "previous_severity": _class_value(event.previous_severity),
        "current_severity": _class_value(event.current_severity),
        "disagreement_persistence_bars": event.disagreement_persistence_bars,
        "cross_timeframe_source_ids": (
            list(event.cross_timeframe_source_ids)
            if event.cross_timeframe_source_ids is not None
            else None
        ),
    }
    return _canonical_payload(payload)


class Layer1AssessmentStore:
    """Append-only assessment/event store using the shared SQLAlchemy engine."""

    def __init__(self, store: ConfigStore) -> None:
        if not isinstance(store, ConfigStore):
            raise TypeError("store must be a ConfigStore")
        self.store = store
        Base.metadata.create_all(self.store.engine)

    @staticmethod
    def _assessment_record(
        assessment: Layer1Assessment,
        payload_json: str,
        payload_digest: str,
    ) -> Layer1AssessmentRecord:
        return Layer1AssessmentRecord(
            assessment_id=assessment.assessment_id,
            schema_version=assessment.schema_version,
            symbol=assessment.symbol,
            reference_time_utc=assessment.reference_time_utc.isoformat(),
            available_at_utc=assessment.available_at_utc.isoformat(),
            availability=assessment.availability.value,
            feature_set_version=assessment.feature_set_version,
            model_bundle_version=assessment.model_bundle_version,
            payload_json=payload_json,
            payload_digest=payload_digest,
            persisted_at_utc=utc_now().isoformat(),
        )

    @staticmethod
    def _event_record(
        event: Layer1TransitionEvent,
        payload_json: str,
        payload_digest: str,
    ) -> Layer1TransitionRecord:
        return Layer1TransitionRecord(
            event_id=event.event_id,
            symbol=event.symbol,
            event_type=event.event_type.value,
            dimension=event.dimension.value,
            timeframe=event.timeframe.value if event.timeframe is not None else None,
            reference_time_utc=event.reference_time_utc.isoformat(),
            available_at_utc=event.available_at_utc.isoformat(),
            previous_assessment_id=event.previous_assessment_id,
            current_assessment_id=event.current_assessment_id,
            payload_json=payload_json,
            payload_digest=payload_digest,
            persisted_at_utc=utc_now().isoformat(),
        )

    def _insert_assessment(
        self,
        session,
        assessment: Layer1Assessment,
        payload_json: str,
        payload_digest: str,
    ) -> str:
        existing = session.get(Layer1AssessmentRecord, assessment.assessment_id)
        if existing is not None:
            if existing.payload_digest != payload_digest:
                raise Layer1PersistenceConflict(
                    f"Assessment ID {assessment.assessment_id} already has a different payload"
                )
            return "existing"
        session.add(
            self._assessment_record(assessment, payload_json, payload_digest)
        )
        session.flush()
        return "stored"

    def _insert_events(
        self,
        session,
        events: Sequence[Layer1TransitionEvent],
    ) -> tuple[int, int]:
        stored = 0
        existing_count = 0
        seen_events: dict[str, str] = {}
        for event in events:
            if not isinstance(event, Layer1TransitionEvent):
                raise TypeError("events must contain Layer1TransitionEvent instances")
            payload_json, payload_digest = _event_payload(event)
            seen_digest = seen_events.get(event.event_id)
            if seen_digest is not None:
                if seen_digest != payload_digest:
                    raise Layer1PersistenceConflict(
                        f"Transition event ID {event.event_id} is duplicated with a different payload"
                    )
                existing_count += 1
                continue
            seen_events[event.event_id] = payload_digest
            previous_record = session.get(
                Layer1AssessmentRecord,
                event.previous_assessment_id,
            )
            current_record = session.get(
                Layer1AssessmentRecord,
                event.current_assessment_id,
            )
            if previous_record is None:
                raise Layer1AssessmentNotFound(
                    f"Transition event references missing assessment {event.previous_assessment_id}"
                )
            if current_record is None:
                raise Layer1AssessmentNotFound(
                    f"Transition event references missing assessment {event.current_assessment_id}"
                )
            if previous_record.symbol != event.symbol or current_record.symbol != event.symbol:
                raise Layer1PersistenceError(
                    "transition event symbol must match both referenced assessments"
                )
            if previous_record.reference_time_utc >= current_record.reference_time_utc:
                raise Layer1PersistenceError(
                    "transition event assessments must be chronologically ordered"
                )
            if previous_record.available_at_utc > current_record.available_at_utc:
                raise Layer1PersistenceError(
                    "transition event assessment availability must be monotonic"
                )
            if (
                current_record.reference_time_utc != event.reference_time_utc.isoformat()
                or current_record.available_at_utc != event.available_at_utc.isoformat()
            ):
                raise Layer1PersistenceError(
                    "transition event timestamps must match the current assessment"
                )
            existing = session.get(Layer1TransitionRecord, event.event_id)
            if existing is not None:
                if existing.payload_digest != payload_digest:
                    raise Layer1PersistenceConflict(
                        f"Transition event ID {event.event_id} has a different payload"
                    )
                existing_count += 1
                continue
            session.add(self._event_record(event, payload_json, payload_digest))
            stored += 1
        session.flush()
        return stored, existing_count

    def persist_assessment(self, assessment: Layer1Assessment) -> str:
        """Persist one immutable assessment; repeated identical writes are idempotent."""
        if not isinstance(assessment, Layer1Assessment):
            raise TypeError("assessment must be a Layer1Assessment")
        payload_json, payload_digest = _assessment_payload(assessment)
        try:
            with self.store.session() as session:
                return self._insert_assessment(
                    session,
                    assessment,
                    payload_json,
                    payload_digest,
                )
        except IntegrityError as exc:
            raise Layer1PersistenceConflict(
                f"Concurrent assessment insert conflict for {assessment.assessment_id}"
            ) from exc

    def persist_assessment_with_events(
        self,
        assessment: Layer1Assessment,
        events: Sequence[Layer1TransitionEvent],
    ) -> Layer1PersistenceResult:
        """Atomically append the current assessment and its derived transition events."""
        if not isinstance(assessment, Layer1Assessment):
            raise TypeError("assessment must be a Layer1Assessment")
        event_tuple = tuple(events)
        if any(not isinstance(event, Layer1TransitionEvent) for event in event_tuple):
            raise TypeError("events must contain Layer1TransitionEvent instances")
        for event in event_tuple:
            if event.current_assessment_id != assessment.assessment_id:
                raise Layer1PersistenceError(
                    "every transition event must reference the assessment being persisted"
                )
            if (
                event.symbol != assessment.symbol
                or event.reference_time_utc != assessment.reference_time_utc
                or event.available_at_utc != assessment.available_at_utc
            ):
                raise Layer1PersistenceError(
                    "transition event identity and timestamps must match its assessment"
                )

        payload_json, payload_digest = _assessment_payload(assessment)
        try:
            with self.store.session() as session:
                assessment_status = self._insert_assessment(
                    session,
                    assessment,
                    payload_json,
                    payload_digest,
                )
                events_stored, events_existing = self._insert_events(
                    session,
                    event_tuple,
                )
                return Layer1PersistenceResult(
                    assessment_status=assessment_status,
                    events_stored=events_stored,
                    events_existing=events_existing,
                )
        except IntegrityError as exc:
            raise Layer1PersistenceConflict(
                "Concurrent Layer 1 assessment/event persistence conflict"
            ) from exc

    def persist_transition_events(
        self,
        events: Sequence[Layer1TransitionEvent],
    ) -> tuple[int, int]:
        """Append events only when both referenced immutable assessments exist."""
        try:
            with self.store.session() as session:
                return self._insert_events(session, tuple(events))
        except IntegrityError as exc:
            raise Layer1PersistenceConflict(
                "Concurrent Layer 1 transition event persistence conflict"
            ) from exc

    def get_assessment(self, assessment_id: str) -> Layer1Assessment | None:
        with self.store.session() as session:
            record = session.get(Layer1AssessmentRecord, assessment_id)
            if record is None:
                return None
            return Layer1Assessment.model_validate_json(record.payload_json)

    def get_assessments(
        self,
        *,
        symbol: str,
        target_reference_time_utc: datetime,
        evaluation_time_utc: datetime,
        max_reference_age: timedelta,
        limit: int = 1000,
    ) -> list[Layer1Assessment]:
        """Return eligible candidates only; caller selects latest per timeframe/dimension."""
        normalized_symbol = _symbol(symbol)
        target = _utc(target_reference_time_utc, "target reference time")
        evaluation = _utc(evaluation_time_utc, "evaluation time")
        if target > evaluation:
            raise ValueError("target reference time cannot be after evaluation time")
        if not isinstance(max_reference_age, timedelta) or max_reference_age < timedelta(0):
            raise ValueError("max_reference_age must be a non-negative timedelta")
        if not 1 <= limit <= 10000:
            raise ValueError("limit must be between 1 and 10000")

        floor = (target - max_reference_age).isoformat()
        target_iso = target.isoformat()
        evaluation_iso = evaluation.isoformat()
        with self.store.session() as session:
            records = session.scalars(
                select(Layer1AssessmentRecord)
                .where(
                    Layer1AssessmentRecord.symbol == normalized_symbol,
                    Layer1AssessmentRecord.reference_time_utc >= floor,
                    Layer1AssessmentRecord.reference_time_utc <= target_iso,
                    Layer1AssessmentRecord.available_at_utc <= evaluation_iso,
                    Layer1AssessmentRecord.availability.in_(("full", "degraded")),
                )
                .order_by(
                    Layer1AssessmentRecord.reference_time_utc.desc(),
                    Layer1AssessmentRecord.available_at_utc.desc(),
                    Layer1AssessmentRecord.assessment_id.desc(),
                )
                .limit(limit)
            ).all()
        return [
            Layer1Assessment.model_validate_json(record.payload_json)
            for record in records
        ]

    def get_assessment_history(
        self,
        *,
        symbol: str,
        limit: int = 1000,
    ) -> list[Layer1Assessment]:
        normalized_symbol = _symbol(symbol)
        if not 1 <= limit <= 10000:
            raise ValueError("limit must be between 1 and 10000")
        with self.store.session() as session:
            records = session.scalars(
                select(Layer1AssessmentRecord)
                .where(Layer1AssessmentRecord.symbol == normalized_symbol)
                .order_by(
                    Layer1AssessmentRecord.reference_time_utc.desc(),
                    Layer1AssessmentRecord.available_at_utc.desc(),
                )
                .limit(limit)
            ).all()
        return [
            Layer1Assessment.model_validate_json(record.payload_json)
            for record in reversed(records)
        ]

    def get_transition_events(
        self,
        *,
        symbol: str,
        after_reference_time_utc: datetime | None = None,
        limit: int = 1000,
    ) -> list[dict]:
        normalized_symbol = _symbol(symbol)
        if not 1 <= limit <= 10000:
            raise ValueError("limit must be between 1 and 10000")
        statement = select(Layer1TransitionRecord).where(
            Layer1TransitionRecord.symbol == normalized_symbol
        )
        if after_reference_time_utc is not None:
            after = _utc(after_reference_time_utc, "event cursor")
            statement = statement.where(
                Layer1TransitionRecord.reference_time_utc > after.isoformat()
            )
        statement = statement.order_by(
            Layer1TransitionRecord.reference_time_utc.asc(),
            Layer1TransitionRecord.event_id.asc(),
        ).limit(limit)
        with self.store.session() as session:
            records = session.scalars(statement).all()
        return [json.loads(record.payload_json) for record in records]
