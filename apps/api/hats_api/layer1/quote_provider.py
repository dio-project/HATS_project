"""Provider adapter boundary for canonical live and historical quote events."""
from __future__ import annotations

from datetime import datetime
from typing import Mapping, Protocol, runtime_checkable

from hats_api.layer1.hourly_aggregation import CanonicalQuoteEnvelope


@runtime_checkable
class QuoteProviderAdapter(Protocol):
    """Translate provider payloads without computing features or repairing quotes."""

    @property
    def source_id(self) -> str:
        """Stable provider/source identifier."""

    def normalize(
        self,
        payload: Mapping[str, object],
        *,
        received_at_utc: datetime,
        stream_epoch: str,
    ) -> CanonicalQuoteEnvelope:
        """Return a validated canonical event or raise a provider validation error."""
