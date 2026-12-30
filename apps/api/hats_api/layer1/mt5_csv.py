"""Strict MT5 tab-delimited quote-history importer with bid/ask state reconstruction."""
from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal, DecimalException
from pathlib import Path
from types import MappingProxyType
from collections.abc import Mapping

from hats_api.layer1.hourly_aggregation import CanonicalQuoteEnvelope
from hats_api.market_data import QuoteTickEvent


FTMO_MT5_SERVER_OFFSET_2026_11_26_MINUTES = 120
MT5_REQUIRED_COLUMNS = ("<DATE>", "<TIME>", "<BID>", "<ASK>", "<LAST>", "<VOLUME>", "<FLAGS>")


class MT5CsvImportError(ValueError):
    """Raised when an MT5 quote export cannot be reconstructed without guessing."""


@dataclass(frozen=True, slots=True)
class MT5CsvImportConfig:
    symbol: str
    source: str
    stream_epoch: str
    timezone_offset_minutes: int
    delimiter: str = "\t"
    date_format: str = "%Y.%m.%d"
    time_format: str = "%H:%M:%S.%f"

    def __post_init__(self) -> None:
        if not self.symbol.strip() or not self.source.strip() or not self.stream_epoch.strip():
            raise MT5CsvImportError("symbol, source, and stream_epoch are required")
        if isinstance(self.timezone_offset_minutes, bool) or not isinstance(self.timezone_offset_minutes, int) or not -840 <= self.timezone_offset_minutes <= 840:
            raise MT5CsvImportError("timezone_offset_minutes must be an explicit offset within +/-14 hours")
        if not isinstance(self.delimiter, str) or len(self.delimiter) != 1:
            raise MT5CsvImportError("delimiter must be one character")
        if not self.date_format or not self.time_format:
            raise MT5CsvImportError("date_format and time_format must be explicit")


@dataclass(frozen=True, slots=True)
class MT5CsvImportReport:
    file_sha256: str
    symbol: str
    source: str
    source_timezone_offset_minutes: int
    raw_row_count: int
    emitted_quote_count: int
    warmup_row_count: int
    flag_counts: Mapping[int, int]
    duplicate_timestamp_group_count: int
    first_quote_time_utc: datetime | None
    last_quote_time_utc: datetime | None


@dataclass(frozen=True, slots=True)
class MT5CsvImportResult:
    events: tuple[CanonicalQuoteEnvelope, ...]
    report: MT5CsvImportReport


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _decimal_field(raw: str | None, name: str, *, required: bool) -> Decimal | None:
    if raw is None or not raw.strip():
        if required:
            raise MT5CsvImportError(f"updated {name} field is empty")
        return None
    try:
        value = Decimal(raw.strip())
    except DecimalException as exc:
        raise MT5CsvImportError(f"invalid {name} decimal") from exc
    if not value.is_finite() or value <= 0:
        raise MT5CsvImportError(f"{name} must be a finite positive price")
    return value


def _parse_timestamp(date_text: str, time_text: str, config: MT5CsvImportConfig) -> datetime:
    try:
        local_naive = datetime.strptime(
            f"{date_text.strip()} {time_text.strip()}",
            f"{config.date_format} {config.time_format}",
        )
    except ValueError as exc:
        raise MT5CsvImportError("DATE/TIME does not match the configured MT5 timestamp format") from exc
    source_tz = timezone(timedelta(minutes=config.timezone_offset_minutes))
    return local_naive.replace(tzinfo=source_tz).astimezone(UTC)


def import_mt5_quote_csv(
    path: str | Path,
    *,
    config: MT5CsvImportConfig,
) -> MT5CsvImportResult:
    """Reconstruct full quotes from MT5 flags 2/4/6; never interpret LAST/VOLUME as trades."""
    source_path = Path(path)
    if not source_path.is_file():
        raise MT5CsvImportError("MT5 CSV file does not exist")
    file_digest = _sha256_file(source_path)
    current_bid: Decimal | None = None
    current_ask: Decimal | None = None
    events: list[CanonicalQuoteEnvelope] = []
    flag_counts = {2: 0, 4: 0, 6: 0}
    raw_rows = 0
    warmup_rows = 0
    duplicate_groups = 0
    previous_timestamp: datetime | None = None
    current_timestamp_group_size = 0

    with source_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter=config.delimiter)
        if reader.fieldnames is None or tuple(reader.fieldnames) != MT5_REQUIRED_COLUMNS:
            raise MT5CsvImportError(
                f"unexpected MT5 header; expected exact columns {MT5_REQUIRED_COLUMNS}"
            )
        for row_number, row in enumerate(reader, start=1):
            raw_rows += 1
            try:
                timestamp = _parse_timestamp(row["<DATE>"], row["<TIME>"], config)
                flag = int(row["<FLAGS>"].strip())
            except (KeyError, AttributeError, ValueError) as exc:
                raise MT5CsvImportError(f"invalid timestamp or FLAGS at CSV row {row_number + 1}") from exc
            if flag not in flag_counts:
                raise MT5CsvImportError(f"unsupported MT5 FLAGS value {flag} at CSV row {row_number + 1}")
            if previous_timestamp is not None and timestamp < previous_timestamp:
                raise MT5CsvImportError(f"out-of-order timestamp at CSV row {row_number + 1}")
            if timestamp == previous_timestamp:
                current_timestamp_group_size += 1
            else:
                if current_timestamp_group_size > 1:
                    duplicate_groups += 1
                current_timestamp_group_size = 1
            previous_timestamp = timestamp

            bid_value = _decimal_field(row.get("<BID>"), "BID", required=flag in (2, 6))
            ask_value = _decimal_field(row.get("<ASK>"), "ASK", required=flag in (4, 6))
            if flag in (2, 6):
                current_bid = bid_value
            elif bid_value is not None and current_bid is not None and bid_value != current_bid:
                raise MT5CsvImportError(f"BID changed without FLAGS indicating bid update at row {row_number + 1}")
            if flag in (4, 6):
                current_ask = ask_value
            elif ask_value is not None and current_ask is not None and ask_value != current_ask:
                raise MT5CsvImportError(f"ASK changed without FLAGS indicating ask update at row {row_number + 1}")

            flag_counts[flag] += 1
            if current_bid is None or current_ask is None:
                warmup_rows += 1
                continue
            if current_ask < current_bid:
                raise MT5CsvImportError(f"reconstructed quote is crossed at CSV row {row_number + 1}")

            quote = QuoteTickEvent(
                symbol=config.symbol,
                timestamp_utc=timestamp,
                bid=current_bid,
                ask=current_ask,
                source=config.source,
                sequence=row_number,
                source_timestamp=f"{row['<DATE>']} {row['<TIME>']}",
            )
            event_id = hashlib.sha256(f"{file_digest}:{row_number}".encode()).hexdigest()
            events.append(CanonicalQuoteEnvelope(
                quote=quote,
                received_at_utc=timestamp,
                stream_epoch=config.stream_epoch,
                event_id=event_id,
            ))

    if current_timestamp_group_size > 1:
        duplicate_groups += 1
    if not events:
        raise MT5CsvImportError("file produced no complete bid/ask quote observations")
    report = MT5CsvImportReport(
        file_sha256=file_digest,
        symbol=config.symbol.strip().upper(),
        source=config.source.strip(),
        source_timezone_offset_minutes=config.timezone_offset_minutes,
        raw_row_count=raw_rows,
        emitted_quote_count=len(events),
        warmup_row_count=warmup_rows,
        flag_counts=MappingProxyType(dict(flag_counts)),
        duplicate_timestamp_group_count=duplicate_groups,
        first_quote_time_utc=events[0].quote.timestamp_utc,
        last_quote_time_utc=events[-1].quote.timestamp_utc,
    )
    return MT5CsvImportResult(events=tuple(events), report=report)
