from datetime import UTC, datetime
from decimal import Decimal

import pytest

from hats_api.layer1.mt5_csv import (
    MT5CsvImportConfig,
    MT5CsvImportError,
    import_mt5_quote_csv,
)


HEADER = "<DATE>\t<TIME>\t<BID>\t<ASK>\t<LAST>\t<VOLUME>\t<FLAGS>\n"


def config():
    return MT5CsvImportConfig(
        symbol="eurusd", source="ftmo-mt5", stream_epoch="ftmo-demo-file-1",
        timezone_offset_minutes=120,
    )


def test_importer_reconstructs_side_specific_updates_and_preserves_duplicate_ms(tmp_path):
    path = tmp_path / "EURUSD_ticks.csv"
    path.write_text(
        HEADER
        + "2026.11.26\t10:00:00.000\t1.1000\t1.1002\t\t\t6\n"
        + "2026.11.26\t10:00:00.001\t1.1001\t1.1002\t\t\t2\n"
        + "2026.11.26\t10:00:00.001\t1.1001\t1.1003\t\t\t4\n"
        + "2026.11.26\t10:00:01.000\t1.1002\t1.1003\t\t\t2\n",
        encoding="utf-8",
    )

    result = import_mt5_quote_csv(path, config=config())

    assert len(result.events) == 4
    assert result.events[0].quote.timestamp_utc == datetime(2026, 11, 26, 8, 0, tzinfo=UTC)
    assert result.events[2].quote.sequence > result.events[1].quote.sequence
    assert result.events[1].quote.ask == Decimal("1.1002")
    assert result.events[2].quote.bid == Decimal("1.1001")
    assert result.events[2].quote.ask == Decimal("1.1003")
    assert result.report.raw_row_count == 4
    assert result.report.flag_counts == {2: 2, 4: 1, 6: 1}
    assert result.report.duplicate_timestamp_group_count == 1
    assert result.report.source_timezone_offset_minutes == 120


def test_importer_waits_until_both_sides_are_known(tmp_path):
    path = tmp_path / "warmup.csv"
    path.write_text(
        HEADER
        + "2026.11.26\t10:00:00.000\t1.1000\t\t\t\t2\n"
        + "2026.11.26\t10:00:00.100\t\t1.1002\t\t\t4\n",
        encoding="utf-8",
    )
    result = import_mt5_quote_csv(path, config=config())
    assert result.report.warmup_row_count == 1
    assert len(result.events) == 1
    assert result.events[0].quote.bid == Decimal("1.1000")
    assert result.events[0].quote.ask == Decimal("1.1002")


def test_importer_rejects_ambiguous_timezone_bad_flags_and_crossed_quotes(tmp_path):
    path = tmp_path / "invalid.csv"
    path.write_text(
        HEADER
        + "2026.11.26\t10:00:00.000\t1.1000\t1.1002\t\t\t6\n"
        + "2026.11.26\t10:00:01.000\t1.1003\t1.1001\t\t\t6\n",
        encoding="utf-8",
    )
    with pytest.raises(MT5CsvImportError, match="crossed"):
        import_mt5_quote_csv(path, config=config())

    path.write_text(
        HEADER + "2026.11.26\t10:00:00.000\t1.1000\t1.1002\t\t\t1\n",
        encoding="utf-8",
    )
    with pytest.raises(MT5CsvImportError, match="FLAGS"):
        import_mt5_quote_csv(path, config=config())

    with pytest.raises(MT5CsvImportError, match="explicit offset"):
        MT5CsvImportConfig(
            symbol="EURUSD", source="ftmo", stream_epoch="x",
            timezone_offset_minutes=None,
        )
