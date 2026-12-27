import csv
from pathlib import Path

from gamma_data import REQUIRED_COLUMNS


ROOT = Path(__file__).resolve().parents[1]


def test_iv_template_has_explicit_iv_column():
    with (ROOT / "data" / "options_snapshot.template.csv").open(encoding="utf-8") as handle:
        fields = set(next(csv.reader(handle)))
    assert REQUIRED_COLUMNS.issubset(fields)
    assert "implied_volatility" in fields


def test_quote_template_has_bid_ask_for_iv_inference():
    with (ROOT / "data" / "options_snapshot_quotes.template.csv").open(encoding="utf-8") as handle:
        fields = set(next(csv.reader(handle)))
    assert REQUIRED_COLUMNS.issubset(fields)
    assert {"bid_price", "ask_price"}.issubset(fields)
    assert "implied_volatility" not in fields
