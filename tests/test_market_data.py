import importlib.util
import pathlib
import sys

import pytest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
MARKET_DATA_PATH = PROJECT_ROOT / "app" / "market_data.py"


def test_market_data_has_no_synthetic_fallback():
    source = MARKET_DATA_PATH.read_text(encoding="utf-8")
    assert "np.random.rand(limit)" not in source
    assert "Final safe fallback" not in source


def test_fetch_market_data_raises_when_all_providers_fail(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "app.market_data", MARKET_DATA_PATH
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["app.market_data"] = module
    spec.loader.exec_module(module)

    def fake_fetch(*args, **kwargs):
        raise RuntimeError("provider down")

    monkeypatch.setattr(module, "fetch_yfinance", fake_fetch)
    monkeypatch.setattr(module, "fetch_twelvedata", fake_fetch)
    monkeypatch.setattr(module, "fetch_alphavantage", fake_fetch)
    monkeypatch.setattr(module, "_read_cache", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "_write_cache", lambda *args, **kwargs: None)

    with pytest.raises(ValueError):
        module.fetch_market_data("EURUSD", "1m", 10)
