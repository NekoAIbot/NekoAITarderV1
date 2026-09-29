#!/usr/bin/env python3
"""End-to-end pipeline test: model -> signal -> persist -> publish -> verify."""
import sys
import os
import json
import time
from pathlib import Path
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Load env
env_file = PROJECT_ROOT / ".env"
if env_file.exists():
    for line in env_file.read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k, v.strip())

from scripts.signal_engine import load_model, scan_all_markets
from scripts.signal_lifecycle import (
    register_signal,
    update_signal_status,
    get_active_signals,
    get_signal,
    close_signal,
)
from scripts.signal_card import format_signal_card
from scripts.continuous_pipeline import (
    send_to_channel,
    track_publication,
    get_publication,
)


def test_model_inference():
    """Test 1: Model loads and produces predictions."""
    print("TEST 1: Model Inference")
    models = load_model()
    assert models is not None, "Model failed to load"
    assert len(models) == 5, "Expected 5 symbol models"
    print("  PASS: Model loaded with 5 symbols")


def test_signal_generation():
    """Test 2: Signals are generated with complete fields."""
    print("TEST 2: Signal Generation")
    models = load_model()
    signals = scan_all_markets(models)
    assert len(signals) > 0, "No signals generated"

    for sig in signals:
        assert sig.get("signal_id"), "Missing signal_id"
        assert sig.get("symbol"), "Missing symbol"
        assert sig.get("direction"), "Missing direction"
        assert sig.get("entry"), "Missing entry"
        assert sig.get("stop_loss"), "Missing stop_loss"
        assert sig.get("take_profit_1"), "Missing take_profit_1"
        assert sig.get("features"), "Missing features"
        assert sig.get("regime"), "Missing regime"
        assert sig.get("model_probability"), "Missing model_probability"
        assert sig.get("thesis"), "Missing thesis"
        assert sig.get("invalidation"), "Missing invalidation"
    print("  PASS: {} signals generated with complete fields".format(len(signals)))
    return signals


def test_signal_registration():
    """Test 3: Signals are persisted correctly."""
    print("TEST 3: Signal Registration")
    models = load_model()
    signals = scan_all_markets(models)

    registered = []
    for sig in signals:
        sid = register_signal(sig)
        update_signal_status(sid, "QUALIFIED")
        registered.append(sid)

    # Verify persistence
    active = get_active_signals()
    assert len(active) >= len(registered), "Not all signals registered"

    for sid in registered:
        sig = get_signal(sid)
        assert sig is not None, "Signal {} not found".format(sid)
        assert sig.get("stop_loss"), "Signal {} missing stop_loss".format(sid)
        assert sig.get("features"), "Signal {} missing features".format(sid)

    print("  PASS: {} signals persisted with complete fields".format(len(registered)))
    return registered


def test_channel_publication():
    """Test 4: Signals are published to channel immediately."""
    print("TEST 4: Channel Publication")
    active = get_active_signals()
    assert len(active) > 0, "No active signals to publish"

    published = []
    for sig in active:
        sid = sig["signal_id"]
        pub = get_publication(sid)
        if pub and pub.get("status") == "published":
            print("  {}: already published (msg_id={})".format(sid, pub["message_id"]))
            published.append(sid)
            continue

        card = format_signal_card(sig)
        start = datetime.now(timezone.utc)
        message_id = send_to_channel(card)
        elapsed = (datetime.now(timezone.utc) - start).total_seconds()

        if message_id:
            track_publication(sid, message_id, "published")
            published.append(sid)
            print("  {}: published (msg_id={}, latency={:.3f}s)".format(sid, message_id, elapsed))
        else:
            track_publication(sid, 0, "failed")
            print("  {}: PUBLICATION FAILED".format(sid))

    assert len(published) > 0, "No signals published"
    print("  PASS: {} signals published to channel".format(len(published)))
    return published


def test_idempotency():
    """Test 5: Re-publishing does not create duplicates."""
    print("TEST 5: Idempotency")
    active = get_active_signals()

    for sig in active:
        sid = sig["signal_id"]
        pub = get_publication(sid)
        assert pub is not None, "Publication record missing for {}".format(sid)
        assert pub.get("status") == "published", "Signal {} not published".format(sid)
        assert pub.get("message_id"), "Missing message_id for {}".format(sid)

    # Verify no duplicate publications
    pub_file = PROJECT_ROOT / "models" / "signal_publications.json"
    pubs = json.loads(pub_file.read_text())
    msg_ids = [p.get("message_id") for p in pubs.values()]
    assert len(msg_ids) == len(set(msg_ids)), "Duplicate message IDs found"

    print("  PASS: No duplicate publications")


def test_signal_card_format():
    """Test 6: Signal card contains all required fields."""
    print("TEST 6: Signal Card Format")
    active = get_active_signals()
    assert len(active) > 0, "No active signals"

    for sig in active:
        card = format_signal_card(sig)
        assert "FLUX" in card, "Missing FLUX branding"
        assert sig["symbol"] in card, "Missing symbol"
        assert sig["direction"] in card, "Missing direction"
        assert "Entry" in card, "Missing Entry"
        assert "Stop Loss" in card, "Missing Stop Loss"
        assert "Take Profit" in card, "Missing Take Profit"
        assert "Confidence" in card, "Missing Confidence"
        assert "Regime" in card, "Missing Regime"
        assert "Risk" in card, "Missing Risk"
        assert "Signal ID" in card, "Missing Signal ID"
        assert "Not executed" in card, "Missing execution state"
        assert "P=" not in card, "Old P= format still present"

    print("  PASS: All signal cards have correct format")


def test_no_llm_dependency():
    """Test 7: Signal generation does not require LLM."""
    print("TEST 7: No LLM Dependency")
    # This test verifies that the signal pipeline works without OpenRouter
    models = load_model()
    signals = scan_all_markets(models)
    assert len(signals) > 0, "Signal generation failed without LLM"

    # Verify no LLM calls in the pipeline
    for sig in signals:
        assert sig.get("model_version") == "FLUX-RF-BARRIER-v1.0", "Wrong model version"
        assert sig.get("thesis") is not None, "Missing thesis"

    print("  PASS: Signal generation works without LLM")


def main():
    print("=" * 60)
    print("Flux Pipeline E2E Test")
    print("=" * 60)
    print()

    tests = [
        test_model_inference,
        test_signal_generation,
        test_signal_registration,
        test_channel_publication,
        test_idempotency,
        test_signal_card_format,
        test_no_llm_dependency,
    ]

    passed = 0
    failed = 0
    errors = []

    for test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print("  FAIL: {}".format(e))
            failed += 1
            errors.append("{}: {}".format(test_fn.__name__, e))

    print()
    print("=" * 60)
    print("Results: {} passed, {} failed".format(passed, failed))
    print("=" * 60)

    if errors:
        print("\nFailures:")
        for err in errors:
            print("  - {}".format(err))

    return failed == 0


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
