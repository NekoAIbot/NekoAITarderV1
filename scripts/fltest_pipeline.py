#!/usr/bin/env python3
"""FLUX canonical pipeline test — run in Debian proot (pandas available)."""
import os, sys, time
from pathlib import Path
from datetime import datetime, timezone
from dotenv import load_dotenv

load_dotenv()
PROJECT_ROOT = Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))

print("=" * 60)
print("FLUX CANONICAL PIPELINE TEST — DEBIAN PROOT")
print(f"Time: {datetime.now(timezone.utc).isoformat()}")
print("=" * 60)
print()

# ── Imports ──────────────────────────────────────────────────────────────────
print("--- Imports ---")
from app.telegram_bot import send_message, send_message_channel
from scripts.signal_card import format_signal_card
from app.risk_manager import RiskManager
from app.models.features import build_features, detect_regime, FEATURE_NAMES, validate_features, get_regime_models
from app.models import get_regime_models, get_model_id, get_model_version, get_bundle_path
from app.models.ai_model import predict_symbol, Prediction
from app.models.opportunity import build_opportunity, Direction
from app.models.strategy import select_strategy, StrategyType
from app.models.qualification import qualify_opportunity, QualificationStatus
from app.models.expected_value import compute_expected_value, CostModel
from app.market_data import fetch_market_data
from config import get_today_symbols
print("OK: all imports")
print()

# ── Model ────────────────────────────────────────────────────────────────────
print("--- Model ---")
bundle_path = get_bundle_path()
print(f"Bundle: {bundle_path}")
print(f"Exists: {bundle_path.exists()}")
print(f"Model ID: {get_model_id()}")
print(f"Version: {get_model_version()}")

_models = get_regime_models()
print(f"Regime models: {len(_models)} (keys: {sorted(_models.keys())})")
print()

# ── Scan symbols ─────────────────────────────────────────────────────────────
symbols = get_today_symbols()
print(f"--- Scanning {len(symbols)} symbols ---")
print()

signals = []
for idx, sym in enumerate(symbols):
    if idx >= 7:
        print(f"... (showing first 7 of {len(symbols)})")
        break

    print(f"═══ {sym} ═══")

    # Market data
    try:
        df = fetch_market_data(sym, timeframe="1h", limit=800)
        if df is None or df.empty:
            print(f"  ❌ No data")
            continue
        last_close = float(df["close"].iloc[-1])
        print(f"  ✅ Data: {len(df)} rows, close={last_close:.5f}")
    except Exception as e:
        print(f"  ❌ Data: {e}")
        continue

    # Features
    try:
        feats = build_features(df)
        ok, missing, reason = validate_features(feats)
        if not ok:
            print(f"  ⚠️ Features invalid: {missing}")
            continue
        print(f"  ✅ Features: {feats.shape[1]} cols x {feats.shape[0]} rows")
    except Exception as e:
        print(f"  ❌ Features: {e}")
        continue

    # Regime
    try:
        regime = detect_regime(df)
        print(f"  🌐 Regime: {regime}")
    except Exception as e:
        print(f"  ❌ Regime: {e}")
        continue

    # Predict
    try:
        pred = predict_symbol(df, sym)
        print(f"  🎯 Pred: {pred.predicted_return:+.4%} (regime={pred.regime}, valid={pred.feature_valid})")
    except Exception as e:
        print(f"  ❌ Predict: {e}")
        continue

    # Opportunity
    try:
        opp = build_opportunity(pred, f"paper-{sym}-{int(time.time())}")
        print(f"  📝 Opp: {opp.direction} | mag={opp.magnitude:.4%} | thesis={opp.thesis[:60]}...")
    except Exception as e:
        print(f"  ❌ Opp: {e}")
        continue

    # Strategy
    sel = select_strategy(opp)
    print(f"  🎯 Strategy: {sel.strategy.value}")
    if sel.strategy == StrategyType.NO_TRADE:
        print(f"  ⏭️  No trade — skipping")
        continue

    # Qualification
    qual = qualify_opportunity(opp, sel.strategy, min_signal_magnitude=0.0001)
    print(f"  🔐 Qual: {qual.status.value}")
    if not qual.is_pass():
        print(f"  ⏭️  Not qualified — skipping")
        continue

    # EV
    try:
        ev = compute_expected_value(opp, CostModel())
        print(f"  💰 EV: {ev.expected_value:+.4%} (positive={ev.is_positive_ev})")
    except Exception as e:
        print(f"  ❌ EV: {e}")
        continue

    # Risk
    rm = RiskManager()
    approved = rm.risk_approve_intent(
        opp.symbol,
        "BUY" if opp.direction == Direction.LONG else "SELL",
        rm.get_lot(),
    )
    print(f"  🛡️  Risk: {'APPROVED' if approved else 'REJECTED'} (lot={rm.get_lot():.5f})")

    if not approved:
        continue

    # Build signal dict
    signal_dict = {
        "signal_id": opp.id,
        "symbol": opp.symbol,
        "direction": opp.direction.value,
        "regime": opp.regime,
        "predicted_return": opp.predicted_return,
        "strategy": sel.strategy.value,
        "qualification": qual.status.value,
        "ev": ev.expected_value,
        "risk_decision": "APPROVED" if approved else "REJECTED",
        "risk_lot": rm.get_lot(),
        "model_id": pred.model_id,
        "model_version": pred.model_version,
        "feature_schema": pred.feature_schema,
        "feature_valid": pred.feature_valid,
        "sufficient_history": pred.sufficient_history,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "thesis": opp.thesis,
        "entry_reference": last_close,
        "status": "PAPER_TRADE",
        "paper_warning": "MANUAL/PAPER SIGNAL — NOT EXECUTED BY FLUX",
        "sl_price": None,
        "tp_price": None,
    }

    signals.append(signal_dict)
    print(f"  ✅ SIGNAL READY")
    print()

# ── Results ──────────────────────────────────────────────────────────────────
print("=" * 60)
print(f"Signals generated: {len(signals)}")
print(f"Time: {datetime.now(timezone.utc).isoformat()}")
print("=" * 60)
print()

if not signals:
    print("⚠️  No signals generated — checking why...")
    print()
    print("Possible reasons:")
    print("  1. Market data fetch failed (API keys, network)")
    print("  2. Feature validation failed (insufficient history)")
    print("  3. Model prediction failed (model load error)")
    print("  4. Strategy selected NO_TRADE (signal too weak)")
    print("  5. Qualification failed (threshold not met)")
    print("  6. EV negative (costs exceed predicted return)")
    print("  7. RiskManager rejected (lot out of bounds)")
    print()
    summary = (
        f"📊 FLUX Pipeline Test — NO SIGNALS\n"
        f"🕒 {datetime.now(timezone.utc).isoformat()}\n"
        f"⚠️  No qualified signals in this cycle\n"
        f"📡 PAPER ONLY — NOT EXECUTED"
    )
    send_message_channel(summary)
    print("✅ 'No signals' summary sent to Telegram")
    sys.exit(0)

# ── Broadcast startup ────────────────────────────────────────────────────────
startup = (
    f"🤖 FLUX SIGNAL/PAPER — DEBIAN TEST\n"
    f"🕒 {datetime.now(timezone.utc).isoformat()}\n"
    f"📡 {len(signals)} signal(s) found\n"
    f"⚠️  PAPER ONLY — NOT EXECUTED BY FLUX"
)
send_message_channel(startup)
print("✅ Startup sent to Telegram")
print()

# ── Broadcast each signal ────────────────────────────────────────────────────
for sig in signals:
    print(f"Broadcasting {sig['symbol']} {sig['direction']}...")
    try:
        card = format_signal_card(sig)
        send_message_channel(card)
        print(f"  ✅ Card sent")
    except Exception as e:
        print(f"  ❌ Card failed: {e}")
        lines = [
            "⚡ FLUX PAPER SIGNAL",
            "",
            f"Symbol: {sig['symbol']}",
            f"Direction: {sig['direction']}",
            f"Predicted Return: {sig['predicted_return']:+.4%}",
            f"Strategy: {sig['strategy']}",
            f"Qual: {sig['qualification']}",
            f"EV: {sig['ev']:+.4%}",
            f"Risk: APPROVED (lot={sig['risk_lot']:.5f})",
            f"Model: {sig['model_id']}",
            f"Status: MANUAL/PAPER — NOT EXECUTED BY FLUX",
        ]
        send_message_channel("\n".join(lines))
        print(f"  ✅ Text sent")
    print()

# ── Final summary ────────────────────────────────────────────────────────────
summary = (
    f"📊 FLUX Pipeline Test Complete\n"
    f"🕒 {datetime.now(timezone.utc).isoformat()}\n"
    f"📡 Signals: {len(signals)}\n"
    f"⚠️  PAPER ONLY — NOT EXECUTED BY FLUX\n"
    f"🤖 Model: {get_model_id()}"
)
send_message_channel(summary)
print("✅ Final summary sent to Telegram")
print()
print("DONE.")
