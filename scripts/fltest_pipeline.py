#!/usr/bin/env python3
"""
FLUX full canonical pipeline E2E test — Debian proot only.

Verifies: market data → features → panel → cs_momentum → regime →
          model → prediction → opportunity → strategy → qualification →
          EV → risk decision → signal card → Telegram broadcast.

Uses FOREX_MAJORS (model trained on forex).  Builds a cross-sectional
panel so cs_momentum is computed correctly.  Sends PAPER signal to
Telegram.

Run in Debian proot:
    cd ~/NekoAITarderV1
    python3 scripts/fltest_pipeline.py
"""
import os
import sys
import time
from pathlib import Path
from datetime import datetime, timezone

from dotenv import load_dotenv
load_dotenv()
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("USE_MOCK_MT5", "true")
os.environ.setdefault("TRADING_MODE", "SIGNAL")

# ── Imports ────────────────────────────────────────────────────────────────────
from app.telegram_bot import send_message, send_message_channel, telegram_health_check
from app.models.features import (
    build_features, detect_regime, FEATURE_NAMES, validate_features,
    build_panel,
)
from app.models import get_regime_models, get_model_id, get_model_version, get_bundle_path
from app.models.ai_model import predict_symbol, Prediction
from app.models.opportunity import build_opportunity, Direction
from app.models.strategy import select_strategy, StrategyType
from app.models.qualification import qualify_opportunity, QualificationStatus
from app.models.expected_value import compute_expected_value, CostModel
from app.models.risk_decision import make_risk_decision, RiskDecisionStatus
from app.risk_manager import RiskManager
from scripts.signal_card import format_signal_card
from config import FOREX_MAJORS
from app.market_data import fetch_market_data

print("=" * 60)
print("FLUX = Full Canonical Pipeline E2E Test")
print(f"Start: {datetime.now(timezone.utc).isoformat()}")
print("=" * 60)
print()

# ── 1. Environment ────────────────────────────────────────────────────────────
print("[1/9] Environment")
tg_ok = telegram_health_check()
print(f"  Telegram healthy: {tg_ok}")
symbols = FOREX_MAJORS
print(f"  Symbols ({len(symbols)}): {symbols}")

# ── 2. Model bundle ───────────────────────────────────────────────────────────
print("\n[2/9] Model bundle")
bundle_path = get_bundle_path()
print(f"  Path: {bundle_path}")
print(f"  Exists: {bundle_path.exists()}")
print(f"  Size: {bundle_path.stat().st_size:,} bytes")
models = get_regime_models()
print(f"  Regimes available: {sorted(models.keys())}")
print(f"  Model ID: {get_model_id()}")
print(f"  Version: {get_model_version()}")

if not models:
    print("  WARNING: No regime models loaded.")
    print("  This test needs pandas + sklearn + xgboost (Debian proot).")
    sys.exit(1)

# ── 3. Market data ────────────────────────────────────────────────────────────
print("\n[3/9] Market data (yfinance)")
all_data = {}
for sym in symbols:
    try:
        df = fetch_market_data(sym, timeframe="1h", limit=800)
        if df is None or df.empty:
            print(f"  ✗ {sym}: no data")
            continue
        all_data[sym] = df
        print(f"  ✓ {sym}: {len(df)} rows")
    except Exception as e:
        print(f"  ✗ {sym}: {e}")

if len(all_data) < 2:
    print("ERROR: Need at least 2 symbols for panel + cs_momentum.")
    sys.exit(1)

# ── 4. Build panel with cs_momentum ───────────────────────────────────────────
print("\n[4/9] Building cross-sectional panel (with cs_momentum)")
try:
    panel = build_panel(all_data)
    print(f"  Panel shape: {panel.shape}")
    print(f"  cs_momentum non-NaN: {panel['cs_momentum'].notna().sum()} / {len(panel)}")
except Exception as e:
    print(f"  ✗ Panel build failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# ── 5. Per-symbol: regime + prediction (using panel_features) ────────────────
print("\n[5/9] Features → Regime → Prediction (with panel cs_momentum)")
predictions = {}
for sym, df in all_data.items():
    try:
        feats = build_features(df)
        regime = detect_regime(df)
        # Use panel_features so cs_momentum is valid
        sym_row = panel[panel.get("symbol", "") == sym]
        if sym_row.empty:
            print(f"  ✗ {sym}: not in panel")
            continue
        panel_feats = sym_row.iloc[-1:]
        pred = predict_symbol(sym, df, panel_features=panel_feats)
        predictions[sym] = pred
        print(f"  ✓ {sym}: regime={regime}, pred={pred.predicted_return:+.4%}, "
              f"valid={pred.feature_valid}, suff={pred.sufficient_history}, "
              f"cs_momentum={pred.raw_features.get('cs_momentum', 'N/A')}")
    except Exception as e:
        print(f"  ✗ {sym}: {e}")

if not predictions:
    print("ERROR: No predictions generated.")
    sys.exit(1)

# ── 6. Opportunity + Strategy + Qualification + EV + Risk ─────────────────────
print("\n[6/9] Opportunity → Strategy → Qualification → EV → Risk")
results = {}
for sym, pred in predictions.items():
    try:
        opp = build_opportunity(pred, f"fltest-{sym}")
        strat = select_strategy(opp)
        qual = qualify_opportunity(
            opp,
            strat.strategy,
            allowed_symbols=None,
            banned_symbols=None,
            min_signal_magnitude=0.0001,
        )
        ev = compute_expected_value(opp, CostModel())
        # make_risk_decision takes (opportunity, strategy_selection, ev_result)
        rd = make_risk_decision(opp, strat, ev)

        results[sym] = {
            "opp": opp,
            "strat": strat,
            "qual": qual,
            "ev": ev,
            "rd": rd,
        }
        print(f"  ✓ {sym}: dir={opp.direction.value}, "
              f"strat={strat.strategy.value}, "
              f"qual={qual.status.value}, "
              f"EV={ev.expected_value:+.4%}, "
              f"risk={rd.status.value}")
    except Exception as e:
        print(f"  ✗ {sym}: {e}")
        import traceback
        traceback.print_exc()

if not results:
    print("ERROR: No complete pipeline results.")
    sys.exit(1)

# ── 7. Pick best signal ────────────────────────────────────────────────────────
print("\n[7/9] Selecting best signal")
best_sym = None
best_ev = -999
for sym, r in results.items():
    if r["qual"].status == QualificationStatus.PASS:
        if r["ev"].expected_value > best_ev:
            best_ev = r["ev"].expected_value
            best_sym = sym

if best_sym is None:
    print("  No PASSED qualification — using first available")
    best_sym = next(iter(results))

best = results[best_sym]
opp = best["opp"]
strat = best["strat"]
qual = best["qual"]
ev = best["ev"]
rd = best["rd"]
pred = predictions[best_sym]
df = all_data[best_sym]
entry_price = float(df["close"].iloc[-1])
print(f"  Best: {best_sym} | EV={ev.expected_value:+.4%} | "
      f"Dir={opp.direction.value} | Qual={qual.status.value} | "
      f"Regime={opp.regime} | Risk={rd.status.value}")

# ── 8. Build signal dict ───────────────────────────────────────────────────────
print("\n[8/9] Building signal dictionary")
signal_dict = {
    "signal_id": opp.id,
    "symbol": opp.symbol,
    "direction": opp.direction.value,
    "regime": opp.regime,
    "predicted_return": opp.predicted_return,
    "strategy": strat.strategy.value,
    "strategy_reason": strat.reason,
    "qualification": qual.status.value,
    "qualification_reason": qual.reason,
    "ev": ev.expected_value,
    "total_costs": ev.total_costs,
    "is_positive_ev": ev.is_positive_ev,
    "risk_decision": rd.status.value,
    "risk_decision_reason": rd.risk_reason,
    "riskmanger_reason": rd.riskmanger_reason if rd.riskmanger_reason else "",
    "risk_approved": rd.status == RiskDecisionStatus.APPROVED,
    "risk_lot": RiskManager().get_lot(),
    "entry_reference": entry_price,
    "entry_note": "Last close price — reference only, not executed",
    "sl_price": None,
    "sl_note": "SL not computed — execution plan component needed",
    "tp_price": None,
    "tp_note": "TP not computed — execution plan component needed",
    "model_id": pred.model_id,
    "model_version": pred.model_version,
    "model_artifact": pred.model_artifact,
    "feature_schema": pred.feature_schema,
    "feature_valid": pred.feature_valid,
    "sufficient_history": pred.sufficient_history,
    "timestamp": datetime.now(timezone.utc).isoformat(),
    "thesis": opp.thesis,
    "status": "PAPER_TRADE",
    "paper_warning": "MANUAL/PAPER SIGNAL — NOT EXECUTED BY FLUX",
    "paper_instruction": "Review this signal manually. Do NOT auto-execute.",
}

print(f"  Signal ID: {signal_dict['signal_id']}")
print(f"  Symbol: {signal_dict['symbol']}")
print(f"  Direction: {signal_dict['direction']}")
print(f"  Regime: {signal_dict['regime']}")
print(f"  Predicted Return: {signal_dict['predicted_return']:+.4%}")
print(f"  Strategy: {signal_dict['strategy']}")
print(f"  Qualification: {signal_dict['qualification']}")
print(f"  EV: {signal_dict['ev']:+.4%}")
print(f"  Risk Decision: {signal_dict['risk_decision']}")
print(f"  Status: {signal_dict['status']}")

# ── 9. Format + broadcast ─────────────────────────────────────────────────────
print("\n[9/9] Formatting signal card + Telegram broadcast")
card = format_signal_card(signal_dict)
print("--- Signal Card Preview ---")
print(card)
print("--- End Preview ---")

tg_token = os.getenv("TELEGRAM_BOT_TOKEN", "")
tg_chat = os.getenv("TELEGRAM_CHAT_ID", "")
tg_channel = os.getenv("TELEGRAM_CHANNEL_ID", "")

if tg_token and tg_channel:
    print(f"\n  Sending to channel: {tg_channel}")
    try:
        resp = send_message_channel(card)
        print(f"  ✓ Message sent. Response: {resp}")
        print()
        print("=" * 60)
        print("✅ PIPELINE TEST COMPLETE — SIGNAL BROADCASTED")
        print("   Check Telegram channel @NekoAICopyTrader for the signal.")
        print("=" * 60)
        sys.exit(0)
    except Exception as e:
        print(f"  ✗ Send failed: {e}")
        print()
        print("=" * 60)
        print("⚠️  PIPELINE OK but Telegram broadcast failed.")
        print("=" * 60)
        sys.exit(1)
elif tg_token and tg_chat:
    print(f"\n  Sending to chat: {tg_chat}")
    try:
        resp = send_message(card)
        print(f"  ✓ Message sent. Response: {resp}")
        print()
        print("=" * 60)
        print("✅ PIPELINE TEST COMPLETE — SIGNAL BROADCASTED")
        print("=" * 60)
        sys.exit(0)
    except Exception as e:
        print(f"  ✗ Send failed: {e}")
        sys.exit(1)
else:
    print("\n  ⚠ No Telegram configured — skipping broadcast")
    print()
    print("=" * 60)
    print("✅ PIPELINE TEST COMPLETE (no Telegram broadcast)")
    print("=" * 60)
    sys.exit(0)
