#!/usr/bin/env python3
"""Flux Premium Signal Card — clean, professional, copyable."""
from typing import Dict, Any, List, Optional
from datetime import datetime, timezone


def format_signal_card(signal: Dict[str, Any]) -> str:
    """Format a qualified signal as a premium Telegram card.

    Clean layout with individually copyable prices.
    No decorative characters around values.
    No Invalidation section.
    Dynamic TP count.
    """
    direction = signal.get("direction", "N/A")
    symbol = signal.get("symbol", "N/A")
    entry = signal.get("entry_reference", signal.get("entry", 0))
    sl = signal.get("sl_price", signal.get("stop_loss", signal.get("sl", 0)))

    # Build TP levels: prefer tp_price/take_profit, fallback to tp_levels/tp_N
    tp_levels = signal.get("tp_levels", [])
    if not tp_levels:
        tp = signal.get("tp_price", signal.get("take_profit", None))
        if tp:
            tp_levels = [tp]
    if not tp_levels:
        for i in range(1, 6):
            tp = signal.get(f"take_profit_{i}")
            if tp:
                tp_levels.append(tp)

    # RF Barrier-specific fields
    rf_prob = signal.get("model_probability", signal.get("confidence", 0))
    rf_threshold = signal.get("threshold", None)
    sma50_qual = signal.get("sma50_qualification", None)
    atr_val = signal.get("atr", None)
    tf = signal.get("timeframe", None)
    regime = signal.get("regime", "N/A")
    volatility = signal.get("volatility", "N/A")
    structure = signal.get("structure", "N/A")
    thesis = signal.get("thesis", "N/A")
    signal_id = signal.get("signal_id", "N/A")
    model_version = signal.get("model_version", "FLUX-RF-BARRIER-v1.0")
    status = signal.get("status", "QUALIFIED")

    # Support both signal_time and created_at
    created_at = signal.get("signal_time", signal.get("created_at", ""))

    # Format timestamp
    time_str = ""
    if created_at:
        try:
            dt = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
            time_str = dt.strftime("%d %b %Y · %H:%M UTC")
        except Exception:
            time_str = created_at

    # Direction emoji
    dir_emoji = "🟢" if direction == "LONG" else "🔴" if direction == "SHORT" else "⚪"

    lines = [
        "━━━━━━━━━━━━━━━━━━",
        "⚡ FLUX — QUALIFIED TRADE SIGNAL",
        "━━━━━━━━━━━━━━━━━━",
        "",
        f"Asset: {symbol}",
        f"Direction: {dir_emoji} {direction}",
        "",
    ]

    if time_str:
        lines.extend([
            "🕒 Signal Time:",
            time_str,
            "",
        ])

    # Entry
    lines.extend([
        "💰 ENTRY",
        f"`{entry:.5f}`" if entry else "`N/A`",
        "",
    ])

    # Stop Loss
    lines.extend([
        "🛑 STOP LOSS",
        f"`{sl:.5f}`" if sl else "`Not computed — execution plan needed`",
        "",
    ])

    # Take Profits — dynamic count
    if tp_levels:
        lines.append("🎯 TAKE PROFIT")
        for i, tp in enumerate(tp_levels):
            lines.append(f"TP{i+1}")
            lines.append(f"`{tp:.5f}`")
        lines.append("")

    # Model info
    confidence_val = signal.get("model_probability", signal.get("confidence", None))
    pred_return = signal.get("predicted_return", None)
    if confidence_val is not None and confidence_val > 0:
        conf_display = confidence_val
    elif pred_return is not None:
        conf_display = abs(pred_return)
    else:
        conf_display = 0.0
    volatility = signal.get("volatility", signal.get("vol_regime", "N/A"))
    structure = signal.get("structure", "N/A")

    lines.extend([
        "📊 Model:",
        f"Confidence: {conf_display * 100:.1f}%",
        f"Regime: {regime}",
        f"Volatility: {volatility}",
        f"Structure: {structure}",
        "",
    ])

    # RF Barrier-specific fields
    if rf_prob is not None and rf_threshold is not None:
        lines.extend([
            f"RF: {rf_prob * 100:.1f}%",
            f"THRESHOLD: {rf_threshold * 100:.1f}%",
            "",
        ])
    if sma50_qual is not None:
        lines.append(f"SMA50: {sma50_qual}")
    if atr_val is not None:
        lines.append(f"ATR14: {atr_val:.5f}")
    if tf is not None:
        lines.append(f"TIMEFRAME: {tf}")
    lines.append("")

    # Thesis
    if thesis and thesis != "N/A":
        lines.extend([
            "🧠 Flux Analysis:",
            thesis,
            "",
        ])

    # Paper-trade warning
    paper_warning = signal.get("paper_warning", signal.get("paper_note", ""))
    if paper_warning:
        lines.extend([
            "📋 PAPER/MANUAL:",
            paper_warning,
            "",
        ])

    # Risk warning
    lines.extend([
        "⚠️ Risk:",
        "Market conditions can change rapidly. This signal represents Flux market intelligence and does not guarantee an outcome.",
        "",
        "Execution:",
        "Not executed",
        "",
        "Model:",
        model_version,
        "",
        "Signal ID:",
        f"`{signal_id}`",
        "",
        "━━━━━━━━━━━━━━━━━━",
    ])

    return "\n".join(lines)


def format_signal_compact(signal: Dict[str, Any]) -> str:
    """Format a compact signal summary for list display."""
    direction = signal.get("direction", "N/A")
    symbol = signal.get("symbol", "N/A")
    entry = signal.get("entry", 0)
    confidence = signal.get("model_probability", signal.get("confidence", 0))
    status = signal.get("status", "N/A")
    signal_id = signal.get("signal_id", "N/A")

    dir_emoji = "🟢" if direction == "LONG" else "🔴" if direction == "SHORT" else "⚪"

    return (
        f"{dir_emoji} {symbol} {direction} @ {entry:.5f} "
        f"(Confidence: {confidence * 100:.0f}%) "
        f"[{status}] "
        f"`{signal_id}`"
    )


def format_pre_signal(signal: Dict[str, Any]) -> str:
    """Format a pre-signal announcement for the public channel."""
    direction = signal.get("direction", "N/A")
    symbol = signal.get("symbol", "N/A")
    entry = signal.get("entry", 0)
    regime = signal.get("regime", "N/A")
    volatility = signal.get("volatility", "N/A")
    confidence = signal.get("model_probability", signal.get("confidence", 0))

    dir_emoji = "🟢" if direction == "LONG" else "🔴" if direction == "SHORT" else "⚪"

    lines = [
        "━━━━━━━━━━━━━━━━━━",
        "⚡ FLUX — PRELIMINARY SIGNAL",
        "━━━━━━━━━━━━━━━━━━",
        "",
        f"Asset: {symbol}",
        f"Direction: {dir_emoji} {direction}",
        "",
        "💰 ENTRY",
        f"`{entry:.5f}`",
        "🛑 STOP LOSS",
        "`Not yet computed`",
        "",
        "📊 Model:",
        f"Regime: {regime}",
        f"Volatility: {volatility}",
        f"Confidence: {confidence * 100:.0f}%",
        "",
        "⚠️ Preliminary — subject to qualification review.",
        "",
        "━━━━━━━━━━━━━━━━━━",
    ]

    return "\n".join(lines)


def format_signal_outcome(signal: Dict[str, Any]) -> str:
    """Format a final signal outcome."""
    direction = signal.get("direction", "N/A")
    symbol = signal.get("symbol", "N/A")
    entry = signal.get("entry", 0)
    sl = signal.get("stop_loss", signal.get("sl", 0))

    # Build TP levels from take_profit_N or tp_levels
    tp_levels = signal.get("tp_levels", [])
    if not tp_levels:
        for i in range(1, 6):
            tp = signal.get(f"take_profit_{i}")
            if tp:
                tp_levels.append(tp)

    signal_id = signal.get("signal_id", "N/A")
    status = signal.get("status", "CLOSED")
    close_reason = signal.get("close_reason", signal.get("outcome", "N/A"))
    theoretical_r = signal.get("theoretical_r", signal.get("realized_r", 0.0))
    tp_hits = signal.get("tp_hits", [])

    dir_emoji = "🟢" if direction == "LONG" else "🔴" if direction == "SHORT" else "⚪"

    # Determine outcome description
    if status == "WON":
        outcome_desc = "✅ TRADE WON"
    elif status == "LOST":
        outcome_desc = "❌ TRADE LOST"
    elif status == "BREAKEVEN":
        outcome_desc = "⚖️ BREAKEVEN"
    else:
        outcome_desc = f"📊 {status}"

    lines = [
        "━━━━━━━━━━━━━━━━━━",
        "⚡ FLUX — TRADE OUTCOME",
        "━━━━━━━━━━━━━━━━━━",
        "",
        f"Asset: {symbol}",
        f"Direction: {dir_emoji} {direction}",
        "",
        "💰 ENTRY",
        f"`{entry:.5f}`",
        "🛑 STOP LOSS",
        f"`{sl:.5f}`" if sl else "`N/A`",
        "",
    ]

    if tp_levels:
        lines.append("🎯 TAKE PROFIT")
        for i, tp in enumerate(tp_levels):
            lines.append(f"TP{i+1}")
            lines.append(f"`{tp:.5f}`")
        lines.append("")

    lines.extend([
        f"Outcome: {outcome_desc}",
        f"Reason: {close_reason}",
        f"Signal ID: `{signal_id}`",
        "",
        "TP Hit Summary:",
    ])

    for i, hit in enumerate(tp_hits):
        hit_num = i + 1
        hit_str = f"TP{hit_num}: {'✅ HIT' if hit else '❌ MISSED'}"
        lines.append(f"  {hit_str}")

    lines.extend([
        "",
        f"Theoretical R: {theoretical_r:.2f}",
        "",
        "━━━━━━━━━━━━━━━━━━",
    ])

    return "\n".join(lines)


def format_signal_alert(signal: Dict[str, Any]) -> str:
    """Format a concise alert-style signal for quick scanning."""
    direction = signal.get("direction", "N/A")
    symbol = signal.get("symbol", "N/A")
    entry = signal.get("entry", 0)
    sl = signal.get("sl_price", signal.get("stop_loss", signal.get("sl", 0)))
    confidence = signal.get("model_probability", signal.get("confidence", 0))
    regime = signal.get("regime", "N/A")
    status = signal.get("status", "N/A")
    signal_id = signal.get("signal_id", "N/A")
    paper_warning = signal.get("paper_warning", "")

    dir_emoji = "🟢" if direction == "LONG" else "🔴" if direction == "SHORT" else "⚪"

    lines = [
        f"{dir_emoji} {symbol} {direction}",
        f"Entry: {entry:.5f}",
        f"SL: {sl:.5f}" if sl else "SL: pending",
        f"Conf: {confidence * 100:.0f}%",
        f"Regime: {regime}",
        f"Status: {status}",
    ]

    if paper_warning:
        lines.append(f"⚠️ {paper_warning}")

    lines.append(f"ID: `{signal_id}`")

    return "\n".join(lines)
