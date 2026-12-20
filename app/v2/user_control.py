"""
FLUX V2.1 — User Control Layer & Telegram Style Selection Interface
===================================================================
Implements explicit, auditable user selection of TradingStyle without ever
mutating OperationalMode (RESEARCH/BACKTEST/PAPER/DERIV_DEMO/LIVE/EMERGENCY),
expanding risk limits, or bypassing training/execution authorization gates.

Pure stateful/functional control contract — adds zero background services and
leaves V1 app/ files completely untouched.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from scripts.v2.eligibility_enforcer import EligibilityEnforcer
from scripts.v2.strategies import StrategyRegistry
from scripts.v2.strategy_tournament import MultiStrategyDecision, StrategyTournamentMetrics
from scripts.v2.trading_styles import (
    EXPLICIT_STYLES,
    OperationalMode,
    StyleHorizonProfile,
    TradingStyle,
    get_default_xauusd_style_profiles,
)


@dataclass(frozen=True)
class StyleChangeAuditEvent:
    timestamp_utc: str
    actor: str
    previous_style: str
    new_style: str
    operational_mode_unchanged: str
    reason: str


@dataclass(frozen=True)
class RiskConfigurationSnapshot:
    max_risk_per_trade_pct: float
    max_concurrent_positions: int
    max_drawdown_pct: float
    overnight_exposure_allowed: bool
    session_close_flat: bool
    account_risk_cap_pct: float


class FluxUserControlState:
    """
    Holds explicit user selection for TradingStyle (default explicit or AUTO),
    strictly isolated from OperationalMode and execution authorization.
    """

    def __init__(
        self,
        initial_style: TradingStyle = TradingStyle.INTRADAY,
        operational_mode: OperationalMode = OperationalMode.RESEARCH,
        instrument: str = "XAUUSD",
        account_risk_cap_pct: float = 1.0,
        state_file: Optional[str] = None,
    ):
        self.trading_style: TradingStyle = initial_style
        self.operational_mode: OperationalMode = operational_mode
        self.instrument: str = instrument.upper()
        self.account_risk_cap_pct: float = float(account_risk_cap_pct)
        self.state_file: Optional[Path] = Path(state_file) if state_file else None
        self.audit_log: List[StyleChangeAuditEvent] = []
        self.style_profiles: Dict[TradingStyle, StyleHorizonProfile] = get_default_xauusd_style_profiles()
        self.registry = StrategyRegistry()
        self.latest_decision: Optional[MultiStrategyDecision] = None
        self.latest_tournament: Dict[str, List[StrategyTournamentMetrics]] = {}

    def select_style(
        self,
        new_style: TradingStyle | str,
        actor: str = "user",
        reason: str = "explicit user style selection",
    ) -> StyleChangeAuditEvent:
        """
        Explicitly updates `trading_style` and records an audit event.
        Strictly guarantees `operational_mode` and `account_risk_cap_pct` are untouched.
        """
        resolved = TradingStyle(new_style.upper()) if isinstance(new_style, str) else new_style
        prev = self.trading_style
        self.trading_style = resolved
        event = StyleChangeAuditEvent(
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            actor=actor,
            previous_style=prev.value,
            new_style=resolved.value,
            operational_mode_unchanged=self.operational_mode.value,
            reason=reason,
        )
        self.audit_log.append(event)
        if self.state_file is not None:
            self._persist()
        return event

    def set_operational_mode(self, *args: Any, **kwargs: Any) -> None:
        """
        OperationalMode promotion cannot happen via TradingStyle selection and remains
        explicitly separated from V2 style controls.
        """
        raise PermissionError(
            "OperationalMode cannot be modified through style selection controls; "
            "live/demo transitions require independent authorization."
        )

    def get_active_style_summary(self) -> Dict[str, Any]:
        gate_status, _ = EligibilityEnforcer.check_spec_gate_status()
        eff_style = (
            self.latest_decision.effective_style
            if (self.trading_style == TradingStyle.AUTO and self.latest_decision and self.latest_decision.effective_style)
            else self.trading_style
        )
        profile = self.style_profiles.get(eff_style) if eff_style in EXPLICIT_STYLES else None
        risk_cfg = self.get_risk_configuration()
        return {
            "instrument": self.instrument,
            "selected_trading_style": self.trading_style.value,
            "effective_trading_style": eff_style.value if isinstance(eff_style, TradingStyle) else None,
            "operational_mode": self.operational_mode.value,
            "training_gate_status": gate_status,
            "execution_enabled": False,
            "horizon": (
                {
                    "primary_timeframe": profile.primary_timeframe,
                    "context_timeframes": list(profile.context_timeframes),
                    "min_hold_bars": profile.min_hold_bars,
                    "target_hold_bars": profile.target_hold_bars,
                    "max_hold_bars": profile.max_hold_bars,
                    "target_hold_minutes": round(profile.target_hold_minutes, 1),
                    "max_hold_minutes": round(profile.max_hold_minutes, 1),
                }
                if profile is not None
                else {"note": "AUTO evaluates explicit candidate styles and chooses highest OOS validated EV"}
            ),
            "risk_configuration": asdict(risk_cfg),
            "audit_events_count": len(self.audit_log),
        }

    def get_risk_configuration(self) -> RiskConfigurationSnapshot:
        """Effective per-trade risk is strictly bounded by account_risk_cap_pct."""
        if self.trading_style == TradingStyle.AUTO:
            # Conservative ceiling while in AUTO
            return RiskConfigurationSnapshot(
                max_risk_per_trade_pct=min(self.account_risk_cap_pct, 0.50),
                max_concurrent_positions=1,
                max_drawdown_pct=5.0,
                overnight_exposure_allowed=False,
                session_close_flat=True,
                account_risk_cap_pct=self.account_risk_cap_pct,
            )
        prof = self.style_profiles[self.trading_style]
        return RiskConfigurationSnapshot(
            max_risk_per_trade_pct=min(self.account_risk_cap_pct, prof.max_risk_per_trade_pct),
            max_concurrent_positions=prof.max_concurrent_positions,
            max_drawdown_pct=prof.max_drawdown_pct,
            overnight_exposure_allowed=prof.overnight_exposure_allowed,
            session_close_flat=prof.session_close_flat,
            account_risk_cap_pct=self.account_risk_cap_pct,
        )

    def inspect_available_strategies(self, style: Optional[TradingStyle] = None) -> List[Dict[str, Any]]:
        target = style or self.trading_style
        defs = self.registry.list_definitions(style=None if target == TradingStyle.AUTO else target, instrument=self.instrument)
        t_map = {m.strategy_id: m for m in self.latest_tournament.get(target.value, [])}
        rows: List[Dict[str, Any]] = []
        for d in defs:
            tm = t_map.get(d.strategy_id)
            rows.append(
                {
                    "strategy_id": d.strategy_id,
                    "name": d.name,
                    "family": d.family.value,
                    "direction": d.direction_capability.value,
                    "compatible_styles": [s.value for s in d.compatible_styles],
                    "compatible_regimes": list(d.compatible_regimes),
                    "entry_summary": d.entry_summary,
                    "invalidation_rule": d.invalidation_rule,
                    "oos_eligible": tm.eligible_to_route if tm else None,
                    "oos_net_expectancy_pips": tm.net_expectancy_pips if tm else None,
                    "oos_profit_factor": tm.profit_factor if tm else None,
                }
            )
        return rows

    def inspect_recommendation_evidence(self) -> Dict[str, Any]:
        dec = self.latest_decision
        if dec is None:
            return {
                "selected_style": self.trading_style.value,
                "operational_mode": self.operational_mode.value,
                "action": "NO_TRADE",
                "reason": "No market snapshot evaluated yet.",
            }
        return {
            "selected_style": dec.selected_style.value,
            "effective_style": dec.effective_style.value if dec.effective_style else None,
            "operational_mode": self.operational_mode.value,
            "action": dec.action,
            "confidence": dec.confidence,
            "expected_net_value_pips": dec.expected_net_value_pips,
            "long_score": dec.long_score,
            "short_score": dec.short_score,
            "agreeing_strategies": list(dec.agreeing_strategies),
            "disagreeing_strategies": list(dec.disagreeing_strategies),
            "disabled_or_blocked_strategies": list(dec.disabled_or_blocked_strategies),
            "regime": dec.regime,
            "mtf_conflict": dec.mtf_conflict,
            "reason": dec.decision_reason,
        }

    def _persist(self) -> None:
        assert self.state_file is not None
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "instrument": self.instrument,
            "trading_style": self.trading_style.value,
            "operational_mode": self.operational_mode.value,
            "account_risk_cap_pct": self.account_risk_cap_pct,
            "audit_log": [asdict(e) for e in self.audit_log],
        }
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self.state_file)


class TelegramStyleCommandHandler:
    """
    Pure V2 Telegram control router & UI card formatter for trading style selection.
    Produces text + inline keyboard definitions without network side effects or V1 coupling.
    """

    STYLE_ALIASES: Dict[str, TradingStyle] = {
        "scalping": TradingStyle.SCALPING,
        "scalp": TradingStyle.SCALPING,
        "intraday": TradingStyle.INTRADAY,
        "day": TradingStyle.INTRADAY,
        "day_trading": TradingStyle.INTRADAY,
        "short_hold": TradingStyle.SHORT_HOLD,
        "shorthold": TradingStyle.SHORT_HOLD,
        "long_hold": TradingStyle.LONG_HOLD,
        "longhold": TradingStyle.LONG_HOLD,
        "position": TradingStyle.LONG_HOLD,
        "auto": TradingStyle.AUTO,
        "adaptive": TradingStyle.AUTO,
    }

    def __init__(self, control_state: FluxUserControlState):
        self.state = control_state

    @staticmethod
    def build_style_keyboard() -> List[List[Dict[str, str]]]:
        return [
            [
                {"text": "SCALPING", "callback_data": "/style scalping"},
                {"text": "INTRADAY", "callback_data": "/style intraday"},
            ],
            [
                {"text": "SHORT HOLD", "callback_data": "/style short_hold"},
                {"text": "LONG HOLD", "callback_data": "/style long_hold"},
            ],
            [
                {"text": "AUTO (ADAPTIVE)", "callback_data": "/style auto"},
            ],
        ]

    def handle_command(self, command_text: str, actor: str = "telegram_user") -> Dict[str, Any]:
        parts = command_text.strip().split()
        cmd = parts[0].lower() if parts else "/style"

        if cmd == "/style":
            if len(parts) == 1:
                summary = self.state.get_active_style_summary()
                return {
                    "ok": True,
                    "message": (
                        f"Instrument: {summary['instrument']}\n"
                        f"Active Trading Style: {summary['selected_trading_style']}\n"
                        f"Operational Mode: {summary['operational_mode']} (unchanged)\n"
                        f"Training Gate: {summary['training_gate_status']}"
                    ),
                    "data": summary,
                    "inline_keyboard": self.build_style_keyboard(),
                }
            alias = parts[1].lower()
            if alias not in self.STYLE_ALIASES:
                return {
                    "ok": False,
                    "message": f"Unknown trading style {parts[1]!r}. Choose: scalping, intraday, short_hold, long_hold, auto.",
                }
            ev = self.state.select_style(self.STYLE_ALIASES[alias], actor=actor, reason=f"Telegram command: {command_text}")
            summary = self.state.get_active_style_summary()
            return {
                "ok": True,
                "message": (
                    f"Trading Style updated: {ev.previous_style} -> {ev.new_style}\n"
                    f"Operational Mode preserved: {ev.operational_mode_unchanged}\n"
                    f"Horizon: {summary['horizon']}"
                ),
                "audit_event": asdict(ev),
                "data": summary,
                "inline_keyboard": self.build_style_keyboard(),
            }

        if cmd in ("/horizon", "/mode"):
            summary = self.state.get_active_style_summary()
            return {"ok": True, "message": json.dumps(summary, indent=2), "data": summary}

        if cmd == "/strategies":
            rows = self.state.inspect_available_strategies()
            lines = [f"- {r['strategy_id']} [{r['family']}] ({r['direction']})" for r in rows]
            return {
                "ok": True,
                "message": f"Strategies for {self.state.trading_style.value} ({len(rows)}):\n" + "\n".join(lines),
                "data": rows,
            }

        if cmd == "/evidence":
            ev = self.state.inspect_recommendation_evidence()
            return {"ok": True, "message": json.dumps(ev, indent=2), "data": ev}

        return {"ok": False, "message": f"Unsupported command: {cmd}"}
