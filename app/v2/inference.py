"""
FLUX V2 — Windows Inference Package
===================================
Production-grade inference package for Windows deployment of Flux V2 models.
Key Features:
1. Strict schema and feature order validation.
2. Independent execution in SHADOW / RESEARCH mode only.
3. Pre-trade risk validation and confidence scoring.
4. Zero order submission or MT5 trade placement.
5. Independent logging and state separation from V1.
"""

import os
import json
import hashlib
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import List, Dict, Optional, Tuple, Any


@dataclass
class V2Prediction:
    timestamp: str
    instrument: str
    action: str              # "BUY", "SELL", "HOLD", "NO_TRADE"
    probability_win: float
    expected_pnl_pips: float
    confidence_score: float
    risk_status: str         # "PASS", "REJECTED_LOW_PROB", "REJECTED_HIGH_VOL"
    feature_checksum: str
    model_version: str
    trading_style: str = "UNSPECIFIED"
    decision_reason: str = ""


class V2InferenceEngine:
    """
    Independent inference engine executing V2 models in shadow mode.
    """

    def __init__(self, config_path: str = "config/v2/inference_config.json"):
        self.config = self._load_config(config_path)
        self.model = None
        self.feature_schema: List[str] = []
        self.model_hash: str = ""
        self.is_loaded = False
        self.has_trained_contract = False
        self.contract_error: Optional[str] = None
        self._initialize_model()

    def _load_config(self, path: str) -> Dict[str, Any]:
        default_config = {
            "model_version": "FLUX-V2-RESEARCH",
            "model_path": "models/v2/champion/flux_v2_champion.joblib",
            "contract_path": "models/v2/champion/flux_v2_champion.json",
            "min_probability_threshold": 0.55,
            "min_confidence_score": 0.60,
            "mode": "SHADOW_RESEARCH_ONLY",
            "allow_mt5_execution": False
        }
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
                cfg["allow_mt5_execution"] = False
                return cfg
        return default_config

    def _initialize_model(self):
        """
        Loads exported model ONLY when a valid, hash-matched trained feature contract exists
        with matching model dimensionality/feature names and SHADOW_RESEARCH_ONLY lock.
        Never falls back to the 21-feature heuristic schema when a trained model exists on disk.
        """
        contract_path = self.config.get("contract_path")
        model_path = self.config.get("model_path")
        model_exists = bool(model_path and os.path.exists(model_path))
        contract_exists = bool(contract_path and os.path.exists(contract_path))

        if contract_exists:
            try:
                with open(contract_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                schema = meta.get("features_schema")
                if not isinstance(schema, list) or not schema:
                    self.contract_error = "CONTRACT_ERROR: Missing non-empty features_schema in contract JSON"
                    return
                if meta.get("operating_mode") not in (None, "SHADOW_RESEARCH_ONLY"):
                    self.contract_error = f"CONTRACT_ERROR: Unsupported operating_mode {meta.get('operating_mode')!r}"
                    return
                self.feature_schema = list(schema)
                self.model_hash = str(meta.get("sha256_checksum", "")).upper()
                self.has_trained_contract = True
            except Exception as exc:
                self.contract_error = f"CONTRACT_ERROR: Corrupt contract JSON ({exc})"
                return

        if model_exists:
            if not self.has_trained_contract:
                self.contract_error = (
                    "CONTRACT_ERROR: Exported model found without explicit trained feature contract; "
                    "refusing 21-feature fallback."
                )
                return
            try:
                sha = hashlib.sha256()
                with open(model_path, "rb") as mf:
                    for chunk in iter(lambda: mf.read(65536), b""):
                        sha.update(chunk)
                actual_sha = sha.hexdigest().upper()
                if self.model_hash and actual_sha != self.model_hash:
                    self.contract_error = f"CONTRACT_ERROR: Model SHA256 mismatch ({actual_sha} != {self.model_hash})"
                    return
                import joblib
                loaded_mdl = joblib.load(model_path)
                n_in = getattr(loaded_mdl, "n_features_in_", None)
                if n_in is not None and int(n_in) != len(self.feature_schema):
                    self.contract_error = (
                        f"CONTRACT_ERROR: Model n_features_in_ ({n_in}) != contract schema ({len(self.feature_schema)})"
                    )
                    return
                names_in = getattr(loaded_mdl, "feature_names_in_", None)
                if names_in is not None and list(names_in) != list(self.feature_schema):
                    self.contract_error = "CONTRACT_ERROR: Model feature_names_in_ != contract features_schema"
                    return
                self.model = loaded_mdl
                self.is_loaded = True
            except Exception as exc:
                self.model = None
                self.is_loaded = False
                self.contract_error = f"CONTRACT_ERROR: Failed validated model load ({exc})"
            return

        if not self.feature_schema:
            # Explicit dry-run shadow heuristic schema ONLY when zero model artifact exists on disk
            from scripts.v2.feature_pipeline import CausalFeaturePipeline
            self.feature_schema = [f.name for f in CausalFeaturePipeline().feature_definitions]

    def validate_features(self, feature_dict: Dict[str, float]) -> Tuple[bool, List[float], str]:
        """
        Validates feature completeness, strict contract equality, and order.
        """
        if self.contract_error:
            return False, [], self.contract_error

        if not self.feature_schema:
            from scripts.v2.feature_pipeline import CausalFeaturePipeline
            self.feature_schema = [f.name for f in CausalFeaturePipeline().feature_definitions]

        if self.has_trained_contract and set(feature_dict.keys()) != set(self.feature_schema):
            return False, [], "Exact trained feature-contract key set mismatch"

        ordered_values: List[float] = []
        for name in self.feature_schema:
            if name not in feature_dict:
                return False, [], f"Missing required feature: {name}"
            val = feature_dict[name]
            if val is None or (isinstance(val, float) and (val != val)):  # NaN check
                return False, [], f"Invalid NaN feature value: {name}"
            ordered_values.append(float(val))

        # Compute checksum of input features
        feat_bytes = ",".join(f"{x:.6f}" for x in ordered_values).encode("utf-8")
        feat_hash = hashlib.sha256(feat_bytes).hexdigest()[:16]

        return True, ordered_values, feat_hash

    def predict(self, instrument: str, feature_dict: Dict[str, float]) -> V2Prediction:
        """
        Runs model inference and outputs a structured shadow prediction.
        """
        now_iso = datetime.now(timezone.utc).isoformat()
        if self.contract_error:
            return V2Prediction(
                timestamp=now_iso,
                instrument=instrument,
                action="NO_TRADE",
                probability_win=0.0,
                expected_pnl_pips=0.0,
                confidence_score=0.0,
                risk_status=self.contract_error,
                feature_checksum="INVALID",
                model_version=self.config.get("model_version", "FLUX-V2"),
                decision_reason=self.contract_error,
            )
        is_valid, feature_vector, feat_hash = self.validate_features(feature_dict)

        if not is_valid:
            return V2Prediction(
                timestamp=now_iso,
                instrument=instrument,
                action="HOLD",
                probability_win=0.0,
                expected_pnl_pips=0.0,
                confidence_score=0.0,
                risk_status=f"FEATURE_ERROR: {feat_hash}",
                feature_checksum="INVALID",
                model_version=self.config.get("model_version", "FLUX-V2")
            )

        # If model artifact is loaded, predict; otherwise run deterministic heuristic
        if self.is_loaded and self.model is not None:
            try:
                prob = float(self.model.predict_proba([feature_vector])[0][1])
            except Exception:
                prob = 0.50
        else:
            # Shadow dry-run heuristic
            # Trend regime + breakout score
            trend = feature_dict.get("trend_regime", 0.0)
            breakout = feature_dict.get("breakout_20", 0.5)
            prob = 0.50 + (trend * 0.05) + ((breakout - 0.5) * 0.06)
            prob = max(0.0, min(1.0, prob))

        thresh = self.config.get("min_probability_threshold", 0.55)

        if prob >= thresh:
            action = "BUY"
            risk_status = "PASS"
            expected_pnl = (prob - 0.50) * 40.0
        elif prob <= (1.0 - thresh):
            action = "SELL"
            risk_status = "PASS"
            expected_pnl = (0.50 - prob) * 40.0
        else:
            action = "HOLD"
            risk_status = "REJECTED_LOW_PROB"
            expected_pnl = 0.0

        confidence = abs(prob - 0.50) * 2.0

        return V2Prediction(
            timestamp=now_iso,
            instrument=instrument,
            action=action,
            probability_win=round(prob, 4),
            expected_pnl_pips=round(expected_pnl, 2),
            confidence_score=round(confidence, 4),
            risk_status=risk_status,
            feature_checksum=feat_hash,
            model_version=self.config.get("model_version", "FLUX-V2")
        )

    def predict_with_style_decision(
        self,
        instrument: str,
        feature_dict: Dict[str, float],
        style_decision: Any,
    ) -> V2Prediction:
        """
        Combines validated feature inference with a MultiStrategyDecision.
        A predictive score never overrides a multi-strategy NO_TRADE, conflict, or HOLD;
        whenever final action is NO_TRADE, trade-specific expected PnL & confidence are 0.0.
        MT5 execution remains permanently disabled (`allow_mt5_execution = False`).
        """
        base = self.predict(instrument=instrument, feature_dict=feature_dict)
        style_val = getattr(getattr(style_decision, "selected_style", None), "value", "UNSPECIFIED")
        strat_action = getattr(style_decision, "action", "NO_TRADE")
        strat_ev = float(getattr(style_decision, "expected_net_value_pips", 0.0))
        reason = str(getattr(style_decision, "decision_reason", ""))

        def _rejected(risk_code: str, why: str) -> V2Prediction:
            return V2Prediction(
                timestamp=base.timestamp,
                instrument=base.instrument,
                action="NO_TRADE",
                probability_win=base.probability_win if not risk_code.startswith("FEATURE_ERROR") else 0.0,
                expected_pnl_pips=0.0,
                confidence_score=0.0,
                risk_status=risk_code,
                feature_checksum=base.feature_checksum,
                model_version=base.model_version,
                trading_style=style_val,
                decision_reason=why,
            )

        if base.risk_status.startswith(("FEATURE_ERROR", "CONTRACT_ERROR")):
            return _rejected(base.risk_status, f"Feature/contract gate failed: {base.risk_status}")

        if strat_action == "NO_TRADE":
            r_lower = reason.lower()
            code = "REJECTED_COST_HURDLE" if ("cost" in r_lower or "hurdle" in r_lower) else "REJECTED_MULTI_STRATEGY_GATE"
            return _rejected(code, reason or "NO_TRADE from multi-strategy decision gate")

        if base.action == "HOLD":
            return _rejected(
                "REJECTED_LOW_PROB",
                f"Predictive model HOLD (p={base.probability_win:.4f}) below directional confirmation for {strat_action}",
            )

        if base.action != strat_action:
            return _rejected(
                "REJECTED_DIRECTION_CONFLICT",
                f"Model ({base.action}) disagrees with strategy consensus ({strat_action})",
            )

        if strat_action not in ("BUY", "SELL"):
            return _rejected("REJECTED_MULTI_STRATEGY_GATE", f"Unsupported strategy action: {strat_action!r}")

        return V2Prediction(
            timestamp=base.timestamp,
            instrument=base.instrument,
            action=strat_action,
            probability_win=base.probability_win,
            expected_pnl_pips=round(strat_ev, 2),
            confidence_score=min(base.confidence_score, float(getattr(style_decision, "confidence", base.confidence_score))),
            risk_status="PASS",
            feature_checksum=base.feature_checksum,
            model_version=base.model_version,
            trading_style=style_val,
            decision_reason=reason,
        )
