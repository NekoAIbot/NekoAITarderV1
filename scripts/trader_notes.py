#!/usr/bin/env python3
"""Flux Trader Notes — factual educational content for Telegram."""
from typing import Optional


TRADER_NOTES = {
    "high_volatility": (
        "Volatility creates opportunity, but it also magnifies mistakes. "
        "Reduce impulsive decisions and respect your invalidation level."
    ),
    "ranging_market": (
        "A market that has not chosen direction does not need to be forced "
        "into one. Waiting is a trading decision too."
    ),
    "after_rejections": (
        "No qualified setup is still a valid result. Discipline includes "
        "knowing when not to trade."
    ),
    "after_loss": (
        "A losing trade does not automatically mean a bad process. Review "
        "whether the setup followed the rules before judging the result."
    ),
    "after_win": (
        "A winning trade does not validate every decision. Review the process, "
        "not just the outcome."
    ),
    "session_open": (
        "Every session is a new opportunity to execute a plan. "
        "Focus on process, not P/L."
    ),
    "session_close": (
        "The session is over. Review what happened, learn, and prepare "
        "for the next one."
    ),
    "no_signal": (
        "The absence of a signal is not a failure. It is the system "
        "respecting risk and waiting for quality."
    ),
    "default": (
        "Trading is a probability game. No single trade determines success. "
        "Process, risk management, and consistency do."
    ),
}


def get_trader_note(context: Optional[str] = None) -> str:
    """Get a trader note based on context."""
    if context and context in TRADER_NOTES:
        return TRADER_NOTES[context]
    return TRADER_NOTES["default"]


def format_trader_note(note: str) -> str:
    """Format a trader note for Telegram."""
    return (
        "━━━━━━━━━━━━━━━━━━\n"
        "FLUX TRADER'S NOTE\n"
        "━━━━━━━━━━━━━━━━━━\n\n"
        f"{note}"
    )


def main():
    print("Flux Trader Notes")
    for key in TRADER_NOTES:
        print(f"\n[{key}]")
        print(format_trader_note(TRADER_NOTES[key]))


if __name__ == "__main__":
    main()
