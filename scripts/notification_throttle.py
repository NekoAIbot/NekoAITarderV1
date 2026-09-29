#!/usr/bin/env python3
"""Flux Notification Throttler — prevents Telegram spam."""
import time
from typing import Dict, Optional


class NotificationThrottler:
    """Throttles notifications to prevent spam."""
    
    def __init__(self):
        self._last_notification: Dict[str, float] = {}
        self._min_interval = 300  # 5 minutes between same-type notifications
    
    def can_notify(self, key: str, min_interval: Optional[int] = None) -> bool:
        """Check if a notification can be sent."""
        interval = min_interval or self._min_interval
        now = time.time()
        last = self._last_notification.get(key, 0)
        return (now - last) >= interval
    
    def record(self, key: str):
        """Record that a notification was sent."""
        self._last_notification[key] = time.time()
    
    def reset(self):
        """Reset all throttling state."""
        self._last_notification.clear()


_throttler = NotificationThrottler()


def can_notify(key: str, min_interval: Optional[int] = None) -> bool:
    """Check if notification is allowed."""
    return _throttler.can_notify(key, min_interval)


def record_notification(key: str):
    """Record a sent notification."""
    _throttler.record(key)
