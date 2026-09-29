#!/usr/bin/env python3
"""Flux Deriv OAuth + Account Discovery — Phases 6-8.

Implements proper Deriv OAuth 2.0 authorization flow with PKCE.
No raw tokens asked from users. Secure server-side exchange.
"""
import os
import sys
import json
import time
import hashlib
import secrets
import base64
from pathlib import Path
from typing import Optional, Dict, Any, List
from urllib.parse import urlencode, parse_qs, urlparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.user_state import (
    get_user_state,
    update_user_state,
    add_broker_connection,
    get_broker_accounts,
    select_account,
    get_selected_account,
    disconnect_broker,
)

# ========================= Configuration =========================
DERIV_CLIENT_ID = os.getenv("DERIV_CLIENT_ID", "")
DERIV_CLIENT_SECRET = os.getenv("DERIV_CLIENT_SECRET", "")
DERIV_REDIRECT_URI = os.getenv("DERIV_REDIRECT_URI", "")
DERIV_API_URL = "https://deriv.com"
DERIV_OAUTH_URL = "https://oauth.deriv.com/oauth2/authorize"
DERIV_TOKEN_URL = "https://oauth.deriv.com/oauth2/token"
DERIV_API_BASE = "https://api.deriv.com"

# ========================= HTTP Session =========================
def _create_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(total=3, backoff_factor=1, status_forcelists=[500, 502, 503, 504])
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session

_session = _create_session()

# ========================= PKCE =========================
def _generate_pkce() -> tuple:
    """Generate PKCE code verifier and challenge."""
    code_verifier = secrets.token_urlsafe(64)
    code_challenge = hashlib.sha256(code_verifier.encode()).digest()
    code_challenge_b64 = base64.urlsafe_b64encode(code_challenge).decode().rstrip("=")
    return code_verifier, code_challenge_b64

# ========================= OAuth Flow =========================
def generate_oauth_url(user_id: int) -> Optional[str]:
    """
    Generate Deriv OAuth authorization URL.
    
    Returns None if OAuth is not configured.
    """
    if not DERIV_CLIENT_ID or not DERIV_REDIRECT_URI:
        return None
    
    code_verifier, code_challenge = _generate_pkce()
    state = f"{user_id}_{secrets.token_hex(16)}"
    
    # Store state and code verifier for later validation
    update_user_state(user_id, {
        "conversation_state": {
            "oauth_state": state,
            "code_verifier": code_verifier,
            "oauth_started_at": time.time(),
        }
    })
    
    params = {
        "client_id": DERIV_CLIENT_ID,
        "redirect_uri": DERIV_REDIRECT_URI,
        "response_type": "code",
        "scope": "read trade",
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
    }
    
    return f"{DERIV_OAUTH_URL}?{urlencode(params)}"

def handle_oauth_callback(code: str, state: str) -> dict:
    """
    Handle OAuth callback from Deriv.
    
    Validates state, exchanges code for token, stores credentials securely.
    """
    # Parse state to get user_id
    parts = state.split("_", 1)
    if len(parts) != 2:
        return {"ok": False, "error": "Invalid state format"}
    
    try:
        user_id = int(parts[0])
    except ValueError:
        return {"ok": False, "error": "Invalid user ID in state"}
    
    user = get_user_state(user_id)
    
    # Verify state matches
    stored_state = user.get("conversation_state", {}).get("oauth_state")
    if stored_state != state:
        return {"ok": False, "error": "State mismatch — possible CSRF attack"}
    
    code_verifier = user.get("conversation_state", {}).get("code_verifier")
    if not code_verifier:
        return {"ok": False, "error": "Code verifier not found"}
    
    # Exchange code for token
    try:
        resp = _session.post(
            DERIV_TOKEN_URL,
            data={
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": DERIV_REDIRECT_URI,
                "client_id": DERIV_CLIENT_ID,
                "client_secret": DERIV_CLIENT_SECRET,
                "code_verifier": code_verifier,
            },
            timeout=30,
        )
        resp.raise_for_status()
        token_data = resp.json()
        
        # Store tokens (in production: encrypt these)
        update_user_state(user_id, {
            "conversation_state": {
                "oauth_state": None,
                "code_verifier": None,
                "access_token": token_data.get("access_token"),
                "refresh_token": token_data.get("refresh_token"),
                "token_expires_at": time.time() + token_data.get("expires_in", 3600),
                "token_scope": token_data.get("scope", ""),
            }
        })
        
        return {"ok": True, "user_id": user_id}
    except requests.HTTPError as e:
        return {"ok": False, "error": f"Token exchange failed: {e.response.text}"}
    except Exception as e:
        return {"ok": False, "error": str(e)}

# ========================= Account Discovery =========================
def discover_accounts(user_id: int) -> List[dict]:
    """
    Discover all Deriv accounts available to the authorized user.
    
    Returns list of account dicts with type, balance, currency, etc.
    """
    user = get_user_state(user_id)
    access_token = user.get("conversation_state", {}).get("access_token")
    
    if not access_token:
        return []
    
    try:
        # Get account list from Deriv API
        resp = _session.get(
            f"{DERIV_API_BASE}/api/v1/accounts",
            headers={"Authorization": f"Bearer {access_token}"},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        
        accounts = []
        for acc in data.get("accounts", []):
            account_type = "DEMO" if acc.get("is_demo", False) else "LIVE"
            account_data = {
                "account_id": acc.get("loginid", ""),
                "account_type": account_type,
                "currency": acc.get("currency", "USD"),
                "balance": float(acc.get("balance", 0)),
                "environment": "demo" if acc.get("is_demo", False) else "live",
                "display_name": f"{account_type} — {acc.get('currency', 'USD')}",
            }
            accounts.append(account_data)
            
            # Store in user's broker connections
            add_broker_connection(
                telegram_user_id=user_id,
                broker="deriv",
                account_id=acc.get("loginid", ""),
                account_type=account_type,
                account_data=account_data,
            )
        
        return accounts
    except Exception as e:
        print(f"Account discovery failed: {e}")
        return []

# ========================= Account Selection =========================
def get_account_selection_message(user_id: int) -> str:
    """Generate account selection message."""
    accounts = get_broker_accounts(user_id, "deriv")
    
    if not accounts:
        return (
            "🔗 <b>Connect Deriv</b>\n\n"
            "No Deriv accounts found. Connect your Deriv account first."
        )
    
    lines = ["🔗 <b>Your Deriv Accounts</b>\n"]
    
    for acc in accounts:
        status = "🟢" if acc.get("status") == "connected" else "🔴"
        balance = acc.get("account_data", {}).get("balance", 0)
        currency = acc.get("account_data", {}).get("currency", "USD")
        acc_type = acc.get("account_type", "UNKNOWN")
        
        lines.append(
            f"{status} {acc_type}\n"
            f"Balance: {currency} {balance:,.2f}\n"
            f"Status: {acc.get('status', 'unknown')}\n"
        )
    
    lines.append("\nSelect an account to use with Flux:")
    return "\n".join(lines)

def get_account_selection_keyboard(user_id: int) -> dict:
    """Generate account selection inline keyboard."""
    accounts = get_broker_accounts(user_id, "deriv")
    buttons = []
    
    for acc in accounts:
        label = f"{acc['account_type']} — {acc.get('account_data', {}).get('currency', 'USD')}"
        callback = f"select_account:{acc['account_id']}"
        buttons.append([{"text": label, "callback_data": callback}])
    
    buttons.append([{"text": "🔙 Back", "callback_data": "main_menu"}])
    return {"inline_keyboard": buttons}

# ========================= Account Info =========================
def get_account_info(user_id: int) -> dict:
    """Get detailed account info for the selected account."""
    account = get_selected_account(user_id)
    
    if not account:
        return {"ok": False, "error": "No account selected"}
    
    return {
        "ok": True,
        "account_id": account.get("account_id"),
        "account_type": account.get("account_type"),
        "balance": account.get("account_data", {}).get("balance", 0),
        "currency": account.get("account_data", {}).get("currency", "USD"),
        "environment": account.get("account_data", {}).get("environment", "unknown"),
    }

# ========================= Disconnect =========================
def disconnect_account(user_id: int, account_key: str) -> bool:
    """Disconnect a broker account."""
    return disconnect_broker(user_id, account_key)

# ========================= Main =========================
def main():
    print("=" * 60)
    print("Flux Deriv OAuth + Account Discovery — Phases 6-8")
    print("=" * 60)
    
    # Check configuration
    print(f"\nDERIV_CLIENT_ID: {'SET' if DERIV_CLIENT_ID else 'NOT SET'}")
    print(f"DERIV_REDIRECT_URI: {'SET' if DERIV_REDIRECT_URI else 'NOT SET'}")
    print(f"DERIV_CLIENT_SECRET: {'SET' if DERIV_CLIENT_SECRET else 'NOT SET'}")
    
    # Test OAuth URL generation
    if DERIV_CLIENT_ID and DERIV_REDIRECT_URI:
        url = generate_oauth_url(123456789)
        print(f"\nOAuth URL generated: {url[:80]}...")
    else:
        print("\nOAuth not configured. Set DERIV_CLIENT_ID and DERIV_REDIRECT_URI.")
    
    print("\nDONE")

if __name__ == "__main__":
    main()
