# Multi-User Trading Infrastructure Architecture Research

**Date:** 2026-09-21
**Context:** Flux evolution from single-user Telegram bot → multi-user platform (1-100 users, 3-5 broker/MT5 accounts each). Lightweight, no K8s required.

---

## 1. Open-Source Trading Platforms (Multi-User / Multi-Account)

### Tier 1: Production-Grade Engines

| Project | URL | Stars | License | Multi-User | Multi-Account | Security | Notes |
|---------|-----|-------|---------|------------|---------------|----------|-------|
| **NautilusTrader** | https://github.com/nautechsystems/nautilus_trader | 28,556 | LGPL-3.0 | Single-node, small-team focus; no built-in multi-tenant UI | Multi-venue, multi-currency accounts (cash/margin single/multi) | SLSA L3 provenance, signed releases, Gitleaks scanning, CodeQL | Rust core + Python control plane. Event-driven, deterministic. 25K+ tests. Research-to-live parity. Modular adapters. |
| **OpenAlgo** | https://github.com/marketcalls/openalgo | 2,704 | AGPL-3.0 | Single-user self-hosted (one instance per user) | 36 broker plugins, multi-broker API | Encrypted secrets, CSRF protection, audit trail | Python Flask + React 19. Order approval workflow (auto/semi-auto). Python Strategy Host. MCP server for AI agents. |
| **ettec/open-trading-platform** | https://github.com/ettec/open-trading-platform | 175 | GPL-3.0 | Designed for multi-user (K8s-scalable) | Cross-asset, multi-venue execution | Kafka for order/event distribution, Prometheus monitoring | Go + React. Kubernetes-native. FIX engine support. Enterprise-grade but heavier infrastructure. |

### Tier 2: Multi-Account & Security Middleware

| Project | URL | Stars | License | Multi-User | Multi-Account | Security | Notes |
|---------|-----|-------|---------|------------|---------------|----------|-------|
| **AlgoMirror** | https://github.com/marketcalls/algomirror | 46 | AGPL-3.0 | Explicitly single-user (first user = admin) | Multi-account handler for OpenAlgo across 24+ brokers | Encrypted API keys, multi-tier rate limiting, CSRF, audit logging | Built on OpenAlgo. Parallel execution via ThreadPoolExecutor. Risk management with trailing stops. |
| **ClawTrade** | https://github.com/yuxuan-lou/ClawTrade | 2 | MIT | Multi-user (agent-isolated) | IBKR, Alpaca, Longbridge, Tiger | Container-isolated secrets, hardcoded guardrails, human confirmation queue, tamper-resistant audit log | Security middleware for AI agents. Credentials in host secret files (perm 700/600). Docker-enforced isolation. |
| **msts-trader** | https://github.com/markudevelop/msts-trader | ~30 | MIT | Local-only, no key custody | 7 brokers (Tastytrade, Alpaca, Tradier, IBKR, Schwab, Hyperliquid) | OAuth refresh tokens, paper mode by default, idempotency built-in | Headless multi-broker rebalancer. Margin-aware sizing. |

### Tier 3: Notable Mentions

- **OpenTrader (opentrader)** — 333 stars, Apache-2.0, TypeScript. Crypto-focused DCA/GRID bot with UI. Single-user.
- **Vibe-Trading** — AI trading agent with connector-first architecture (IBKR, Robinhood, Tiger, Alpaca, OKX, Binance). Per-broker paper/live separation. Kill switch, audit ledger, filesystem kill switch.
- **OpenAlice** — AI trading agent with Unified Trading Account (UTA). Multiple brokers → one workspace. Git-like order staging.

---

## 2. User Isolation Patterns

### Pattern A: Three-Tier Architecture (Control Plane / Execution Agent / Pure Strategy)
**Source:** StellarByte Capital, dev.to/weston_carnes

```
┌─────────────────────────────────────────────────┐
│         Control Plane (SaaS)                    │
│  - User management & auth                       │
│  - Strategy definitions & parameters            │
│  - Scheduling & monitoring                      │
│  - DOES NOT hold API keys or touch exchanges    │
└──────────────────────┬──────────────────────────┘
                       │ well-defined API
┌──────────────────────▼──────────────────────────┐
│         Execution Agent (per-user)               │
│  - Holds exchange API keys (encrypted)          │
│  - Maintains exchange connections               │
│  - Runs strategy instances                      │
│  - One agent per user → failure isolation       │
└──────────────────────┬──────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────┐
│         Pure Strategy (shared code)              │
│  - No I/O, no network, no clock                 │
│  - Same code in backtest, paper, live           │
│  - Deterministic, portable                      │
└─────────────────────────────────────────────────┘
```

**Key principle:** API keys live ONLY on the execution agent, never in the control plane database. A central breach exposes zero trading credentials.

### Pattern B: Per-User Process/Container Isolation
**Source:** MTRobot (AxisCore Tech case study)

- Each user's trading agent runs in a dedicated container with CPU/memory/network limits
- One agent's bug/retry loop cannot affect other users
- MT5 connections are per-user sessions to specific broker server
- Circuit breakers on order submission path protect broker connections

### Pattern C: Database Schema Per User
**Source:** DZone AI-driven trading system

- Each user gets own schema within same DB instance
- Complete data isolation with efficient centralized processing
- Per-user tables: AI_SIGNALS, trade history, audit trail

### Pattern D: Tenant-Scoped Execution
**Source:** altoex.com SynthTrader

- Each strategy runs on behalf of its owner using that owner's venue credentials
- No shared process-level keys
- Horizontal scaling: strategy workers, venue services, data pipelines scale independently

---

## 3. Account Credential Management

### Physical Key Isolation (Best Practice)
- Keys stored ONLY on execution agents, encrypted at rest
- Control plane database contains ZERO trading credentials
- Central system breach → no trading exposure

### Encrypted Secrets Storage
- **ClawTrade:** Secrets in host secret files under `~/.clawtrade/secrets` (dir perm 700, files 600)
- **AlgoMirror:** Encrypted API keys at rest in database
- **NOFX:** API key/secret encrypted at rest in exchange configuration records

### OAuth & Short-Lived Tokens
- **msts-trader:** OAuth refresh tokens for Tastytrade/Schwab (no long-lived API keys)
- **Vibe-Trading:** OAuth for Robinhood, IBKR Client Portal Gateway
- **ClawTrade:** IBKR requires push notification confirmation on mobile app within 2 minutes
- **Pattern:** Use broker OAuth flows where available; for MT5, session tokens are short-lived

### Human-in-the-Loop Confirmation
- **ClawTrade:** Large operations paused for human confirmation above threshold
- **OpenAlgo:** Order approval workflow (auto / semi-auto / manual)
- **Naive:** `requiresApproval: true` for every money-moving order

---

## 4. Idempotent Order Execution Patterns

### Pattern: Deterministic Client Order ID (clientOrderId)

**Core principle:** Generate a stable clientOrderId BEFORE the first attempt. The broker echoes it back on every response. On timeout, query by clientOrderId to check if order already landed.

**State Machine:**
```
PENDING → SUBMITTED → ACKED → PARTIAL_FILL → FILLED (terminal)
                                      ↘ CANCELED / REJECTED (terminal)
```

**Implementation (from TradeZero, lemon.markets, tastytrade docs):**

1. Generate unique clientOrderId per logical order (e.g., UUID or deterministic hash of signal)
2. **Pre-check:** `GET /order/{clientOrderId}` — if exists, reconcile status; if 404, safe to submit
3. Submit with retry-safe semantics
4. On timeout/5xx: **do NOT blind-retry.** Re-run `find_existing()` — server either accepted or never saw it
5. Only re-submit with NEW id if server confirms it never saw the order

### Outbox Pattern (Transactional)
**Source:** OpenWeb Solutions

- Write order row + outbox row in ONE database transaction
- Dispatcher polls outbox, publishes to event bus, marks processed
- Consumers use idempotency keys to ignore duplicates
- Dispatcher crash after publish → republishing is safe (consumers are idempotent)
- `SELECT FOR UPDATE SKIP LOCKED` prevents duplicate dispatch

### Event Deduplication
- Store processed exchange event IDs (ULID)
- Upsert keyed on event ID — duplicate = no-op
- Key business records on exchange ID, not local autoincrement
- Guard transitions by current status (don't re-fire on terminal state)

### Deterministic Intent IDs
```python
# clientOrderId derived from signal → same signal after restart = same ID
clientOrderId = sha256(f"{strategy_id}:{signal_timestamp}:{symbol}:{side}:{quantity}")[:16]
```

### Fill Event Dedup
- Each fill has unique execId (IB) or trade_id (crypto)
- Insert into `processed_events` table keyed on event fingerprint
- If duplicate → skip, don't double-count

---

## 5. Failure Recovery Patterns

### Internet/Network Loss
- **Idempotent submission** (see §4) — safe retry after reconnect
- **Reconciliation loop:** Periodic comparison of local state vs broker state
  - Broker = source of truth for positions/orders
  - Local system = source of truth for intent
  - Discrepancy → alert, don't auto-fix
- **Heartbeat monitoring:** MT5 slave sends heartbeat every 5-10s; master marks offline after 30s timeout
- **Connection auto-reconnect** with cursor-based event replay

### Worker Crash
- **Durable event log:** Every order event persisted BEFORE acting
- **Deterministic recovery:** Replay log on restart → reconstruct state → query broker for outage-window fills
- **Outbox pattern:** Unpublished events survive crash, dispatcher picks up on restart
- **Recovery target:** <60 seconds for well-designed system

### MT5 Terminal Crash
- **Per-user MT5 isolation:** One terminal per user, separate process
- **MT5 bridge pattern:** DLL-free copier using native MQL5 file sharing + mutexes
- **Startup reconciliation:** On boot, resolve signals left mid-flight by crash:
  - `received` → rejected (never reached broker)
  - `executing` → matched against MT5 history_deals by comment tag → filled/placed/unknown
- **MT5 common files directory:** Shared bus for multi-terminal communication on same VPS

### Duplicate Orders Prevention
- **Idempotency keys** (clientOrderId / Idempotency-Key header)
- **Pre-trade dedup:** Check for existing position with same key before submitting
- **MQL5 hack:** No native clientOrderId field → stash in order comment (`ik=<key>`)
- **Rate limiting:** Client-side throttling (approach 3/4/5 from QuantStackExchange)

### Partial Fill Handling
- Track: requested qty, cumulative executed qty, remaining qty, VWAP, fees
- States: `pending_submit → open → partially_filled → filled`
- Cumulative fills aggregated, not overwritten (out-of-order fills)
- Average price = Σ(fill_qty × fill_price) / Σ(fill_qty)
- Remaining quantity stays live until canceled or filled

### Kill Switch (Circuit Breaker)
**Source:** rataash.com

A predicate evaluated every tick that returns "ok" or "kill":

| Trigger | Action |
|---------|--------|
| Daily drawdown > X% from HWM | Block entries until midnight |
| Max drawdown from challenge start | Flatten + disable EA entirely |
| Spread > Y points | Block entries until normalized |
| Latency > Z ms for N seconds | Block entries; reconcile on recovery |
| No ticks for N seconds during session | Block entries; reconnect |
| Reconciliation mismatch | Block entries; alert |
| Repeated broker errors (M in N seconds) | Block entries; alert |

When kill fires: (1) stop new entries, (2) decide flatten vs hold, (3) ALERT.

---

## Recommended Architecture for Flux Multi-User Evolution

### Phase 1: Single Server, Multi-User (1-10 users)
```
Telegram Bot (per-user)
    ↓
Control Plane (FastAPI, no API keys)
    ↓
Execution Agents (per-user process, holds MT5 credentials encrypted)
    ↓
MT5 Terminals (one per user, one per broker account)
```

### Key Decisions:
1. **Credential storage:** Encrypted at rest (AES-256-GCM), keys in separate secret store, NOT in main DB
2. **User isolation:** Per-user execution agent process; resource limits; independent MT5 sessions
3. **Order idempotency:** Deterministic clientOrderId from signal hash; pre-submit dedup check
4. **Failure recovery:** Reconciliation loop every 60s; kill switch per user; durable event log
5. **MT5 integration:** One terminal per broker account per user; DLL-free copier for trade replication; heartbeat monitoring

### Lightweight Stack (no K8s):
- **Control plane:** FastAPI + SQLite/PostgreSQL
- **Execution agents:** Python asyncio processes
- **MT5 bridge:** MQL5 EAs + file/socket bridge (local VPS) or broker API (cloud)
- **Monitoring:** Simple health checks + Telegram alerts
- **Deployment:** Docker Compose or systemd services on single VPS

---

## References

- NautilusTrader: https://github.com/nautechsystems/nautilus_trader (28K stars, LGPL-3.0)
- OpenAlgo: https://github.com/marketcalls/openalgo (2.7K stars, AGPL-3.0)
- ettec/open-trading-platform: https://github.com/ettec/open-trading-platform (175 stars, GPL-3.0)
- AlgoMirror: https://github.com/marketcalls/algomirror (46 stars, AGPL-3.0)
- ClawTrade: https://github.com/yuxuan-lou/ClawTrade (2 stars, MIT)
- msts-trader: https://github.com/markudevelop/msts-trader
- Idempotency patterns: https://developer.tradezero.com/recipes/client-order-id-idempotency
- Idempotent order state machine: https://rootcryptoai.com/idempotent-trading-order-state-machine-end-to-end/
- Kill switches & reconciliation: https://rataash.com/blog/kill-switches-reconciliation-idempotency/
- Three-tier architecture: https://stellarbyecapital.com/blog/quant-trading-system-architecture
- MT5 multi-tenant: https://axiscoretech.com/blog/case-notes/mtrobot-notes
- Outbox pattern: https://openwebsolutions.in/blog/stock-trading-software-outbox-pattern-exactly-once-orders/
