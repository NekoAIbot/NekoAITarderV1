# Cloud Infrastructure Research — Flux Quantitative Trading System

> Research compiled: 2026-09-21
> Goal: Find genuinely free/low-cost options for running lightweight Python workers (~50MB each) continuously, scaling from 1 user to 100 users × 3-5 broker accounts each.

---

## 1. Serverless Functions

### AWS Lambda

| Attribute | Free Tier | Paid (beyond free) |
|---|---|---|
| **Requests** | 1M/month (never expires) | $0.20 per 1M requests |
| **Compute** | 400,000 GB-seconds/month | $0.0000166667/GB-s (x86), $0.0000133334/GB-s (ARM) |
| **RAM** | 128 MB–10 GB (user-configured) | Proportional to allocated memory |
| **CPU** | Proportional to RAM | — |
| **Storage** | 512 MB /tmp ephemeral | — |
| **Bandwidth** | 100 GiB response streaming/month | $0.09/GB egress |
| **Timeout** | 15 minutes max | — |
| **Persistence** | None (stateless, /tmp wiped between invocations) | — |
| **Sleep/Cold Start** | No sleep, but cold starts ~100ms–2s | — |
| **Credit card required** | Yes (for account creation, not charged if within free tier) | — |
| **Always free** | Yes, the Lambda free tier never expires | — |

**Verdict for Flux**: Lambda's 15-min timeout is the killer for continuous signal generation workers. Good for webhook handlers, scheduled cron checks (via EventBridge), and API endpoints. Not suitable for always-on monitoring workers.

---

### GCP Cloud Functions (2nd gen)

| Attribute | Free Tier | Paid |
|---|---|---|
| **Invocations** | 2M/month | $0.40 per 1M invocations |
| **Compute** | 400,000 GB-seconds, 200,000 GHz-seconds/month | $0.00002400/vCPU-s (instance-based) |
| **RAM** | 256 MB–8 GB | $0.00000350/GiB-s |
| **Bandwidth** | 5 GB egress/month (NA) | Tiered networking rates |
| **Timeout** | 60 minutes (HTTP), configurable | — |
| **Persistence** | None | — |
| **Credit card** | $300 free trial requires CC; Always Free tier does not require CC | — |

**Verdict**: Similar to Lambda. Good for event-driven signal triggers. The 60-min timeout and no persistent state make it unsuitable for continuous workers. GCP's always-free e2-micro VM (0.25 vCPU, 1 GB RAM, 30 GB HDD) is more interesting for Flux — see VPS section below.

---

### Cloudflare Workers

| Attribute | Free Tier | Paid |
|---|---|---|
| **Requests** | 100,000/day | 10M requests included/month + $0.30/M |
| **CPU time** | 10 ms per HTTP request | 5 min per request (default 30s), $0.02/million CPU-ms |
| **Memory** | 128 MB | 128 MB |
| **Bandwidth** | Included (no separate charge) | — |
| **Persistence** | None (stateless) | — |
| **Sleep** | N/A — event-driven only | — |
| **Timeout** | 10ms CPU (free), 30s (paid default) | Up to 5 min CPU |
| **Credit card** | **No** | — |

**Verdict**: Cloudflare Workers free tier is genuinely free with no credit card. However, the 10ms CPU limit on free tier makes it useless for any real computation. Paid plan at $5/month (10M requests, 30M CPU-ms) is cheap but still event-driven only — no continuous workers. Good for lightweight API gateways, Telegram webhook receivers, and request routing. Not for signal generation.

---

### Azure Functions

| Attribute | Consumption Plan Free | Paid |
|---|---|---|
| **Executions** | 1M/month | $0.20 per 1M executions |
| **Compute** | 400,000 GB-seconds/month | $0.000016/GB-s |
| **RAM** | 1.5 GB max (Consumption) | — |
| **Timeout** | 5 minutes (default), 10 min (max) | — |
| **Persistence** | None | — |
| **Credit card** | Yes (for account) | — |

**Verdict**: Same pattern as Lambda/Cloud Functions. Event-driven only, not for continuous workers.

---

## 2. Containers

### AWS Fargate

| Attribute | Free Tier | Paid |
|---|---|---|
| **Free tier** | **None** — no always-free Fargate | — |
| **vCPU** | — | $0.04048/vCPU-hour (x86), $0.03238/vCPU-hour (ARM) |
| **RAM** | — | $0.004445/GB-hour (x86), $0.003556/GB-hour (ARM) |
| **Storage** | 20 GB ephemeral free | $0.000111/GB-hour (over 20 GB) |
| **Persistence** | Ephemeral only (task storage wiped on stop) | EFS mount extra |
| **Timeout** | None (runs until stopped) | — |
| **Credit card** | Yes | — |
| **Spot pricing** | — | Up to 70% discount (interruptible) |

**Cost example**: 1 vCPU + 2 GB RAM on ARM = ~$26/month. On Fargate Spot = ~$8/month.

**Verdict**: No free tier, but Fargate Spot is very cheap for interruptible workloads. Not ideal for continuous trading workers (Spot can be reclaimed with 2-min warning). On-demand Fargate is ~40% more expensive than equivalent EC2. Better to use a VPS.

---

### GCP Cloud Run

| Attribute | Free Tier | Paid |
|---|---|---|
| **Requests** | 2M/month | $0.40 per 1M requests |
| **CPU** | 180,000–240,000 vCPU-seconds/month (region-dependent) | $0.00001800–$0.00002400/vCPU-s |
| **RAM** | 360,000–450,000 GiB-seconds/month | $0.00000200–$0.00000350/GiB-s |
| **Bandwidth** | 1 GB egress/month (NA) | Premium tier rates |
| **Timeout** | 60 minutes per request | — |
| **Persistence** | None (stateless) | — |
| **Scale to zero** | Yes (no charge when idle) | — |
| **Credit card** | $300 trial requires CC; Always Free does not | — |

**Cost example**: Always-on worker (1 vCPU, 512 MiB) = ~$11.61/month after free tier. With CPU-only-during-request billing, much cheaper for intermittent workloads.

**Verdict**: **Strong candidate for Flux.** The free tier covers a surprising amount. A batch job running 1 min/hour costs $0.00/month. Even an always-on worker is ~$12/month. Scale-to-zero means you only pay when processing. Good for signal generation that runs periodically. Not ideal for always-on monitoring (use a VPS for that).

---

### Azure Container Apps

| Attribute | Free Tier (per subscription) | Paid |
|---|---|---|
| **vCPU-seconds** | 180,000/month | ~$0.000024/vCPU-s |
| **GiB-seconds** | 360,000/month | ~$0.0000035/GiB-s |
| **HTTP requests** | 2M/month | $0.40 per 1M |
| **Scale to zero** | Yes | — |
| **Timeout** | No hard limit for jobs | — |
| **Persistence** | None | — |
| **Credit card** | Yes (for account) | — |

**Verdict**: Very similar to Cloud Run. Generous free tier (180K vCPU-seconds ≈ 50 hours of CPU time). Good for bursty, event-driven container workloads. The free grant is per-subscription, not per-app, so multiple apps share it.

---

## 3. Lightweight VPS

### Hetzner Cloud

| Plan | vCPU | RAM | Storage | Bandwidth | Price/month |
|---|---|---|---|---|---|
| CX23 | 2 shared | 4 GB | 40 GB NVMe | 20 TB | ~$9 (€8.49) |
| CPX11 | 2 AMD | 2 GB | 40 GB NVMe | 20 TB | ~$14 (€12.99) |
| CPX22 | 2 AMD | 4 GB | 80 GB NVMe | 20 TB | ~$19 (€17.49) |
| CAX11 | 2 ARM | 4 GB | 40 GB NVMe | 20 TB | ~$10 (€8.99) |
| CPX21 | 3 AMD | 4 GB | 80 GB NVMe | 20 TB | ~$28 (€24.99) |

- **Free tier**: None
- **Billing**: Hourly, monthly cap
- **Persistence**: Full (NVMe SSD)
- **Timeout**: None (always-on)
- **Credit card**: Yes (or PayPal)
- **Notes**: Prices increased 30-43% in April 2026. Still cheapest EU cloud. 20 TB bandwidth is absurdly generous. ARM (CAX) line offers best value.

**Verdict**: **Best overall value for Flux.** A CX23 at $9/month can run 10-20 lightweight Python workers continuously. 20 TB bandwidth is more than enough. ARM instances (CAX11) at $10/month offer 4 GB RAM — perfect for running multiple workers + a small database.

---

### DigitalOcean

| Plan | vCPU | RAM | Storage | Bandwidth | Price/month |
|---|---|---|---|---|---|
| Basic | 1 | 512 MB | 10 GB SSD | 500 GB | $4 |
| Basic | 1 | 1 GB | 25 GB SSD | 1 TB | $6 |
| Basic | 2 | 2 GB | 50 GB SSD | 2 TB | $12 |
| Basic | 2 | 4 GB | 80 GB SSD | 4 TB | $24 |

- **Free tier**: None (but $200 credit for 60 days for new accounts)
- **Billing**: Per-second (since Jan 2026), 60-sec minimum, monthly cap
- **Persistence**: Full (SSD)
- **Timeout**: None
- **Credit card**: Yes
- **Notes**: Per-second billing is great for ephemeral workloads. Monthly cap means you never pay more than the listed price.

**Verdict**: The $4/month Basic droplet is the cheapest entry point. 512 MB RAM is tight but can run 2-3 ultra-lightweight workers. The $6/month (1 GB RAM) is the sweet spot for a small Flux deployment. More expensive than Hetzner for equivalent specs.

---

### Linode (Akamai Cloud)

| Plan | vCPU | RAM | Storage | Bandwidth | Price/month |
|---|---|---|---|---|---|
| Nanode | 1 | 1 GB | 25 GB SSD | 1 TB | $5 |
| Shared | 2 | 2 GB | 50 GB SSD | 2 TB | $10 |
| Shared | 4 | 8 GB | 160 GB SSD | 4 TB | $24 |

- **Free tier**: None ($100 credit for new accounts)
- **Billing**: Hourly, monthly cap
- **Persistence**: Full
- **Timeout**: None
- **Credit card**: Yes

**Verdict**: Competitive with DigitalOcean. Nanode at $5/month is a good entry. Slightly more expensive than Hetzner for equivalent specs.

---

### Vultr

| Plan | vCPU | RAM | Storage | Bandwidth | Price/month |
|---|---|---|---|---|---|
| Cloud Compute | 1 | 1 GB | 25 GB NVMe | 2 TB | $5 |
| High Frequency | 1 | 1 GB | 32 GB NVMe | 2 TB | $6 |
| High Performance | 2 | 4 GB | 100 GB NVMe | 3 TB | $28 |
| VX1 (dedicated) | 2 | 4 GB | 100 GB NVMe | 3 TB | $43.80 |

- **Free tier**: None
- **Billing**: Hourly, monthly cap
- **Persistence**: Full
- **Timeout**: None
- **Credit card**: Yes

**Verdict**: Similar pricing to Linode. High Frequency tier at $6/month offers NVMe storage. VX1 line offers dedicated CPU at competitive rates.

---

## 4. Free Tier Databases

### Supabase (PostgreSQL)

| Attribute | Free Tier | Pro ($25/month) |
|---|---|---|
| **Database size** | 500 MB | 8 GB (+$0.125/GB) |
| **RAM** | 500 MB (shared) | Dedicated |
| **File storage** | 1 GB | 100 GB |
| **Bandwidth** | 5 GB egress | 250 GB egress |
| **API requests** | Unlimited | Unlimited |
| **Edge Functions** | 500,000 invocations/month | 2M invocations |
| **Active projects** | 2 | Unlimited |
| **Inactivity pause** | **After 7 days** | Never |
| **Backups** | None | 7-day retention |
| **Credit card** | **No** | — |
| **Persistence** | Yes (but pauses) | Yes |

**Verdict**: **Best free database for Flux.** 500 MB is enough for signal data, user configs, and trade logs for a small deployment. The 7-day inactivity pause is the main gotcha — a simple cron ping prevents it. No credit card required. PostgreSQL is ideal for time-series trading data. Upgrade to Pro at $25/month when you need more space and no pauses.

---

### MongoDB Atlas

| Attribute | M0 (Free) | Flex ($8-30/month) | M10 ($57/month) |
|---|---|---|---|
| **Storage** | 512 MB | 5 GB | 10-128 GB |
| **RAM** | Shared | Shared | 2 GB |
| **vCPU** | Shared | Shared | 2 |
| **Ops/sec** | 100 | 100-500 | Higher |
| **Sort memory** | 32 MB | — | — |
| **Backups** | None | Snapshots | Automated |
| **Credit card** | **No** | Yes | Yes |
| **Persistence** | Yes | Yes | Yes |
| **SLA** | None | None | Yes |

**Verdict**: M0 free tier is genuinely free with no credit card. 512 MB fills fast with trading data. Flex at $8/month is a reasonable upgrade. MongoDB's document model is less ideal for time-series trading data than PostgreSQL. Prefer Supabase for Flux.

---

### PlanetScale (MySQL/Vitess or PostgreSQL)

| Attribute | Free Tier | Paid |
|---|---|---|
| **Free tier** | **None** (discontinued April 2024) | — |
| **Cheapest** | — | $5/month (single-node PS-5 Postgres) |
| **HA** | — | $15/month (3-node) |
| **Storage** | — | 10 GB included |
| **Credit card** | — | Yes |

**Verdict**: **Not an option.** PlanetScale eliminated its free tier in April 2024. Cheapest is $5/month for a single-node Postgres. No reason to choose this over Supabase's free tier.

---

### Firebase (Firestore / Realtime Database)

| Attribute | Spark (Free) | Blaze (Pay-as-you-go) |
|---|---|---|
| **Firestore storage** | 1 GiB | 1 GiB + metered |
| **Firestore reads** | 50,000/day | Metered ($0.03/100K) |
| **Firestore writes** | 20,000/day | Metered ($0.09/100K) |
| **Realtime DB storage** | 1 GB | 1 GB + $5/GB |
| **Realtime DB download** | 10 GB/month | $1/GB overage |
| **Bandwidth** | 10 GiB/month egress | Metered |
| **Cloud Functions** | 2M invocations/month | $0.40/M overage |
| **Credit card** | **No** | Yes |
| **Persistence** | Yes | Yes |

**Verdict**: Firestore's free tier is generous for small-scale data. The 50K reads/day limit is fine for a few users but will be tight at 100 users. No credit card on Spark plan. However, Firestore is a NoSQL document store — less ideal for time-series trading data than PostgreSQL. Good for user preferences, session data, and real-time state. Use alongside Supabase, not as primary trading database.

---

## 5. Background Workers and Queues

### Self-Hosted (on VPS)

| Option | Description | Cost |
|---|---|---|
| **Celery + Redis** | Classic Python task queue. Redis as broker, Celery workers process tasks. | Free (self-hosted) |
| **RQ (Redis Queue)** | Simpler than Celery. Python library, Redis backend. | Free (self-hosted) |
| **APScheduler** | In-process scheduler. No separate broker needed. | Free (self-hosted) |
| **Dramatiq** | Modern alternative to Celery, simpler API. | Free (self-hosted) |
| **Huey** | Lightweight task queue, supports Redis/SQLite. | Free (self-hosted) |

**Verdict**: **Self-hosted is the clear winner for Flux.** Running Redis + Celery/RQ on the same VPS as your workers costs nothing extra. No external service dependencies. Full control over concurrency, retries, and scheduling.

---

### Hosted Queue Services

| Service | Free Tier | Paid | Notes |
|---|---|---|---|
| **Inngest** | 10K events/month | $50/month+ | Event-driven, good DX, but limited free tier |
| **Trigger.dev** | 100K tasks/month | $20/month+ | Good for TypeScript/Python, generous free tier |
| **Railway** | $1/month credit | Pay-as-you-go | Not a queue, but can run workers |
| **Render** | 750 hours/month (web services) | $7/month+ | Can run background workers |
| **Cloudflare Queues** | 1M operations/month | $0.40/M operations | Tied to Cloudflare Workers |
| **AWS SQS** | 1M requests/month (always free) | $0.40 per 1M | Requires AWS account, CC |
| **GCP Pub/Sub** | 10 GiB/month | Tiered | Requires GCP account |
| **Azure Service Bus** | 1M operations/month | Tiered | Requires Azure account |

**Verdict**: AWS SQS has a genuinely free tier (1M requests/month, always free) but requires an AWS account with credit card. Cloudflare Queues is interesting if you're already on Cloudflare. For Flux, self-hosted Redis + Celery/RQ on a Hetzner VPS is simplest and cheapest.

---

## Summary Recommendations for Flux

### Phase 1: Single User (1-3 accounts) — $0-9/month

| Component | Choice | Cost |
|---|---|---|
| **Compute** | Hetzner CX23 (2 vCPU, 4 GB) or GCP e2-micro (free) | $0-9/month |
| **Database** | Supabase Free (PostgreSQL, 500 MB) | $0 |
| **Queue** | Self-hosted Redis + RQ/Celery | $0 |
| **Telegram Bot** | Same VPS | $0 |
| **Total** | | **$0-9/month** |

### Phase 2: Small Team (5-10 users, 15-50 accounts) — $25-50/month

| Component | Choice | Cost |
|---|---|---|
| **Compute** | Hetzner CPX22 (2 vCPU, 4 GB) or CX33 (4 vCPU, 8 GB) | $15-28/month |
| **Database** | Supabase Pro (8 GB, no pause) | $25/month |
| **Queue** | Self-hosted Redis (same VPS) | $0 |
| **Load balancing** | Hetzner LB11 | $8/month |
| **Total** | | **$25-50/month** |

### Phase 3: Growth (50-100 users, 150-500 accounts) — $100-300/month

| Component | Choice | Cost |
|---|---|---|
| **Compute** | 3-5 Hetzner CPX22/CPX32 instances | $60-150/month |
| **Database** | Supabase Pro or Hetzner Managed PostgreSQL | $25-60/month |
| **Queue** | Self-hosted Redis Cluster | $0 |
| **Load balancing** | Hetzner LB11 (x2 for HA) | $16/month |
| **Object storage** | Hetzner Object Storage (S3-compatible) | $6/month |
| **Total** | | **$100-300/month** |

---

## Key Findings

1. **Hetzner Cloud is the clear winner for compute.** Best price-to-performance ratio. 20 TB bandwidth is unmatched. ARM instances (CAX line) offer even better value.

2. **Supabase Free is the best database for starting.** 500 MB PostgreSQL, no credit card, no time limit. The 7-day inactivity pause is easily worked around with a cron ping.

3. **Self-hosted Redis + Celery/RQ is the best queue.** No external dependencies, no cost, full control. Runs on the same VPS as workers.

4. **Serverless functions (Lambda, Cloud Run, etc.) are NOT suitable for continuous workers.** They're event-driven with timeouts. Use them for webhooks, APIs, and scheduled batch jobs — not for always-on signal generation.

5. **GCP's always-free e2-micro VM** (0.25 vCPU, 1 GB RAM, 30 GB HDD) is a genuine $0 option for a single lightweight worker, but it's very limited. Good for a Telegram bot + light monitoring.

6. **Cloudflare Workers free tier** is genuinely free (no CC) but the 10ms CPU limit makes it useless for computation. Good only for request routing and webhook receivers.

7. **PlanetScale has no free tier** — avoid for cost-sensitive deployments.

8. **DigitalOcean's $4/month Basic droplet** is the cheapest entry point but 512 MB RAM is very tight. The $6/month (1 GB) is more practical.

9. **Fargate has no free tier** and is ~40% more expensive than equivalent EC2/VPS. Fargate Spot is cheap but interruptible — risky for trading.

10. **Azure Container Apps** has a generous free tier (180K vCPU-seconds) but requires credit card and is better for bursty workloads than continuous workers.

---

## Credit Card Requirements Summary

| Service | Free Tier | CC Required |
|---|---|---|
| AWS Lambda | Yes (never expires) | Yes |
| GCP Cloud Run | Yes | No (Always Free), Yes ($300 trial) |
| GCP Compute Engine | Yes (e2-micro) | No (Always Free), Yes ($300 trial) |
| Cloudflare Workers | Yes | **No** |
| Azure Container Apps | Yes | Yes |
| Hetzner | No | Yes |
| DigitalOcean | No | Yes |
| Linode | No | Yes |
| Vultr | No | Yes |
| Supabase | Yes | **No** |
| MongoDB Atlas | Yes (M0) | **No** |
| PlanetScale | No | Yes |
| Firebase | Yes (Spark) | **No** |
