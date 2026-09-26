# app/news.py
"""News sentiment analysis for Flux.

FinBERT model is loaded lazily (not at import time) to avoid
loading a multi-hundred-MB model when only VADER is needed.
"""
import os
import time
from datetime import datetime, timezone, timedelta
import pandas as pd
from dotenv import load_dotenv

load_dotenv()
NEWSAPI_KEY = os.getenv("NEWSAPI_KEY")

# Lazy-loaded FinBERT (not loaded at import time)
_FINBERT_AVAILABLE = None
_tokenizer = None
_finbert_model = None


def _check_finbert():
    """Check if FinBERT dependencies are available without loading the model."""
    global _FINBERT_AVAILABLE
    if _FINBERT_AVAILABLE is None:
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            _FINBERT_AVAILABLE = True
        except Exception:
            _FINBERT_AVAILABLE = False
    return _FINBERT_AVAILABLE


def _load_finbert():
    """Load FinBERT model lazily."""
    global _tokenizer, _finbert_model
    if _tokenizer is not None:
        return

    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    FINBERT_MODEL = "ProsusAI/finbert"
    _tokenizer = AutoTokenizer.from_pretrained(FINBERT_MODEL)
    _finbert_model = AutoModelForSequenceClassification.from_pretrained(FINBERT_MODEL)
    _finbert_model.eval()


def finbert_score(text: str) -> float:
    """Score text sentiment using FinBERT. Raises if unavailable."""
    if not _check_finbert():
        raise RuntimeError("FinBERT unavailable: torch/transformers not installed.")
    if not text or text.strip() == "":
        return 0.0
    _load_finbert()

    import torch
    inputs = _tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
    with torch.no_grad():
        outputs = _finbert_model(**inputs)
    probs = torch.nn.functional.softmax(outputs.logits, dim=1)[0]
    return probs[2].item() - probs[0].item()


# NewsAPI client (lazy)
_newsapi = None


def _get_newsapi():
    """Get NewsAPI client, creating if needed."""
    global _newsapi
    if _newsapi is None:
        from newsapi import NewsApiClient
        _newsapi = NewsApiClient(api_key=NEWSAPI_KEY) if NEWSAPI_KEY else None
    return _newsapi


LOOKBACK_DAYS = 30
REQUEST_THROTTLE = 1

QUERY_MAP = {
    **{f"{c}USD": c for c in ["EUR", "GBP", "AUD", "CAD", "CHF", "JPY", "NZD"]},
    **{f"{c}USDT": c for c in ["BTC", "ETH", "BNB", "SOL", "ADA", "DOT", "XRP"]},
}


def _fetch_newsapi_bulk(symbol: str, from_dt: datetime, to_dt: datetime) -> list:
    """Fetch news for a single symbol from NewsAPI."""
    client = _get_newsapi()
    if not client:
        return []

    q = QUERY_MAP.get(symbol, symbol)
    try:
        from newsapi import newsapi_exception
        res = client.get_everything(
            q=q,
            from_param=from_dt.strftime("%Y-%m-%dT%H:%M:%S"),
            to=to_dt.strftime("%Y-%m-%dT%H:%M:%S"),
            language="en",
            page_size=100,
            sort_by="publishedAt",
        )
    except Exception:
        return []

    records = []
    for article in res.get("articles", []):
        title = article.get("title")
        published = article.get("publishedAt")
        if not title or not published:
            continue
        timestamp = pd.to_datetime(published)
        try:
            sentiment = finbert_score(title)
        except Exception:
            sentiment = 0.0
        records.append({"timestamp": timestamp, "symbol": symbol, "sentiment": sentiment})
    return records


def fetch_news() -> pd.DataFrame:
    """Fetch historical news for all symbols."""
    from app.news_sentiment import get_news_sentiment as get_vader_sentiment

    all_records = []
    now = datetime.now(timezone.utc)
    start = now - timedelta(days=LOOKBACK_DAYS)

    symbols = list(QUERY_MAP.keys())
    for symbol in symbols:
        records = _fetch_newsapi_bulk(symbol, start, now)
        if not records:
            # Fallback: use VADER (but mark as synthetic)
            for i in range(LOOKBACK_DAYS):
                ts = start + timedelta(days=i)
                all_records.append({
                    "timestamp": ts,
                    "symbol": symbol,
                    "sentiment": get_vader_sentiment(symbol),
                    "synthetic": True,
                })
        else:
            all_records.extend(records)
        time.sleep(REQUEST_THROTTLE)

    if not all_records:
        raise ValueError("No news data available.")

    df = pd.DataFrame(all_records)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.sort_values("timestamp").reset_index(drop=True)


def get_news_series(symbol: str, index: pd.DatetimeIndex, lookback_hours: int = 24) -> pd.Series:
    """Get news sentiment series aligned to index.

    NOTE: This still calls fetch_news() which is expensive.
    For production, pre-fetch news and pass it in.
    """
    news_df = fetch_news()
    if news_df.empty:
        return pd.Series([0.0] * len(index), index=index)

    news_df = news_df[news_df["symbol"] == symbol]
    sentiments = []
    for ts in index:
        window_start = ts - timedelta(hours=lookback_hours)
        relevant = news_df[
            (news_df["timestamp"] < ts) & (news_df["timestamp"] >= window_start)
        ]
        if relevant.empty:
            sentiments.append(0.0)
        else:
            sentiments.append(relevant["sentiment"].mean())
    return pd.Series(sentiments, index=index)


def get_news_sentiment(symbol: str) -> float:
    """Get real-time sentiment for a symbol."""
    now = datetime.now(timezone.utc)
    from_dt = now - timedelta(hours=1)
    records = _fetch_newsapi_bulk(symbol, from_dt, now)
    if records:
        return sum(r["sentiment"] for r in records) / len(records)
    # Fallback to VADER
    from app.news_sentiment import get_news_sentiment as get_vader
    return get_vader(symbol)


# Alias for backward compatibility
_get_news_sentiment = get_news_sentiment
