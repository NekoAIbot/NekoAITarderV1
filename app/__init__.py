# app/__init__.py
# Lazy import of news module to avoid blocking app imports when pandas is unavailable
def get_news_sentiment(symbol):
    from .news import _get_news_sentiment
    return _get_news_sentiment(symbol)