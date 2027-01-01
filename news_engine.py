"""
Global market news aggregator with per-headline sentiment scoring.

Pulls Google News RSS feeds across market categories, scores each headline
with VADER, and aggregates a market mood index per category and overall.
Results are cached in-process for 5 minutes to keep the UI snappy.
"""
import logging
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

import data_source
import news_intel

log = logging.getLogger(__name__)
_analyzer = SentimentIntensityAnalyzer()

CATEGORIES = {
    "markets": "stock market today",
    "economy": "global economy inflation fed",
    "crypto": "cryptocurrency bitcoin market",
    "commodities": "oil gold commodities prices",
    "forex": "forex currency dollar",
    "asia": "asia markets nikkei china economy",
    "europe": "europe markets ECB economy",
    "tech": "technology stocks earnings",
}

_cache = {"data": None, "ts": 0}
CACHE_TTL = 300  # seconds


def _sentiment_label(score: float) -> str:
    if score >= 0.35:
        return "bullish"
    if score >= 0.05:
        return "slightly-bullish"
    if score <= -0.35:
        return "bearish"
    if score <= -0.05:
        return "slightly-bearish"
    return "neutral"


def _mood(avg: float | None) -> int | None:
    """[-1, 1] mapped onto a 0-100 mood index; None when there was nothing to score."""
    return int((avg + 1) * 50) if avg is not None else None


def _fetch_category(key: str, query: str, max_articles: int = 10):
    url = (
        "https://news.google.com/rss/search?q="
        + urllib.parse.quote(query)
        + "&hl=en-US&gl=US&ceid=US:en"
    )
    articles = []
    for entry in news_intel.read_feed(url).entries[:max_articles]:
        title = entry.get("title", "")
        score = _analyzer.polarity_scores(title)["compound"]
        published = None
        if entry.get("published"):
            try:
                published = parsedate_to_datetime(entry.published).isoformat()
            except Exception:
                pass
        source = None
        if entry.get("source") and entry.source.get("title"):
            source = entry.source.title
        articles.append({
            "title": title,
            "link": data_source.web_link(entry.get("link")),
            "source": source,
            "published": published,
            "sentiment_score": round(score, 3),
            "sentiment": _sentiment_label(score),
            "category": key,
        })
    return articles


def _category_or_none(item) -> list | None:
    try:
        return _fetch_category(*item)
    except Exception as exc:
        log.warning("news feed %s failed: %s", item[0], data_source.why(exc))
        return None


def get_global_news():
    now = time.time()
    if _cache["data"] and now - _cache["ts"] < CACHE_TTL:
        return _cache["data"]

    categories = {}
    all_articles = []
    # Side by side, so one stuck feed costs its own time limit and no more.
    with ThreadPoolExecutor(max_workers=len(CATEGORIES)) as pool:
        fetched = list(pool.map(_category_or_none, CATEGORIES.items()))
    for key, articles in zip(CATEGORIES, fetched):
        articles = articles or []
        scores = [a["sentiment_score"] for a in articles]
        avg = sum(scores) / len(scores) if scores else None
        categories[key] = {
            "articles": articles,
            "article_count": len(articles),
            "avg_sentiment": round(avg, 3) if avg is not None else None,
            "mood_index": _mood(avg),
        }
        all_articles.extend(articles)

    overall_scores = [a["sentiment_score"] for a in all_articles]
    overall = sum(overall_scores) / len(overall_scores) if overall_scores else None

    all_articles.sort(key=lambda a: a["published"] or "", reverse=True)

    data = {
        "overall_mood_index": _mood(overall),
        "overall_sentiment": _sentiment_label(overall) if overall is not None else None,
        "article_count": len(all_articles),
        "categories": categories,
        "latest": all_articles[:40],
        "generated_at": now,
    }
    _cache.update(data=data, ts=now)
    if all(articles is None for articles in fetched):
        data.update(news_intel.FEEDS_DOWN)
        _cache["ts"] = now - CACHE_TTL + news_intel.FAILED_TTL
    return data


def get_ticker_news(symbol: str, max_articles: int = 12):
    """One ticker's headlines and tone, from news_intel so every screen shows the same rating."""
    intel = news_intel.get_news_intel(symbol, max_total=max_articles)
    score = intel["weighted_score"]
    return {
        "symbol": symbol,
        "articles": [{
            **{k: a[k] for k in ("title", "link", "source", "published", "sentiment_score")},
            "sentiment": _sentiment_label(a["sentiment_score"]),
            "category": "ticker",
        } for a in intel["articles"]],
        "article_count": intel["article_count"],
        "avg_sentiment": score,
        "mood_index": intel["rating"],
        "sentiment": _sentiment_label(score) if score is not None else None,
        **{k: intel[k] for k in news_intel.FEEDS_DOWN if k in intel},
    }
