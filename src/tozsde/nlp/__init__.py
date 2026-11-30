"""NLP modul: hír-hangulatelemzés (VADER) és időhelyes illesztés."""
from .align import add_decision_time, align_news_to_bars, daily_sentiment
from .base import SentimentModel
from .cache import CachedSentimentModel
from .pipeline import (build_sentiment_features, news_text, score_news,
                       sentiment_model_from_config)
from .quality import capped_days, flag_news_quality, news_coverage_report
from .vader import VaderModel

__all__ = [
    "SentimentModel", "VaderModel", "CachedSentimentModel",
    "align_news_to_bars", "add_decision_time", "daily_sentiment",
    "news_text", "score_news", "sentiment_model_from_config", "build_sentiment_features",
    "flag_news_quality", "news_coverage_report", "capped_days",
]
