"""NLP modul: hír-hangulatelemzés (VADER / FinBERT) és időhelyes illesztés."""
from .base import SentimentModel
from .align import align_news_to_bars

__all__ = ["SentimentModel", "align_news_to_bars"]
