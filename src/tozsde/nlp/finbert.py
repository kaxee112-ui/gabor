"""FinBERT: pénzügyi hírekre tanított transzformer (Hugging Face, ProsusAI/finbert).

Pontosabb a VADER-nél pénzügyi szövegen, de lassabb, és nagy függőség kell
hozzá:  pip install -e ".[finbert]"   (transformers + torch, CPU-n is fut).

* Pontszám = P(pozitív) - P(negatív), tehát -1 ... +1 (a semleges valószínűség
  a nullához húz).
* Első használatkor a modell (~400 MB) letöltődik a Hugging Face cache-be.
* CPU-n kb. 10-50 hír/másodperc; ezért érdemes CachedSentimentModel-lel
  használni (a factory ezt alapból megteszi), így minden hírt csak egyszer
  pontoz, a következő futás már a cache-ből olvas.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .base import SentimentModel

DEFAULT_MODEL = "ProsusAI/finbert"


class FinBertModel(SentimentModel):
    def __init__(self, model_name: str = DEFAULT_MODEL, batch_size: int = 16,
                 max_length: int = 256, device: str = "cpu", num_threads: int | None = None):
        self.model_name = model_name
        self.batch_size = int(batch_size)
        self.max_length = int(max_length)
        self.device = device
        self.num_threads = num_threads
        self.name = f"finbert:{model_name}:len{self.max_length}"
        self._tok = None
        self._model = None
        self._labels: dict[int, str] | None = None

    # -- betöltés (lusta: csak első pontozáskor) ---------------------------
    def _load(self):
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as e:
            raise ImportError(
                "A FinBERT-hez transformers és torch kell: pip install -e \".[finbert]\" "
                "(vagy állítsd a configban nlp.model: vader értékre)") from e
        if self.num_threads:
            torch.set_num_threads(int(self.num_threads))
        self._tok = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._model.to(self.device).eval()
        self._labels = {int(k): str(v).lower() for k, v in self._model.config.id2label.items()}

    def _probs(self, batch: list[str]) -> np.ndarray:
        """Valószínűségek (n, n_címke) a `self._labels` sorrendjében."""
        import torch

        enc = self._tok(batch, padding=True, truncation=True, max_length=self.max_length,
                        return_tensors="pt").to(self.device)
        with torch.no_grad():
            logits = self._model(**enc).logits
        return torch.softmax(logits, dim=-1).cpu().numpy()

    # -- pontozás -----------------------------------------------------------
    def score(self, texts: Sequence[str]) -> np.ndarray:
        texts = [t or "" for t in texts]
        out = np.zeros(len(texts), dtype=float)
        todo = [i for i, t in enumerate(texts) if t.strip()]
        if not todo:
            return out
        self._load()
        pos = self._label_index("positive")
        neg = self._label_index("negative")
        # Hossz szerint rendezve kevesebb a kitöltés (padding): gyorsabb CPU-n.
        todo.sort(key=lambda i: len(texts[i]))
        for k in range(0, len(todo), self.batch_size):
            idx = todo[k:k + self.batch_size]
            p = self._probs([texts[i] for i in idx])
            out[idx] = p[:, pos] - p[:, neg]
        return np.clip(out, -1.0, 1.0)

    def _label_index(self, label: str) -> int:
        for i, name in (self._labels or {}).items():
            if name == label:
                return i
        raise ValueError(f"A modellben nincs '{label}' címke: {self._labels}")
