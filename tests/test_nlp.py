"""NLP modul tesztjei: pontozás, cache, és főleg a look-ahead mentes illesztés.
Hálózat nélkül futnak (a VADER teszt kihagyódik, ha a szótár nem tölthető le)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tozsde.config import load_config
from tozsde.data import FinnhubNewsProvider
from tozsde.nlp import (CachedSentimentModel, FinBertModel, SentimentModel, VaderModel,
                        add_decision_time, align_news_to_bars, build_sentiment_features,
                        daily_sentiment, news_text, score_news, sentiment_model_from_config)

NY = "America/New_York"
FIXTURES = Path(__file__).parent / "fixtures"


class FakeModel(SentimentModel):
    """Determinisztikus 'modell': a szövegben lévő good/bad szavak alapján."""
    name = "fake-v1"

    def __init__(self):
        self.calls = 0
        self.seen: list[str] = []

    def score(self, texts):
        self.calls += 1
        self.seen.extend(texts)
        return np.array([1.0 if "good" in t else -1.0 if "bad" in t else 0.0 for t in texts])


def _bars(days=("2024-01-12", "2024-01-16", "2024-01-17", "2024-01-18")):
    idx = pd.DatetimeIndex([pd.Timestamp(f"{d} 16:00", tz=NY) for d in days], name="timestamp")
    return pd.DataFrame({"close": np.arange(len(idx), dtype=float) + 100}, index=idx)


def _news(times, scores):
    stamps = pd.DatetimeIndex([pd.Timestamp(t) for t in times]).tz_localize(NY)
    return pd.DataFrame({"published_at": stamps, "sentiment": np.asarray(scores, dtype=float)})


# ------------------------------------------------------------ döntési idő --
def test_decision_time_is_cutoff_on_bar_day():
    b = add_decision_time(_bars(), "15:30")
    assert b["decision_time"].iloc[0] == pd.Timestamp("2024-01-12 15:30", tz=NY)
    assert (b["decision_time"] <= b.index).all()


def test_decision_time_never_after_bar_close():
    b = add_decision_time(_bars(), "18:00")   # zárás utáni "döntés" nem lehet
    assert (b["decision_time"] == b.index).all()
    assert (add_decision_time(_bars(), None)["decision_time"] == _bars().index).all()


def test_decision_time_keeps_output_timezone():
    bars = _bars()
    bars.index = bars.index.tz_convert("UTC")
    b = add_decision_time(bars, "15:30", NY)
    assert b["decision_time"].iloc[0] == pd.Timestamp("2024-01-12 20:30", tz="UTC")


# ------------------------------------------------- legutolsó ismert hír --
def test_align_respects_lag_exactly():
    bars = add_decision_time(_bars(), "15:30")
    news = _news(["2024-01-12 15:29:00", "2024-01-12 15:29:30"], [0.5, -0.9])
    out = align_news_to_bars(bars, news, min_news_lag="1min")
    # 15:29:00 + 1 perc = 15:30 -> még belefér; 15:29:30 + 1 perc = 15:30:30 -> már nem
    assert out["sentiment"].iloc[0] == 0.5
    assert out["sentiment"].iloc[1] == -0.9      # a következő napon már ismert
    assert out["news_published_at"].iloc[0] == pd.Timestamp("2024-01-12 15:29", tz=NY)


def test_align_after_close_news_goes_to_next_day_and_nan_before_first():
    bars = add_decision_time(_bars(), "15:30")
    news = _news(["2024-01-12 17:00"], [0.7])
    out = align_news_to_bars(bars, news)
    assert np.isnan(out["sentiment"].iloc[0])
    assert out["sentiment"].iloc[1] == 0.7
    assert out.index.equals(bars.index)


# ------------------------------------------------------- napi összesítés --
def test_daily_windows_weekend_holiday_and_after_cutoff():
    bars = add_decision_time(_bars(), "15:30")
    news = _news([
        "2024-01-12 10:00",   # péntek nap közben -> péntek
        "2024-01-12 15:45",   # péntek a döntés után -> kedd (hétfő ünnep: MLK nap)
        "2024-01-13 12:00",   # szombat -> kedd
        "2024-01-15 09:00",   # hétfő (zárva) -> kedd
        "2024-01-16 15:00",   # kedd -> kedd
        "2024-01-17 20:00",   # szerda este -> csütörtök
    ], [1.0, -1.0, -1.0, 1.0, 1.0, 0.4])
    out = daily_sentiment(bars, news, ewm_halflife=None)
    assert out["news_count"].tolist() == [1, 4, 0, 1]
    assert out["sentiment_mean"].iloc[0] == 1.0
    assert out["sentiment_mean"].iloc[1] == 0.0
    assert np.isnan(out["sentiment_mean"].iloc[2])          # nem volt hír: NaN, nem 0
    assert out["sentiment_mean"].iloc[3] == pytest.approx(0.4)


def _brute_force(bars, news, lag):
    """Referencia: ciklussal, a definíció szerint."""
    dec = bars["decision_time"].tolist()
    avail = (news["published_at"] + pd.Timedelta(lag)).tolist()
    lows = [dec[0] - pd.offsets.BDay(1)] + dec[:-1]
    res = []
    for lo, hi in zip(lows, dec):
        sel = [s for a, s in zip(avail, news["sentiment"]) if lo < a <= hi]
        res.append((len(sel), np.mean(sel) if sel else np.nan))
    return res


def test_daily_matches_brute_force_on_random_news():
    rng = np.random.default_rng(7)
    days = pd.bdate_range("2024-03-01", "2024-04-30")
    bars = add_decision_time(_bars([d.strftime("%Y-%m-%d") for d in days]), "15:30")
    t0 = pd.Timestamp("2024-03-01", tz=NY)
    times = sorted(t0 + pd.Timedelta(seconds=int(x)) for x in rng.integers(0, 60 * 86400, 400))
    news = pd.DataFrame({"published_at": pd.DatetimeIndex(times),
                         "sentiment": rng.uniform(-1, 1, len(times))})
    out = daily_sentiment(bars, news.sample(frac=1, random_state=1), min_news_lag="5min",
                          coverage_start=t0)
    ref = _brute_force(bars, news, "5min")
    assert out["news_count"].tolist() == [r[0] for r in ref]
    np.testing.assert_allclose(out["sentiment_mean"], [r[1] for r in ref], equal_nan=True)


def test_future_news_never_changes_past_values():
    """A legfontosabb look-ahead teszt: egy későbbi hír hozzáadása a korábbi
    napok értékét (és a simított értéket) nem változtathatja meg."""
    bars = add_decision_time(_bars(), "15:30")
    base = _news(["2024-01-12 09:00", "2024-01-16 11:00"], [0.5, -0.2])
    extra = _news(["2024-01-16 15:29:30", "2024-01-17 08:00"], [-1.0, 1.0])
    a = daily_sentiment(bars, base, coverage_start="2024-01-11")
    b = daily_sentiment(bars, pd.concat([base, extra]), coverage_start="2024-01-11")
    cols = ["news_count", "sentiment_mean", "sentiment_ewm"]
    pd.testing.assert_frame_equal(a[cols].iloc[:2], b[cols].iloc[:2])
    assert not a[cols].iloc[2:].equals(b[cols].iloc[2:])


def test_coverage_start_gives_nan_and_ewm_decays():
    bars = add_decision_time(_bars(), "15:30")
    out = daily_sentiment(bars, _news(["2024-01-16 10:00"], [1.0]), ewm_halflife=1)
    assert out[["news_count", "sentiment_mean", "sentiment_ewm"]].iloc[0].isna().all()
    assert out["news_count"].iloc[1:].tolist() == [1, 0, 0]
    ewm = out["sentiment_ewm"].iloc[1:].to_numpy()
    assert ewm[0] == 1.0 and ewm[0] > ewm[1] > ewm[2] > 0   # hír nélkül halványul


def test_empty_news_gives_all_nan():
    bars = add_decision_time(_bars(), "15:30")
    out = daily_sentiment(bars, _news([], []))
    assert out["news_count"].isna().all() and len(out) == len(bars)


def test_naive_timestamps_and_negative_lag_rejected():
    bars = add_decision_time(_bars(), "15:30")
    naive = pd.DataFrame({"published_at": pd.to_datetime(["2024-01-12 10:00"]), "sentiment": [1.0]})
    with pytest.raises(ValueError, match="időzóna"):
        daily_sentiment(bars, naive)
    with pytest.raises(ValueError, match="negatív"):
        align_news_to_bars(bars, _news(["2024-01-12 10:00"], [1.0]), min_news_lag="-1min")
    with pytest.raises(KeyError):
        align_news_to_bars(_bars(), _news(["2024-01-12 10:00"], [1.0]))


# --------------------------------------------------------- pontozás, cache --
def test_news_text_joins_fields_and_skips_empty():
    df = pd.DataFrame({"headline": ["Good quarter.", "Bad"], "summary": ["Details", ""]})
    assert news_text(df).tolist() == ["Good quarter. Details", "Bad"]


def test_cached_model_scores_each_text_once(tmp_path):
    fake = FakeModel()
    m = CachedSentimentModel(fake, tmp_path)
    a = m.score(["good news", "bad news", "good news"])
    b = CachedSentimentModel(fake, tmp_path).score(["bad news", "good news"])  # új példány: fájlból
    assert a.tolist() == [1.0, -1.0, 1.0] and b.tolist() == [-1.0, 1.0]
    assert fake.seen == ["good news", "bad news"]      # duplikátum és második futás nem hív modellt
    assert m.path.name == "sentiment_fake-v1.pkl"


def test_cache_saves_in_chunks_and_resumes(tmp_path):
    class Flaky(FakeModel):
        calls = 0

        def score(self, texts):
            Flaky.calls += 1
            if Flaky.calls == 2:
                raise RuntimeError("megszakítva")
            return super().score(texts)
    texts = ["good a", "bad b", "good c", "bad d", "good e"]
    with pytest.raises(RuntimeError):
        CachedSentimentModel(Flaky(), tmp_path, chunk_size=2).score(texts)
    fake = FakeModel()
    out = CachedSentimentModel(fake, tmp_path, chunk_size=2).score(texts)
    assert out.tolist() == [1.0, -1.0, 1.0, -1.0, 1.0]
    assert fake.seen == ["good c", "bad d", "good e"]   # az első részlet megmaradt


def test_cache_separates_models(tmp_path):
    class Other(FakeModel):
        name = "other-v1"

        def score(self, texts):
            return np.full(len(texts), 0.3)
    CachedSentimentModel(FakeModel(), tmp_path).score(["good"])
    assert CachedSentimentModel(Other(), tmp_path).score(["good"]).tolist() == [0.3]


def test_finbert_score_is_pos_minus_neg_with_fake_backend():
    m = FinBertModel(batch_size=2)
    m._model = object()                                   # betöltés kihagyása
    m._labels = {0: "positive", 1: "negative", 2: "neutral"}
    batches = []

    def fake_probs(batch):
        batches.append(list(batch))
        return np.array([[0.7, 0.1, 0.2] if "up" in t else [0.1, 0.8, 0.1] for t in batch])
    m._probs = fake_probs
    s = m.score(["shares up", "", "shares down", "up again"])
    np.testing.assert_allclose(s, [0.6, 0.0, -0.7, 0.6])
    # üres szöveg nem megy a modellbe; hossz szerint rendezve kötegel, a sorrend mégis marad
    assert batches == [["up again", "shares up"], ["shares down"]]


def test_finbert_missing_dependency_message(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def no_torch(name, *a, **k):
        if name in ("torch", "transformers"):
            raise ImportError(name)
        return real_import(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_torch)
    with pytest.raises(ImportError, match="finbert"):
        FinBertModel().score(["hello"])


@pytest.fixture(scope="module")
def vader():
    m = VaderModel()
    try:
        m._get()
    except (RuntimeError, LookupError) as e:
        pytest.skip(f"VADER szótár nem elérhető: {e}")
    return m


def test_vader_polarity(vader):
    s = vader.score(["Apple beats estimates, shares surge", "Apple misses guidance, stock plunges",
                     "Analyst downgrades Tesla", ""])
    assert s[0] > 0.3 and s[1] < -0.3 and s[2] < 0 and s[3] == 0.0
    assert ((s >= -1) & (s <= 1)).all()


def test_vader_finance_lexicon_can_be_disabled(vader):
    plain = VaderModel(finance_lexicon=False)
    assert plain.score(["Analyst downgrades Tesla"])[0] == 0.0
    assert plain.name != vader.name                       # külön cache


# ---------------------------------------------------------- végponttól végig --
def test_pipeline_end_to_end_with_finnhub_fixture():
    """Finnhub mintahírek (2024-01-15 = MLK ünnep, zárva) -> 2024-01-16 kedd."""
    items = json.loads((FIXTURES / "finnhub_news_sample.json").read_text(encoding="utf-8"))
    news = FinnhubNewsProvider(api_key="T").parse(items, "AAPL")
    cfg = load_config()
    fake = FakeModel()
    feat = build_sentiment_features(_bars(), news, fake, cfg)
    assert {"decision_time", "news_count", "sentiment_mean", "sentiment_ewm"} <= set(feat.columns)
    jan16 = feat.loc[pd.Timestamp("2024-01-16 16:00", tz=NY)]
    in_window = news[(news["published_at"] > pd.Timestamp("2024-01-12 15:29", tz=NY))]
    assert jan16["news_count"] == len(in_window)
    assert feat.index.equals(_bars().index)


def test_model_factory(tmp_path):
    cfg = {"nlp": {"model": "vader"}, "data": {"cache_dir": str(tmp_path)}}
    m = sentiment_model_from_config(cfg)
    assert isinstance(m, CachedSentimentModel) and isinstance(m.model, VaderModel)
    assert isinstance(sentiment_model_from_config(cfg, "finbert", use_cache=False), FinBertModel)
    with pytest.raises(ValueError):
        sentiment_model_from_config(cfg, "gpt")


def test_score_news_adds_column():
    df = pd.DataFrame({"headline": ["good", "bad"], "summary": ["", ""]})
    assert score_news(df, FakeModel())["sentiment"].tolist() == [1.0, -1.0]


# ------------------------------------------------------ hírlefedettség --
from tozsde.nlp import flag_news_quality, news_coverage_report  # noqa: E402


def _daily_counts(counts, start="2024-03-01"):
    days = pd.bdate_range(start, periods=len(counts))
    bars = add_decision_time(_bars([d.strftime("%Y-%m-%d") for d in days]), "15:30")
    times, scores = [], []
    for d, c in zip(days, counts):
        for k in range(c):
            times.append(f"{d.date()} 10:{k % 60:02d}:{k // 60:02d}")
            scores.append(0.1)
    news = _news(times, scores)
    return daily_sentiment(bars, news, coverage_start=f"{days[0].date()} 00:00"), news


def test_low_news_day_flagged_using_only_past():
    counts = [20] * 10 + [2] + [20] * 3
    daily, news = _daily_counts(counts)
    q = flag_news_quality(daily, news, window=5, min_periods=3, low_ratio=0.25)
    assert q["news_low"].tolist() == [False] * 10 + [True] + [False] * 3
    assert not q["sentiment_reliable"].iloc[10] and q["sentiment_reliable"].iloc[9]
    assert q["news_baseline"].iloc[:3].isna().all()        # kevés múlt: nincs ítélet
    # look-ahead: a jövő megváltoztatása a múltbeli jelzést nem érinti
    daily2, news2 = _daily_counts(counts[:11] + [0, 0, 0])
    q2 = flag_news_quality(daily2, news2, window=5, min_periods=3)
    pd.testing.assert_frame_equal(q.iloc[:11][["news_baseline", "news_low"]],
                                  q2.iloc[:11][["news_baseline", "news_low"]])


def test_capped_calendar_day_flagged_but_not_weekend_sum():
    bars = add_decision_time(_bars(["2024-03-01", "2024-03-04", "2024-03-05"]), "15:30")
    times = ([f"2024-03-02 {h:02d}:00" for h in range(3)] + [f"2024-03-03 {h:02d}:00" for h in range(3)]
             + [f"2024-03-05 0{h // 60}:{h % 60:02d}" for h in range(5)])
    news = _news(times, [0.0] * len(times))
    daily = daily_sentiment(bars, news, coverage_start="2024-03-01")
    q = flag_news_quality(daily, news, cap_count=5)
    # hétfő: 6 hír két hétvégi napról -> nem gyanús; kedd: egy naptári napon 5 -> gyanús
    assert q["news_capped"].tolist() == [False, False, True]
    assert q["sentiment_reliable"].tolist() == [False, True, False]   # péntek: nem volt hír


def test_coverage_report_shows_monthly_drop():
    times = [f"2024-07-{d:02d} 10:00" for d in range(1, 29)] * 3 + ["2024-08-05 10:00"]
    rep = news_coverage_report(_news(times, [0.0] * len(times)), cap_count=3)
    assert rep["news"].tolist() == [84, 1]
    assert rep["capped_days"].tolist() == [28, 0]


def test_pipeline_has_quality_columns():
    items = json.loads((FIXTURES / "finnhub_news_sample.json").read_text(encoding="utf-8"))
    news = FinnhubNewsProvider(api_key="T").parse(items, "AAPL")
    feat = build_sentiment_features(_bars(), news, FakeModel(), load_config())
    assert {"news_low", "news_capped", "sentiment_reliable", "news_baseline"} <= set(feat.columns)


def test_vader_lexicon_read_directly_from_zip(monkeypatch, tmp_path):
    # NLTK 3.10.4 Windowson a meglévő zip-et sem tölti be: ilyenkor magunk olvassuk
    pytest.importorskip("nltk")
    import zipfile

    import nltk
    import nltk.sentiment
    from tozsde.nlp import vader

    (tmp_path / "sentiment").mkdir()
    with zipfile.ZipFile(tmp_path / "sentiment" / "vader_lexicon.zip", "w") as z:
        z.writestr(vader.LEXICON_MEMBER, "good\t1.9\t0.9\t[]\nbad\t-2.5\t0.6\t[]")

    def broken(*a, **k):
        raise LookupError("Resource entry not found in installed package")

    monkeypatch.setattr(nltk.sentiment, "SentimentIntensityAnalyzer", broken)
    monkeypatch.setattr(nltk.data, "path", [str(tmp_path)])
    m = vader.VaderModel(finance_lexicon=False)
    s = m.score(["good", "bad", ""])
    assert s[0] > 0 > s[1] and s[2] == 0.0
