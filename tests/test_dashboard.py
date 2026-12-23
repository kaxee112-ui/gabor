"""A böngészős felület számításainak tesztjei (hálózat nélkül)."""
import json
import math
import threading
import urllib.request

import numpy as np
import pandas as pd
import pytest

from tozsde.dashboard.estimates import DEFAULTS, estimate_one
from tozsde.dashboard import (EstimateStore, compare, hit_rate, make_estimates, market_state,
                              movers, premarket, target_session)
from tozsde.dashboard import live, server
from tozsde.dashboard.live import chart_payload

NY = "America/New_York"


def ts(s):
    return pd.Timestamp(s, tz=NY)


def test_target_session():
    assert target_session(ts("2026-11-30 08:00")) == pd.Timestamp("2026-11-30", tz=NY)   # hétfő nyitás előtt
    assert target_session(ts("2026-11-30 10:00")) == pd.Timestamp("2026-12-01", tz=NY)   # nyitás után: holnap
    assert target_session(ts("2026-11-29 07:00")) == pd.Timestamp("2026-11-30", tz=NY)   # vasárnap: hétfő
    assert target_session(ts("2026-11-27 17:00")) == pd.Timestamp("2026-11-30", tz=NY)   # péntek este: hétfő


def test_market_state():
    assert market_state(ts("2026-11-30 09:00")) == "nyitás előtt"
    assert market_state(ts("2026-11-30 09:30")) == "nyitva"
    assert market_state(ts("2026-11-30 16:00")) == "zárva"
    assert market_state(ts("2026-11-29 12:00")) == "zárva"
    assert market_state(ts("2026-12-25 10:00")) == "zárva"   # karácsony


def test_target_session_skips_holiday():
    assert f"{target_session(ts('2026-12-24 17:00')):%Y-%m-%d}" == "2026-12-28"


def rows():
    vol = 0.01 * math.sqrt(252)   # napi 1% volatilitás
    return [
        {"ticker": "AAA", "own": False, "vol": vol, "fresh_z": -2.0, "fresh_count": 12, "pre": -0.01},
        {"ticker": "BBB", "own": True, "vol": vol, "fresh_z": 1.5, "fresh_count": 8, "pre": None},
        {"ticker": "CCC", "own": False, "vol": vol, "fresh_z": float("nan"), "z": 0.0, "fresh_count": 0},
        {"ticker": "DDD", "own": False, "vol": float("nan"), "fresh_z": 3.0},   # nincs volatilitás: nincs jelzés
    ]


def test_make_estimates_bands_and_order():
    est = make_estimates(rows(), ts("2026-11-29 12:00"))
    assert est["target_date"] == "2026-11-30" and est["before_open"]
    assert [e["ticker"] for e in est["losers"]] == ["AAA"]
    assert [e["ticker"] for e in est["winners"]] == ["BBB"]
    a = est["losers"][0]
    # közép = -1% + 0.25 * 1% * (-2) = -1.5%, sáv ±0.5%
    assert a["center"] == pytest.approx(-0.015, abs=1e-4)
    assert a["lo"] == pytest.approx(-0.020, abs=1e-4) and a["hi"] == pytest.approx(-0.010, abs=1e-4)
    assert a["reason"].startswith("Mellette: friss hírek negatív") and "nyitás előtt" in a["reason"]
    assert est["no_signal"] == ["CCC", "DDD"]
    assert est["winners"][0]["own"] is True
    assert len(est["all"]) == 4


def test_make_estimates_picks_strongest_first():
    vol = 0.01 * math.sqrt(252)
    rs = [{"ticker": f"T{i}", "vol": vol, "fresh_z": z, "fresh_count": 10}
          for i, z in enumerate([-0.6, 0.6, -2.0, 2.0, -1.0, 0.2, 1.2])]
    est = make_estimates(rs, ts("2026-11-29 12:00"), {"top_n": 2})
    assert [e["ticker"] for e in est["losers"]] == ["T2", "T4"]
    assert [e["ticker"] for e in est["winners"]] == ["T3", "T6"]   # T5 (z 0,2) nem jel


def test_reason_and_no_signal():
    vol = 0.01 * math.sqrt(252)
    st = {**DEFAULTS}
    e = estimate_one({"ticker": "X", "vol": vol, "fresh_z": 1.2, "fresh_count": 9,
                      "pre": -0.001, "trend": "csökkenő"}, st)
    assert e["signal"] and e["reason"] == "Mellette: friss hírek pozitív (9 friss hír) · Ellene: csökkenő trend"
    # kevés hír, nem megbízható régi hangulat: nincs jelzés
    e = estimate_one({"ticker": "Y", "vol": vol, "fresh_z": None, "z": 2.0, "reliable": False,
                      "fresh_count": 2}, st)
    assert not e["signal"] and e["reason"] == "Nincs jelzés: gyenge hírhangulat, kevés friss hír (2)"


def test_store_keeps_first_estimate(tmp_path):
    st = EstimateStore(tmp_path)
    first = make_estimates(rows(), ts("2026-11-29 12:00"))
    st.save_first(first)
    later = make_estimates([dict(r, fresh_z=-r.get("fresh_z", 0) if r.get("fresh_z") == r.get("fresh_z") else 0)
                            for r in rows()], ts("2026-11-30 08:00"))
    kept = st.save_first(later)
    assert kept["created_at"] == first["created_at"]
    assert st.load("2026-11-30")["created_at"] == first["created_at"]


def test_compare_and_hit_rate(tmp_path):
    st = EstimateStore(tmp_path)
    est = make_estimates(rows(), ts("2026-11-29 12:00"))
    st.save_first(est)
    c = compare(est, {"AAA": -0.012, "BBB": 0.03})
    a = next(r for r in c if r["ticker"] == "AAA")
    b = next(r for r in c if r["ticker"] == "BBB")
    assert a["in_band"] and a["off"] == 0
    assert not b["in_band"] and b["off"] > 0

    daily = pd.DataFrame({"AAA": [100.0, 98.8], "BBB": [50.0, 51.5]},
                         index=pd.to_datetime(["2026-11-27", "2026-11-30"]))
    # zárás előtt még nem számít
    assert hit_rate(st, daily, ts("2026-11-30 12:00"), 7)["total"] == 0
    h = hit_rate(st, daily, ts("2026-11-30 17:00"), 7)
    assert h["total"] == 2 and h["hits"] == 1 and h["rate"] == 0.5
    assert h["mean_error"] == pytest.approx((abs(-0.012 - est["losers"][0]["center"])
                                             + abs(0.03 - est["winners"][0]["center"])) / 2)
    assert hit_rate(st, daily, ts("2026-11-30 17:00"))["total"] == 2          # összes
    assert hit_rate(st, daily, ts("2026-11-30 17:00"), last=True)["day"] == "2026-11-30"


def test_hit_rate_skips_late_estimate(tmp_path):
    st = EstimateStore(tmp_path)
    est = make_estimates(rows(), ts("2026-11-29 12:00"))
    est["before_open"] = False
    st.save_first(est)
    daily = pd.DataFrame({"AAA": [100.0, 98.8]}, index=pd.to_datetime(["2026-11-27", "2026-11-30"]))
    assert hit_rate(st, daily, ts("2026-11-30 17:00"), 7)["total"] == 0


def intraday(prepost=False):
    idx = []
    for day in ["2026-11-26", "2026-11-27"]:
        start = "04:00" if prepost else "09:30"
        end = "19:55" if prepost else "15:55"
        idx += list(pd.date_range(f"{day} {start}", f"{day} {end}", freq="5min", tz=NY))
    idx = pd.DatetimeIndex(idx)
    df = pd.DataFrame(index=idx, data={"AAA": 100.0, "BBB": 100.0, "CCC": 100.0})
    d2 = idx.date == pd.Timestamp("2026-11-27").date()
    t930 = idx == ts("2026-11-27 09:30")
    df.loc[d2 & (idx >= ts("2026-11-27 09:30")), "AAA"] = 97.0
    df.loc[d2 & (idx >= ts("2026-11-27 09:30")), "BBB"] = 102.0
    df.loc[d2 & (idx > ts("2026-11-27 09:30")), "CCC"] = 105.0   # a 9:35-ös pillanatkép után mozdul
    assert t930.sum() == 1
    return df


def test_movers_snapshot_after_open():
    m = movers(intraday(), snapshot_min=5, n=5)
    assert m["session_date"] == "2026-11-27" and m["snapshot"] == "09:35"
    assert [r["ticker"] for r in m["fallers"]] == ["AAA"]
    assert [r["ticker"] for r in m["risers"]] == ["BBB"]       # CCC a pillanatkép után mozdult
    assert m["fallers"][0]["chg"] == pytest.approx(-0.03)
    assert m["current"]["CCC"]["chg"] == pytest.approx(0.05)


def test_premarket_only_before_open():
    df = intraday(prepost=True)
    df.loc[(df.index.date == pd.Timestamp("2026-11-27").date()) & (df.index < ts("2026-11-27 09:30")), "AAA"] = 99.0
    pre = premarket(df, ts("2026-11-27 09:00"))
    assert pre["AAA"] == pytest.approx(-0.01)
    assert premarket(df, ts("2026-11-27 10:00")) == {}


def test_chart_payload_1d_uses_previous_close():
    idx = pd.date_range("2026-11-26 09:30", periods=3, freq="5min", tz=NY).append(
        pd.date_range("2026-11-27 09:30", periods=3, freq="5min", tz=NY))
    h = pd.DataFrame({"Close": [10, 11, 12, 13, 14, 15]}, index=idx)
    p = chart_payload("AAA", "1D", h)
    assert len(p["points"]) == 3 and p["first"] == 12 and p["last"] == 15 and p["intraday"]
    p = chart_payload("AAA", "1M", h)
    assert p["first"] == 10 and not p["intraday"]


def test_chart_payload_daily_candles_and_marks():
    i = pd.date_range(end="2026-12-02", periods=60, freq="B", tz=NY)
    c = pd.Series(100.0, index=i)
    o = c.copy()
    c.iloc[-2], o.iloc[-2] = 95, 100      # piros nap
    c.iloc[-1], o.iloc[-1] = 101, 94      # zöld, átfogja: bikás bekebelezés
    c.iloc[-30:-3] = [100 - k * .5 for k in range(27)]   # előtte esés
    o.iloc[-30:-3] = c.iloc[-30:-3] + .3
    h = pd.DataFrame({"Open": o, "High": pd.concat([o, c], axis=1).max(axis=1) + .1,
                      "Low": pd.concat([o, c], axis=1).min(axis=1) - .1, "Close": c}, index=i)
    p = chart_payload("AAA", "1M", h)
    assert len(p["points"][0]) == 6 and p["points"][-1][3] == 94
    assert [len(p["points"]) - 1, "bikás bekebelezés", 1] in p["marks"]


def test_server_overview_and_http(tmp_path, monkeypatch):
    from tozsde.config import load_config
    cfg = load_config()
    cfg["data"]["cache_dir"] = str(tmp_path)
    cfg["data"]["tickers"] = ["AAA", "BBB", "CCC"]
    cfg["data"]["own_tickers"] = ["BBB"]
    cfg["report"]["out_dir"] = str(tmp_path)
    (tmp_path / "jelentes_2026-11-27.html").write_text("<p>napi</p>", encoding="utf-8")
    app = server.Dashboard(cfg)
    monkeypatch.setattr(app, "ensure_estimate", lambda now=None: None)
    monkeypatch.setattr(live, "fetch_intraday", lambda t, prepost=False, field="Close": intraday())
    monkeypatch.setattr(live, "fetch_daily", lambda t, period="3mo": pd.DataFrame())
    est = make_estimates(rows()[:2], ts("2026-11-26 20:00"))
    assert est["target_date"] == "2026-11-27"
    app.store.save_first(est)
    o = app.overview(ts("2026-11-27 12:00"))
    assert o["market"] == "nyitva"
    assert o["movers"]["snapshot_local"] == "15:35"
    assert o["estimate"]["target_date"] == "2026-11-27"
    aaa = o["estimate"]["losers"][0]
    assert aaa["ticker"] == "AAA" and aaa["actual"] == pytest.approx(-0.03)
    st = {r["ticker"]: r for r in o["stocks"]}
    assert st["AAA"]["est"]["signal"] and st["CCC"]["est"] is None and st["CCC"]["volume"] > 0
    assert st["AAA"]["huf"] == pytest.approx(100_000 * (-0.03 - server.trade_cost(app.cfg)))
    json.dumps(o)   # JSON-képes (NaN nélkül)

    monkeypatch.setattr(live, "fetch_chart", lambda t, tf: {"ticker": t, "tf": tf, "points": []})
    srv = server.ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(app))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        html = urllib.request.urlopen(base + "/").read().decode("utf-8")
        assert "Tájékoztató becslés" in html and "nem garancia" in html
        c = json.loads(urllib.request.urlopen(base + "/api/chart?t=AAA&tf=1W").read())
        assert c["tf"] == "1W"
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + "/api/chart?t=ZZZ&tf=1W")
        assert e.value.code == 400

        def edit(t, add, ctype="application/json"):
            q = urllib.request.Request(base + "/api/own", json.dumps({"t": t, "add": add}).encode(),
                                       {"Content-Type": ctype})
            return json.loads(urllib.request.urlopen(q).read())["own"]
        monkeypatch.setattr(app, "load_info", lambda: None)
        monkeypatch.setattr(live, "fetch_chart", lambda t, tf: {"points": [1] if t == "NEW" else []})
        assert edit("aaa", True) == ["BBB", "AAA"]
        assert app.overview(ts("2026-11-27 12:00"))["estimate"]["picks"][-1]["own"]   # régi becslésnél is

        def buy(**d):
            q = urllib.request.Request(base + "/api/buy", json.dumps(d).encode(), {"Content-Type": "application/json"})
            urllib.request.urlopen(q)
            return {r["ticker"]: r for r in app.overview(ts("2026-11-27 12:00"))["stocks"]}["AAA"]
        r = buy(t="AAA", date="2026-11-03", price="50", qty="2")
        assert r["buy"]["pct"] == pytest.approx(r["price"] / 50 - 1)
        assert r["buy"]["gain"] == pytest.approx(2 * (r["price"] - 50))
        assert server.Dashboard(cfg).buys["AAA"] == {"date": "2026-11-03", "price": 50.0, "qty": 2.0}
        assert buy(t="AAA", date="2026-11-03", price="50", qty="")["buy"]["gain"] is None
        for bad in [{"price": "-1"}, {"price": "5", "qty": "-1"}, {"price": "5", "date": "2999-01-01"}, {"t": "CCC"}]:
            with pytest.raises(urllib.error.HTTPError):
                buy(**{"t": "AAA", "date": "2026-11-03", "price": "5", **bad})
        assert buy(t="AAA")["buy"] is None
        assert edit("BBB", False) == ["AAA"] and "BBB" in app.tickers
        assert edit("new", True) == ["AAA", "NEW"] and "NEW" in app.tickers
        assert app.cfg["data"]["own_tickers"] == ["AAA", "NEW"]
        for bad in [("ZZZ", True), ("<b>", True), ("AAA", False, "text/plain")]:
            with pytest.raises(urllib.error.HTTPError):
                edit(*bad)
        assert server.Dashboard(cfg).own == ["AAA", "NEW"]   # újraindítás után is
        assert urllib.request.urlopen(base + "/jelentes").read() == b"<p>napi</p>"
        assert urllib.request.urlopen(base + "/favicon.ico").read()[:4] == b"\x00\x00\x01\x00"
    finally:
        srv.shutdown()
        srv.server_close()


def test_learn_slowly_from_closed_days_only(tmp_path):
    from tozsde.dashboard.estimates import learn
    st = EstimateStore(tmp_path)
    days = pd.bdate_range("2026-11-02", periods=10)
    rng = np.random.default_rng(0)
    rets = {}
    for d in days:
        items = []
        for t in ["AAA", "BBB", "CCC", "DDD"]:
            pre, z = rng.normal(0, 0.01), rng.normal(0, 1)
            items.append({"ticker": t, "pre": pre, "z": z, "vol_d": 0.02})
            rets.setdefault(t, []).append(0.5 * pre + 0.5 * 0.02 * z)   # valódi: b = 0,5, k = 0,5
        st.save_first({"target_date": f"{d:%Y-%m-%d}", "before_open": True, "all": items})
    r = pd.DataFrame(rets, index=days)
    daily = pd.concat([pd.DataFrame(100.0, index=[days[0] - pd.Timedelta(days=3)], columns=r.columns),
                       100 * (1 + r).cumprod()])
    w = learn(st, daily, ts("2026-11-13 17:00"))          # mind a 10 nap lezárt
    assert w["days"] == 10
    assert w["sent_weight"] == pytest.approx(0.25 + (0.5 - 0.25) / 3)   # 10 / (10 + 20) arányban mozdul
    assert w["pre_weight"] == pytest.approx(1.0 + (0.5 - 1.0) / 3)
    assert learn(st, daily, ts("2026-11-13 12:00"))["days"] == 9          # a mai még nem zárt: nem tanul belőle
    assert learn(st, daily, ts("2026-11-05 17:00"))["sent_weight"] == 0.25  # 4 nap, 5-nél kevesebb nap: alapsúly
    est = make_estimates(rows(), ts("2026-11-15 12:00"), w)
    e = est["all"][0]
    assert e["center"] == pytest.approx(w["pre_weight"] * e["pre"] + w["sent_weight"] * e["vol_d"] * e["z"])


def test_advice_picks_and_record(tmp_path):
    from tozsde.dashboard.estimates import advice_record, picks, record_text
    est = make_estimates(rows(), ts("2026-11-26 20:00"))
    adv = {e["ticker"]: e["advice"] for e in est["all"]}
    assert adv == {"AAA": "eladás ajánlott", "BBB": "vétel ajánlott", "CCC": "tartás", "DDD": "tartás"}
    assert [e["ticker"] for e in picks(est["all"])] == ["BBB"]   # AAA eladás, de nem saját
    st = EstimateStore(tmp_path)
    st.save_first(est)
    daily = pd.DataFrame({"AAA": [100, 98], "BBB": [100, 101], "CCC": [100, 100]},
                         index=pd.to_datetime(["2026-11-25", "2026-11-27"]))
    assert advice_record(st, daily, ts("2026-11-27 12:00"), 0.0025)["days"] == 0   # még nem zárt
    r = advice_record(st, daily, ts("2026-11-27 17:00"), 0.0025)
    assert r["days"] == 1 and r["all"]["n"] == 2 and r["all"]["hits"] == 2
    assert r["all"]["net"] == pytest.approx(0.015 - 0.0025) and r["picks"]["n"] == 1
    assert r["hold"] == pytest.approx(-0.01 / 3)
    assert "2/2" in record_text(r) and "+9,2%" in record_text(r)


def test_cloud_estimate_md_and_import(tmp_path, monkeypatch):
    from tozsde.dashboard import __main__ as cli
    from tozsde.config import load_config
    monkeypatch.setattr(cli, "CLOUD_DIR", tmp_path / "felho" / "becslesek")
    monkeypatch.setattr(server, "CLOUD_DIR", tmp_path / "felho" / "becslesek")
    est = make_estimates(rows(), ts("2026-11-29 12:00"))
    EstimateStore(cli.CLOUD_DIR).save_first(est)
    cli.write_md(est, ["BBB"])
    md = (tmp_path / "felho" / "BECSLES.md").read_text(encoding="utf-8")
    assert "Becslés: 2026-11-30" in md and "| AAA | eladás ajánlott | -1,5% |" in md
    assert "| BBB (saját) | vétel ajánlott |" in md and "még nincs lezárt nap" in md
    cfg = load_config()
    cfg["data"]["cache_dir"] = str(tmp_path / "gep")
    assert server.Dashboard(cfg).store.load("2026-11-30")["target_date"] == "2026-11-30"   # a gépre átvéve


def test_fetch_info_finnhub_cached(tmp_path, monkeypatch):
    import requests
    import tozsde.config as config
    calls = []

    class R:
        def json(self):
            return {"name": "Apple Inc", "finnhubIndustry": "Technology", "marketCapitalization": 3e6}
    monkeypatch.setattr(config, "get_secret", lambda n: "k")
    monkeypatch.setattr(requests, "get", lambda *a, **k: calls.append(1) or R())
    monkeypatch.setattr(live.time, "sleep", lambda s: None)
    f = tmp_path / "ceg.json"
    info = live.fetch_info(["AAPL"], f)
    assert info["AAPL"] == {"name": "Apple Inc", "sector": "Technológia", "cap": 3e12}
    assert live.fetch_info(["AAPL"], f) == info and len(calls) == 1   # fájlból, újra nem kéri


def test_fund_parse_and_summary():
    from tozsde.dashboard import fund
    text = ('"Alap neve:","Eurizon"\n"Dátum","Árfolyam","NEÉ"\n'
            '"2025/01/02","1,2","5"\n"2024/12/31","1,1","5"\n"2024/09/02","1,0","5"\n'
            '"2024/08/30","0,9","5"\n"2004/08/30","",""\n')
    px = fund.parse(text)
    assert list(px) == [0.9, 1.0, 1.1, 1.2]
    s = fund.summary(px, "2024-09-01", units=1000)
    assert s["start"] == "2024-09-02" and s["first"] == 1.0
    assert s["total"] == pytest.approx(0.2) and s["gain"] == pytest.approx(200) and s["value"] == pytest.approx(1200)
    assert fund.summary(px, "2024-09-01", units=1000, invested=1100)["gain"] == pytest.approx(100)
    assert [y["year"] for y in s["years"]] == [2024, 2025]
    assert s["years"][0]["ret"] == pytest.approx(0.1) and s["years"][1]["ret"] == pytest.approx(1.2 / 1.1 - 1)


def test_premarket_estimate_replaces_stale(tmp_path):
    from tozsde.dashboard.estimates import outdated
    st = EstimateStore(tmp_path)

    def est(pre, before_open=True):
        return {"target_date": "2026-11-30", "before_open": before_open, "all": [{"pre": pre}]}

    st.save_first(est(0.0))
    assert outdated(st.load("2026-11-30"), ts("2026-11-30 08:00"), "07:30")
    assert not outdated(st.load("2026-11-30"), ts("2026-11-30 07:00"), "07:30")   # még korai
    assert not outdated(st.load("2026-11-30"), ts("2026-11-30 10:00"), "07:30")   # már nyitva
    assert not outdated(st.load("2026-11-30"), ts("2026-11-27 08:00"), "07:30")   # nem a célnap
    assert st.save_first(est(0.01, before_open=False))["all"][0]["pre"] == 0.0    # nyitás után nem írja felül
    assert st.save_first(est(0.01))["all"][0]["pre"] == 0.01
    assert st.save_first(est(0.02))["all"][0]["pre"] == 0.01
    assert not outdated(st.load("2026-11-30"), ts("2026-11-30 08:00"), "07:30")
