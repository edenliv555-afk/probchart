"""Live record integrity: outcomes only from finished sessions, append-only corrections, no after-close news.
Run: python -m pytest -q test_live_record.py"""
import importlib.util
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def A():
    spec = importlib.util.spec_from_file_location("app_under_test", HERE / "app.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def ny(A, *t):
    return datetime(*t, tzinfo=A.NY)


def test_session_clock(A):
    assert A._in_session(ny(A, 2026, 12, 17, 10, 0))
    assert not A._in_session(ny(A, 2026, 12, 17, 16, 5))
    assert not A._in_session(ny(A, 2026, 12, 19, 12, 0))  # Saturday
    assert A._news_cutoff(ny(A, 2026, 12, 17, 16, 5)) == ny(A, 2026, 12, 17, 16, 0)
    assert A._news_cutoff(ny(A, 2026, 12, 17, 11, 0)) == ny(A, 2026, 12, 17, 11, 0)


def test_unfinished_bar_is_not_resolved(A):
    assert A._session_over(pd.Timestamp.now() - pd.Timedelta(days=1))
    assert not A._session_over(pd.Timestamp.now() + pd.Timedelta(days=1))


def _write(d, preds, outs, void=None):
    pd.DataFrame(preds).to_csv(d / "lean_predictions.csv", index=False)
    pd.DataFrame(outs).to_csv(d / "lean_outcomes.csv", index=False)
    if void:
        pd.DataFrame(void).to_csv(d / "lean_outcomes_void.csv", index=False)


def test_voided_rows_wait_for_a_correction(A, tmp_path, monkeypatch):
    monkeypatch.setattr(A, "LIVE_DIR", tmp_path)
    preds = [dict(date=dt, logged_at=dt, sym=s, price=1, score=0.1, line="x", earn_soon=False, sig="{}")
             for dt in ("2026-12-01", "2026-12-02") for s in ("A", "B")]
    outs = [dict(date="2026-12-01", sym=s, h=1, ret=0.5, spy_ret=0.1, up=1) for s in ("A", "B")]
    outs.append(dict(date="2026-12-02", sym="A", h=1, ret=0.2, spy_ret=0.0, up=1))
    _write(tmp_path, preds, outs, [dict(date="2026-12-01", h=1, reason="unfinished bar")])
    v = A.lean_outcomes()
    assert set(zip(v["date"], v["sym"])) == {("2026-12-02", "A")}
    pd.DataFrame([dict(date="2026-12-01", sym="A", h=1, ret=0.01, spy_ret=0.0, up=1)]).to_csv(
        tmp_path / "lean_outcomes.csv", mode="a", header=False, index=False)
    v = A.lean_outcomes()
    row = v[(v["date"] == "2026-12-01") & (v["sym"] == "A")]
    assert len(row) == 1 and float(row["ret"].iloc[0]) == 0.01  # the correction, not the voided first row
    assert ("2026-12-01", "B") not in set(zip(v["date"], v["sym"]))  # still waiting for its correction


def test_resolver_appends_corrections_only_for_finished_sessions(A, tmp_path, monkeypatch):
    monkeypatch.setattr(A, "LIVE_DIR", tmp_path)
    days = pd.bdate_range("2026-11-02", periods=15)
    preds = [dict(date=days[0].strftime("%Y-%m-%d"), logged_at="x", sym="A", price=1, score=0.1, line="x", earn_soon=False, sig="{}")]
    outs = [dict(date=days[0].strftime("%Y-%m-%d"), sym="A", h=1, ret=9.9, spy_ret=0.0, up=1)]
    _write(tmp_path, preds, outs, [dict(date=days[0].strftime("%Y-%m-%d"), h=1, reason="unfinished bar")])
    px = pd.DataFrame({"Close": [100.0 + i for i in range(len(days))]}, index=days)
    monkeypatch.setattr(A, "get_hist", lambda s, max_age=0: px)
    A.lean_resolve()
    raw = pd.read_csv(tmp_path / "lean_outcomes.csv")
    assert len(raw) == 1 + len(A.LEAN_H)  # first row kept untouched, plus h=1 correction and the other horizons
    assert float(raw["ret"].iloc[0]) == 9.9
    v = A.lean_outcomes()
    assert abs(float(v[v["h"] == 1]["ret"].iloc[0]) - 0.01) < 1e-9
    A.lean_resolve()  # idempotent
    assert len(pd.read_csv(tmp_path / "lean_outcomes.csv")) == 1 + len(A.LEAN_H)


def test_completeness_is_judged_at_download_time(A):
    """A bar downloaded at 15:25 ET stays unfinished even if the resolver runs after 16:30 (slow cloud run)."""
    ny = A.NY
    bar = pd.Timestamp("2026-12-17")
    assert not A._session_over(bar, datetime(2026, 12, 17, 15, 25, tzinfo=ny))
    assert A._session_over(bar, datetime(2026, 12, 17, 16, 31, tzinfo=ny))
    assert A._session_over(bar, datetime(2026, 12, 18, 9, 0, tzinfo=ny))


def test_early_close_days(A):
    from datetime import date
    ny = A.NY
    assert A._close_min(date(2026, 11, 27)) == 13 * 60  # day after Thanksgiving
    assert A._close_min(date(2026, 11, 26)) == 16 * 60
    assert A._close_min(date(2026, 12, 24)) == 13 * 60
    assert A._close_min(date(2025, 7, 3)) == 13 * 60
    assert not A._in_session(datetime(2026, 12, 24, 14, 0, tzinfo=ny))
    assert A._news_cutoff(datetime(2026, 12, 24, 14, 0, tzinfo=ny)).hour == 13
    assert A._session_over(pd.Timestamp("2026-12-24"), datetime(2026, 12, 24, 13, 31, tzinfo=ny))


def test_halted_stock_resolves_on_the_market_calendar(A, tmp_path, monkeypatch):
    """One missing bar (trading halt) must not shift the horizons: h counts market sessions (SPY), and the h-th session
    is resolved when the stock has a bar that day."""
    monkeypatch.setattr(A, "LIVE_DIR", tmp_path)
    days = pd.bdate_range("2026-11-02", periods=15)
    d0 = days[0].strftime("%Y-%m-%d")
    _write(tmp_path, [dict(date=d0, logged_at="x", sym="A", price=1, score=0.1, line="x", earn_soon=False, sig="{}")], [], [])
    (tmp_path / "lean_outcomes.csv").unlink()  # nothing resolved yet
    spy = pd.DataFrame({"Close": [100.0] * len(days)}, index=days)
    stock = pd.DataFrame({"Close": [100.0 + i for i in range(len(days))]}, index=days).drop(days[2])  # halted on day 2
    monkeypatch.setattr(A, "get_hist", lambda s, max_age=0: spy if s == "SPY" else stock)
    A.lean_resolve()
    o = pd.read_csv(tmp_path / "lean_outcomes.csv").set_index("h")["ret"]
    assert sorted(o.index) == sorted(A.LEAN_H)  # h=1, 5, 10 all resolved
    assert abs(o.loc[5] - 0.05) < 1e-9 and abs(o.loc[10] - 0.10) < 1e-9  # the 5th / 10th market session, not shifted


def test_voided_prediction_day_is_excluded(A, tmp_path, monkeypatch):
    monkeypatch.setattr(A, "LIVE_DIR", tmp_path)
    p = [dict(date=d, logged_at="x", sym="A", price=1, score=0.1, line="x", earn_soon=False, sig="{}") for d in ("2026-11-02", "2026-11-03")]
    _write(tmp_path, p, [], [])
    (tmp_path / "lean_outcomes.csv").unlink()
    (tmp_path / "lean_predictions_void.csv").write_text('date,reason\n2026-11-02,"after-hours price"\n', encoding="utf-8")
    assert list(A._lean_preds()["date"]) == ["2026-11-03"]


def test_tech_panel_rsi_is_wilder_like_the_chart(A):
    import numpy as np
    rng = np.random.default_rng(1)
    c = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.004, 0.02, 300))), index=pd.bdate_range("2024-01-01", periods=300))
    df = pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * 0.99, "Close": c, "Volume": 1e6})
    d = c.diff()
    g = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean().iloc[-1]
    l_ = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean().iloc[-1]
    out = A.tech_analysis(df, 5)
    items = out[0] if isinstance(out, tuple) else out
    items = items if isinstance(items, list) else items.get("items", [])
    row = next(i for i in items if i["title"] == "RSI (14)")
    assert row["value"] == f"{100 - 100 / (1 + g / l_):.0f}"


def test_sec_quarters_derive_q4_and_stay_point_in_time(tmp_path, monkeypatch):
    """Q4 = annual minus the three quarters inside it; a quarter is invisible before its filing date."""
    import pandas as pd
    import sec_q
    f = lambda s, e, v, filed, form="10-Q": {"start": s, "end": e, "val": v, "filed": filed, "form": form}
    rev = [f("2024-01-01", "2024-03-31", 10, "2024-05-01"), f("2024-04-01", "2024-06-30", 11, "2024-08-01"),
           f("2024-07-01", "2024-09-30", 12, "2024-11-01"), f("2024-01-01", "2024-12-31", 50, "2025-02-20", "10-K"),
           f("2025-01-01", "2025-03-31", 15, "2025-05-01")]
    d = sec_q.extract({"facts": {"us-gaap": {"Revenues": {"units": {"USD": rev}}}}})
    assert list(d.end) == ["2024-03-31", "2024-06-30", "2024-09-30", "2024-12-31", "2025-03-31"]
    assert d.set_index("end").loc["2024-12-31", "rev"] == 17          # 50 - 10 - 11 - 12
    assert d.set_index("end").loc["2024-12-31", "filed"] == "2025-02-20"
    d.insert(0, "sym", "XYZ")
    monkeypatch.setattr(sec_q, "_cache", d)
    q = sec_q.quarters("XYZ", asof="2025-04-30")
    assert q[0]["end"] == "2024-12-31"                                  # Q1 2025 not filed yet
    q = sec_q.quarters("XYZ", asof="2025-05-02")
    assert q[0]["end"] == "2025-03-31" and abs(q[0]["rev_yoy"] - 0.5) < 1e-9   # 15 vs 10 a year earlier
