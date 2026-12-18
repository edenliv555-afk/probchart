"""Known-answer tests for stock_prob.py. Run: python -m pytest probchart/test_stock_prob.py -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import stock_prob as sp  # noqa: E402


def rw(n, mu=0.0, sig=0.01, seed=1, p0=100.0):
    r = np.random.default_rng(seed).normal(mu, sig, n)
    return p0 * np.exp(np.cumsum(r))


def frame(c, seed=2):
    idx = pd.bdate_range("2020-01-01", periods=len(c))
    return pd.DataFrame({"Close": c, "High": c * 1.005, "Low": c * 0.995}, index=idx)


def test_wilson_known_values():
    lo, hi = sp.wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    assert sp.wilson(0, 0) == (0.0, 1.0)
    lo, hi = sp.wilson(0, 10)
    assert lo == 0.0 and 0.2 < hi < 0.35  # 0 of 10 is NOT "0% chance"


def test_up_outcomes():
    y = sp.up_outcomes([1, 2, 1, 3], 1)
    assert list(y[:3]) == [1, 0, 1] and np.isnan(y[3])
    y = sp.up_outcomes([1, 1, 1, 2, 0], 2)  # ties are NOT up
    assert list(y[:3]) == [0, 1, 0] and np.isnan(y[3:]).all()


def test_base_rate_effective_sample_is_n_over_h():
    c = np.arange(1, 101, dtype=float)  # always rising
    b = sp.base_rate(c, 5)
    assert b["p"] == 1.0 and b["n"] == 95 and b["n_eff"] == pytest.approx(19.0)
    assert b["lo"] < 0.9  # 19 effective observations cannot prove 100%


def test_state_codes():
    up = 100 * 1.01 ** np.arange(300)
    dn = 100 * 0.99 ** np.arange(300)
    su, sd = sp.state_codes(up), sp.state_codes(dn)
    assert (su[:199] == -1).all() and (sd[:199] == -1).all()
    assert su[-1] == 5 and sd[-1] == 0
    flat = np.full(300, 100.0)
    assert sp.state_codes(flat)[-1] == 1  # not above its own MA (equal), r20 = 0


def test_shrunk_rate():
    assert sp.shrunk_rate(0.9, 0, 0.53) == pytest.approx(0.53)
    assert sp.shrunk_rate(0.9, 1e9, 0.53) == pytest.approx(0.9, abs=1e-6)
    assert sp.shrunk_rate(0.8, 30, 0.5, m=30) == pytest.approx(0.65)


def test_touch_hist_hand_made():
    n = 8
    C = np.full(n, 100.0)
    H, L = C.copy(), C.copy()
    H[2] = 106  # for t=0 (window days 1..3): +5% hit on day 2
    r = sp.touch_hist(H, L, C, up=0.05, dn=0.03, N=3)
    assert r["n"] == 5
    # windows t=0,1 contain day 2 (days 1-3, 2-4) -> up first; t=2.. window starts at 3, no hit
    assert r["p_up_first"] == pytest.approx(2 / 5) and r["p_dn_first"] == 0
    L2 = C.copy(); H2 = C.copy(); H2[2] = 106; L2[2] = 96  # both on the same day -> stop first
    r2 = sp.touch_hist(H2, L2, C, 0.05, 0.03, 3)
    assert r2["p_up_first"] == 0 and r2["p_dn_first"] == pytest.approx(2 / 5)
    L3 = C.copy(); L3[1] = 96; H3 = C.copy(); H3[3] = 106  # stop on day 1, target on day 3 -> stop first
    r3 = sp.touch_hist(H3, L3, C, 0.05, 0.03, 3)
    # t=0 window 1..3: stop day1 then target day3 -> stop first; t=1 (2..4) and t=2 (3..5) contain the target only -> up first
    assert r3["p_dn_first"] == pytest.approx(1 / 5) and r3["p_up_first"] == pytest.approx(2 / 5)


def test_touch_sim_matches_gamblers_ruin():
    r = np.random.default_rng(5).normal(0, 0.01, 5000)
    up, dn = 0.20, 0.10
    A, B = np.log1p(up), -np.log1p(-dn)
    expect = B / (A + B)  # driftless random walk, barriers far apart, long horizon
    s = sp.touch_sim(r, up, dn, N=1500, nsims=4000, block=1, seed=3)
    assert s["p_up_first"] == pytest.approx(expect, abs=0.05)
    assert s["p_up_first"] + s["p_dn_first"] + s["p_neither"] == pytest.approx(1.0)


def test_range_quantiles_normal():
    c = rw(4000, sig=0.01, seed=7)
    q = sp.range_quantiles(c, 5)
    assert q[0.5] == pytest.approx(0.0, abs=0.006)
    assert q[0.9] == pytest.approx(np.exp(1.2816 * 0.01 * np.sqrt(5)) - 1, abs=0.01)
    assert q[0.1] < q[0.25] < q[0.5] < q[0.75] < q[0.9]


def test_analyze_no_lookahead():
    c = rw(900, mu=0.0003, seed=11)
    df = frame(c)
    t = df.index[600]
    a = sp.analyze(df, h=5, asof=t)
    df2 = df.copy()
    df2.iloc[601:] = df2.iloc[601:].sample(frac=1, random_state=0).to_numpy() * 3.0  # wreck the future
    b = sp.analyze(df2, h=5, asof=t)
    for k in ("p_final", "ci", "state", "base", "range", "touch_hist", "touch_sim"):
        assert a[k] == b[k], k
    assert a["asof"] == str(t.date())


def test_walk_forward_no_lookahead():
    c = rw(900, seed=12)
    h, t0 = 5, 500
    w1 = sp.walk_forward(c, h)
    c2 = c.copy()
    c2[t0 + 1:] = c2[t0 + 1:][::-1] * 2.0
    w2 = sp.walk_forward(c2, h)
    a = w1[w1.t <= t0].set_index("t")
    b = w2[w2.t <= t0].set_index("t")
    assert len(a) > 20
    pd.testing.assert_frame_equal(a[["p_base", "p_state", "p_shrunk"]], b[["p_base", "p_state", "p_shrunk"]])


def test_measuring_tool_gives_zero_skill_on_noise_and_positive_on_real_signal():
    h = 5
    skills_noise = []
    for seed in range(8):
        w = sp.walk_forward(rw(1500, seed=100 + seed), h)
        skills_noise.append(sp.skill(w.p_shrunk, w.p_base, w.y))
    assert abs(np.mean(skills_noise)) < 0.01  # pure random walk: no gain, no fake gain

    # planted signal: every 5-day block's drift is decided by the state visible at the block's start
    # (a 20d drop worse than -5% -> +0.5%/day for the next 5 days, otherwise -0.2%/day). Block starts line up with walk_forward's t grid.
    skills_sig = []
    for seed in range(8):
        rng = np.random.default_rng(200 + seed)
        c = [100.0] * 21
        while len(c) < 2600:
            drift = 0.005 if c[-1] / c[-21] - 1 < -0.05 else -0.002
            for _ in range(h):
                c.append(c[-1] * np.exp(rng.normal(drift, 0.01)))
        w = sp.walk_forward(np.array(c), h, start=260)
        skills_sig.append(sp.skill(w.p_shrunk, w.p_base, w.y))
    assert np.mean(skills_sig) > 0.05 and min(skills_sig) > 0.0  # detects a real effect in every one of 8 worlds


def test_reliability_bins():
    p = np.array([0.41, 0.42, 0.61, 0.62])
    y = np.array([0, 1, 1, 1])
    r = sp.reliability(p, y)
    assert [x["n"] for x in r] == [2, 2] and r[0]["was"] == 0.5 and r[1]["was"] == 1.0


def test_today_stats_known_answers():
    lr = np.tile([0.01, -0.01], 200)  # constant 1% vol, price bounded
    c = 100 * np.exp(np.cumsum(lr))
    t = sp.today_stats(c)
    assert t["vr"] == pytest.approx(1.0, abs=1e-6) and abs(t["z1"]) == pytest.approx(1.0, abs=1e-6)
    lr2 = lr.copy(); lr2[-1] = 0.05  # +5% day after 1% vol -> z = 5
    t2 = sp.today_stats(100 * np.exp(np.cumsum(lr2)))
    assert t2["z1"] == pytest.approx(5.0, abs=1e-6) and t2["vr"] > 1.2
    up = 100 * 1.001 ** np.arange(400)
    assert sp.today_stats(up)["pos52"] == pytest.approx(1.0)
    assert sp.today_stats(up[::-1].copy())["pos52"] == pytest.approx(0.0)
    assert sp.today_stats(up[:100]) is None


def test_report_has_today_and_is_json_safe():
    import json
    df = frame(rw(600, seed=21))
    r = sp.report(df)
    json.dumps(r, default=float)
    assert set(r["today"]) == {"z1", "vr", "pos52", "r1"} and set(r["h"]) == {"1", "5", "10"}


def test_residual_z_removes_market_move():
    rng = np.random.default_rng(3)
    n = 400
    rm = rng.normal(0, 0.01, n)
    rs = 1.5 * rm + rng.normal(0, 0.005, n)
    rm[-1] = -0.04          # market crash on the last day
    rs[-1] = 1.5 * rm[-1]   # stock only moves with the market (beta 1.5)
    idx = pd.bdate_range("2023-01-02", periods=n)
    st, mk = pd.Series(100 * np.exp(np.cumsum(rs)), index=idx), pd.Series(100 * np.exp(np.cumsum(rm)), index=idx)
    raw = sp.today_stats(st.to_numpy())["z1"]
    r = sp.residual_z(st, mk)
    assert abs(raw) > 4 and abs(r["zr"]) < 2 and abs(r["beta"] - 1.5) < 0.2
    rs[-1] += 0.05          # now a real stock-specific move too
    st2 = pd.Series(100 * np.exp(np.cumsum(rs)), index=idx)
    assert sp.residual_z(st2, mk)["zr"] > 4
    assert sp.residual_z(st.iloc[:50], mk.iloc[:50]) is None


def test_residual_z_of_market_vs_itself_is_none():
    rng = np.random.default_rng(5)
    mk = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 400))), index=pd.bdate_range("2023-01-02", periods=400))
    assert sp.residual_z(mk, mk) is None


def test_touch_hist_vn_scales_by_each_windows_own_range():
    rng = np.random.default_rng(11)
    n = 800
    vol = np.where(np.arange(n) < 400, 0.004, 0.02)  # calm first half, wild second half
    r = rng.normal(0, 1, n) * vol
    c = 100 * np.exp(np.cumsum(r))
    hi, lo = c * (1 + 1.5 * vol), c * (1 - 1.5 * vol)
    # fixed % barriers sized on today's (wild) range: calm-era windows can never touch them, so history is biased low
    fixed = sp.touch_hist(hi, lo, c, 0.06, 0.03, 10)
    vn = sp.touch_hist_vn(hi, lo, c, 0.06 / 0.03, 0.03 / 0.03, 10)  # 2 ranges up, 1 range down (range ~ 0.03 = 2*1.5*vol)
    assert fixed["p_up_first"] + fixed["p_dn_first"] < 0.9
    assert vn["p_up_first"] + vn["p_dn_first"] > fixed["p_up_first"] + fixed["p_dn_first"]  # calm windows now count as real tests
    assert vn["n"] > 0 and abs(vn["p_up_first"] + vn["p_dn_first"] + vn["p_neither"] - 1) < 1e-9
    assert sp.touch_hist_vn(hi[:20], lo[:20], c[:20], 2, 1, 10) is None
