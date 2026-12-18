"""Known-answer tests for calib_live.py. Run: python -m pytest probchart/test_calib_live.py -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import calib_live as cl  # noqa: E402


def fake_sp(p=0.55, pt=0.30):
    h = {str(k): {"p_final": p, "touch_params": {"up": 0.04, "dn": 0.02, "N": 10}} for k in (1, 5, 10)}
    h["1"]["touch_hist"] = {"p_up_first": pt}
    return {"h": h}


def test_make_records():
    r = cl.make_records("2026-01-02", "AAA", fake_sp())
    kinds = [(x["kind"], x["h"]) for x in r]
    assert kinds == [("up", 1), ("up", 5), ("up", 10), ("touch", 10)]
    assert r[3]["p"] == 0.30 and r[3]["up"] == 0.04 and r[3]["dn"] == 0.02
    assert cl.make_records("2026-01-02", "AAA", {"error": "x"}) == []
    sp = fake_sp(); sp["h"]["5"] = {"error": "no data"}
    assert [x["h"] for x in cl.make_records("d", "A", sp) if x["kind"] == "up"] == [1, 10]


def test_append_new_is_idempotent_and_append_only(tmp_path):
    f = tmp_path / "p.csv"
    rows = cl.make_records("2026-01-02", "AAA", fake_sp())
    assert cl.append_new(f, rows) == 4
    assert cl.append_new(f, rows) == 0  # same day again: nothing added
    more = cl.make_records("2026-01-05", "AAA", fake_sp(0.6))
    assert cl.append_new(f, rows + more) == 4
    df = pd.read_csv(f)
    assert len(df) == 8 and list(df.columns) == cl.PRED_COLS
    assert df[df.date == "2026-01-02"].p.tolist()[:3] == [0.55] * 3  # old rows untouched


def test_touch_outcome():
    H = [100, 100, 105, 100]
    L = [100, 100, 100, 100]
    assert cl.touch_outcome(H, L, 100, 0.04, 0.02) == 1
    L2 = [100, 97, 100, 100]
    assert cl.touch_outcome(H, L2, 100, 0.04, 0.02) == 0  # stop first
    L3 = [100, 100, 97, 100]
    assert cl.touch_outcome(H, L3, 100, 0.04, 0.02) == 0  # same bar -> stop first
    assert cl.touch_outcome([100] * 4, [100] * 4, 100, 0.04, 0.02) == 0  # neither


def frame():
    idx = pd.bdate_range("2026-01-01", periods=30)
    c = np.linspace(100, 130, 30)
    return pd.DataFrame({"Close": c, "High": c * 1.01, "Low": c * 0.99}, index=idx)


def test_resolve_only_matured_and_no_duplicates():
    d = frame()
    t0 = d.index[0].strftime("%Y-%m-%d")
    t_late = d.index[28].strftime("%Y-%m-%d")
    preds = pd.DataFrame([
        {"date": t0, "sym": "A", "kind": "up", "h": 5, "p": .5, "up": np.nan, "dn": np.nan},
        {"date": t_late, "sym": "A", "kind": "up", "h": 5, "p": .5, "up": np.nan, "dn": np.nan},  # not matured
        {"date": t0, "sym": "A", "kind": "touch", "h": 10, "p": .3, "up": 0.05, "dn": 0.02},
        {"date": t0, "sym": "ZZZ", "kind": "up", "h": 1, "p": .5, "up": np.nan, "dn": np.nan},  # no data for symbol
    ])
    get = lambda s: d if s == "A" else (_ for _ in ()).throw(KeyError(s))
    out = cl.resolve(preds, None, get)
    assert [(x["kind"], x["h"], x["y"]) for x in out] == [("up", 5, 1), ("touch", 10, 1)]
    # rising 1%/bar path with +1% high margin: target +5% is reached before any -2% low -> 1
    again = cl.resolve(preds, pd.DataFrame(out), get)
    assert again == []


def synth(n_days=60, n_stocks=60, informative=True, seed=0):
    rng = np.random.default_rng(seed)
    P, O = [], []
    for k in range(n_days):
        for s in range(n_stocks):
            truth = rng.random() < 0.5
            p = (0.8 if truth else 0.2) if informative else rng.uniform(0.3, 0.7)
            P.append({"date": f"2026-{1 + k // 28:02d}-{1 + k % 28:02d}", "sym": f"S{s}", "kind": "up", "h": 1, "p": p, "up": np.nan, "dn": np.nan})
            O.append({"date": P[-1]["date"], "sym": f"S{s}", "kind": "up", "h": 1, "y": int(truth)})
    return pd.DataFrame(P), pd.DataFrame(O)


def test_report_detects_real_information_and_noise():
    P, O = synth(informative=True)
    r = cl.report(P, O)["kinds"]["up"]["1"]
    assert r["skill_vs_uni"] > 0.5 and r["spread"] > 0.9 and r["enough"] and r["spread_t"] >= 2
    P, O = synth(informative=False, seed=3)
    r = cl.report(P, O)["kinds"]["up"]["1"]
    assert r["skill_vs_uni"] < 0.0 or abs(r["skill_vs_uni"]) < 0.02  # noise forecasts do not beat "no information"
    assert abs(r["spread"]) < 0.1 and r["said"] == pytest.approx(0.5, abs=0.02)


def test_report_brier_known_value_and_too_early():
    P = pd.DataFrame([{"date": "2026-01-02", "sym": "A", "kind": "up", "h": 1, "p": 0.8, "up": np.nan, "dn": np.nan}])
    O = pd.DataFrame([{"date": "2026-01-02", "sym": "A", "kind": "up", "h": 1, "y": 0}])
    r = cl.report(P, O)["kinds"]["up"]["1"]
    assert r["brier"] == pytest.approx(0.64) and r["enough"] is False
    assert cl.report(None, None)["n_pred"] == 0
    assert cl.report(P, None)["kinds"] == {}


def test_long_horizon_needs_enough_independent_dates():
    P, O = synth(informative=True)  # 60 days
    P10, O10 = P.assign(h=10), O.assign(h=10)  # h=10 outcomes overlap: 60 days = only 6 independent points
    r = cl.report(P10, O10)["kinds"]["up"]["10"]
    assert r["days"] == 60 and r["spread_n"] == 6 and r["enough"] is False
    assert cl.report(P, O)["kinds"]["up"]["1"]["enough"] is True


def test_resolve_ignores_unfinished_bar():
    d = frame()
    t0 = d.index[10].strftime("%Y-%m-%d")
    preds = pd.DataFrame([{"date": t0, "sym": "A", "kind": "up", "h": 1, "p": .5, "up": np.nan, "dn": np.nan}])
    get = lambda s: d
    assert cl.resolve(preds, None, get, last_complete=d.index[10]) == []  # bar t+1 not finished: not resolved
    assert len(cl.resolve(preds, None, get, last_complete=d.index[11])) == 1
    assert len(cl.resolve(preds, None, get)) == 1  # old behaviour when the caller gives no cut-off


def test_void_and_correction():
    d = frame()
    t0 = d.index[10].strftime("%Y-%m-%d")
    preds = pd.DataFrame([{"date": t0, "sym": "A", "kind": "up", "h": 1, "p": .5, "up": np.nan, "dn": np.nan}])
    wrong = pd.DataFrame([{"date": t0, "sym": "A", "kind": "up", "h": 1, "y": 0}])
    void = {(t0, "up", "1")}
    assert len(cl.effective_outcomes(wrong, void)) == 0  # voided and no correction yet: ignored
    assert len(cl.effective_outcomes(wrong, set())) == 1  # not voided: kept
    fix = cl.resolve(preds, wrong, lambda s: d, void=void)  # voided key is resolved again
    assert len(fix) == 1 and fix[0]["y"] == 1
    both = pd.concat([wrong, pd.DataFrame(fix)])
    e = cl.effective_outcomes(both, void)
    assert len(e) == 1 and int(e["y"].iloc[0]) == 1  # last row wins once the correction exists
    assert cl.resolve(preds, both, lambda s: d, void=void) == []  # and it is not resolved a third time
    assert cl.report(preds, wrong, void)["kinds"] == {}


def test_append_rows_allows_correction(tmp_path):
    f = tmp_path / "o.csv"
    r = {"date": "2026-01-02", "sym": "A", "kind": "up", "h": 1, "y": 0}
    assert cl.append_rows(f, [r]) == 1 and cl.append_rows(f, [dict(r, y=1)]) == 1
    assert len(pd.read_csv(f)) == 2


def test_load_void(tmp_path):
    f = tmp_path / "v.csv"
    assert cl.load_void(f) == set()
    f.write_text("date,kind,h,reason\n2026-12-16,up,1,unfinished bar\n")
    assert cl.load_void(f) == {("2026-12-16", "up", "1")}


def test_pool_variant_shrinks_toward_pool_and_resolves_like_up():
    rows = [{"date": "2026-01-02", "sym": f"S{i}", "kind": "up", "h": 5, "p": 0.40 + 0.01 * i, "up": "", "dn": "", "n_eff": 10.0} for i in range(40)]
    extra = cl.add_pool_variant(rows)
    assert len(extra) == 40 and all(r["kind"] == "uppool" for r in extra)
    pm = np.mean([r["p"] for r in rows])
    for a, b in zip(rows, extra):
        assert min(a["p"], pm) - 1e-3 <= b["p"] <= max(a["p"], pm) + 1e-3  # between own rate and pool
        assert abs(b["p"] - (a["p"] * 10 + 30 * pm) / 40) < 1e-3
    assert cl.add_pool_variant(rows[:10]) == []  # too few stocks for a pool
    d = frame()
    t0 = d.index[10].strftime("%Y-%m-%d")
    pr = pd.DataFrame([{"date": t0, "sym": "A", "kind": "uppool", "h": 1, "p": .5, "up": np.nan, "dn": np.nan}])
    assert cl.resolve(pr, None, lambda s: d)[0]["y"] == 1


def test_make_records_logs_touch_vn_twin():
    x1 = {"p_final": 0.55, "base": {"n_eff": 20.0}, "touch_hist": {"p_up_first": 0.3}, "touch_vn": {"p_up_first": 0.34},
          "touch_params": {"up": 0.04, "dn": 0.02, "N": 10}}
    rows = cl.make_records("2026-01-02", "A", {"h": {"1": x1}})
    kinds = {r["kind"]: r["p"] for r in rows}
    assert kinds["touch"] == 0.3 and kinds["touch_vn"] == 0.34
    assert all(r["up"] == 0.04 for r in rows if r["kind"].startswith("touch"))
