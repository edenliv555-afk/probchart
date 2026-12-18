"""Checks the trade-plan maths in the page's JavaScript (planCalc, histTP) on synthetic prices, by running them in node.
Run: python -m pytest -q test_page_calc.py   (skipped when node is not installed)"""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node not installed")


def _page():
    src = (HERE / "app.py").read_text(encoding="utf-8")
    i = src.index('PAGE = r"""') if 'PAGE = r"""' in src else src.index("PAGE = ")
    return src[i:]


def _fn(page, name):
    """Source of `function name(...){...}` with brace matching (quotes skipped; template braces are balanced)."""
    i = page.index(f"function {name}(")
    j = page.index("{", i)
    depth, k, q = 0, j, None
    while True:
        ch = page[k]
        if q:
            if ch == "\\":
                k += 2
                continue
            if ch == q:
                q = None
        elif ch == "/" and page[k + 1] == "/":  # a // comment may contain apostrophes
            k = page.index("\n", k)
            continue
        elif ch in "'\"":
            q = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return page[i:k + 1]
        k += 1


HELPERS = r"""const f=(x,d=1)=>x==null?'--':Number(x).toFixed(d);
const sg=x=>x>0?'+':'';
const N=s=>String(s).replace(/([+\-−]?\$?\d[\d,]*\.?\d*%?)/g,'<bdi dir="ltr">$1</bdi>');
"""


def run_js(expr):
    page = _page()
    code = HELPERS + _fn(page, "histTP") + "\n" + _fn(page, "planCalc") + f"\nconsole.log(JSON.stringify({expr}));"
    out = subprocess.run([NODE], input=code, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def bars(closes, wick=0.0):
    return {"c": closes, "h": [x * (1 + wick) for x in closes], "l": [x * (1 - wick) for x in closes]}


def test_hist_long_uptrend_hits_target():
    c = bars([100 * 1.01 ** i for i in range(300)])
    r = run_js(f"histTP({json.dumps(c)},1,0.05,0.02,20)")
    assert r["p"] == 1 and r["pl"] == 0
    assert abs(r["ev"] - 0.4) < 1e-9  # every trade wins tp/sp = 0.4R


def test_hist_short_mirror():
    c = bars([100 * 0.99 ** i for i in range(300)])
    r = run_js(f"histTP({json.dumps(c)},-1,0.05,0.02,20)")
    assert r["p"] == 1 and abs(r["ev"] - 0.4) < 1e-9


def test_hist_long_in_downtrend_loses():
    c = bars([100 * 0.99 ** i for i in range(300)])
    r = run_js(f"histTP({json.dumps(c)},1,0.02,0.05,20)")
    assert r["pl"] == 1 and abs(r["ev"] + 1) < 1e-9


def test_same_day_both_touched_counts_as_stop():
    closes = [100.0] * 300
    c = {"c": closes, "h": [103.0] * 300, "l": [97.0] * 300}  # every day touches both +2% and -2%
    r = run_js(f"histTP({json.dumps(c)},1,0.02,0.02,20)")
    assert r["pl"] == 1 and r["p"] == 0


def test_flat_resolves_at_horizon_close():
    c = bars([100.0] * 300)
    r = run_js(f"histTP({json.dumps(c)},1,0.05,0.05,20)")
    assert r["pn"] == 1 and abs(r["ev"]) < 1e-12


def test_too_short_history_returns_null():
    c = bars([100.0] * 50)
    assert run_js(f"histTP({json.dumps(c)},1,0.05,0.05,20)") is None


def _card(score, price=100.0, atr_pct=2.0, levels=None):
    closes = [price] * 300
    return {"price": price, "stats": {"atr": atr_pct, "lo52": 70.0, "hi52": 130.0}, "lean": {"score": score},
            "levels": levels or {}, "vol60": {}, "sma50": [None, 96.0], "sma200": [90.0], **bars(closes, 0.001)}


def test_plan_long_geometry():
    c = _card(0.5, levels={"sup20": 97.0, "res20": 106.0})
    q = run_js(f"planCalc({json.dumps(c)})")
    assert q["dir"] == 1
    assert q["stop"] < q["P"] < q["t1"] <= q["t2"]
    assert abs(q["stop"] - (97.0 - 1.0)) < 1e-9  # nearest level below P-0.5ATR is sup20 97, minus 0.5 ATR (1.0)
    assert abs(q["t1"] - 106.0) < 1e-9
    assert abs(q["rr"] - 6.0 / 4.0) < 1e-9
    assert abs(q["be"] - 1 / (1 + q["rr"])) < 1e-12


def test_plan_short_geometry():
    c = _card(-0.5, levels={"sup20": 94.0, "res20": 104.0})
    q = run_js(f"planCalc({json.dumps(c)})")
    assert q["dir"] == -1
    assert q["t1"] < q["P"] < q["stop"]
    assert abs(q["stop"] - (104.0 + 1.0)) < 1e-9
    assert abs(q["t1"] - 96.0) < 1e-9  # SMA50 96 is the first obstacle below


def test_plan_stop_floor_and_cap():
    near = run_js(f"planCalc({json.dumps(_card(0.5, levels={'sup20': 98.99}))})")  # closest allowed level -> stop just over 1 ATR away
    assert near["rk"] >= 2.0 - 1e-9  # never closer than 1 ATR (2% of 100)
    none = _card(0.5)
    none["sma50"], none["sma200"], none["stats"]["lo52"] = [None], [None], None
    q0 = run_js(f"planCalc({json.dumps(none)})")
    assert abs(q0["rk"] - 4.0) < 1e-9  # no level at all -> 2 ATR
    far = _card(0.5)
    far["sma50"], far["sma200"], far["stats"]["lo52"] = [None], [None], 50.0
    q = run_js(f"planCalc({json.dumps(far)})")
    assert abs(q["rk"] - 5.0) < 1e-9  # level 25 ATR away -> capped at 2.5 ATR


def test_better_entry_gives_one_to_two():
    c = _card(0.5, levels={"sup20": 97.0, "res20": 101.5})
    q = run_js(f"planCalc({json.dumps(c)})")
    assert q["rr"] < 1.2
    assert abs((q["t1"] - q["E"]) / (q["E"] - q["stop"]) - 2.0) < 1e-9


def test_neutral_has_no_trade():
    q = run_js(f"planCalc({json.dumps(_card(0.1))})")
    assert q["dir"] == 0 and "stop" not in q


def test_needs_ten_independent_windows():
    c = bars([100.0] * 200)  # 180 windows of 20 days = 9 independent -> not enough
    assert run_js(f"histTP({json.dumps(c)},1,0.05,0.05,20)") is None


def test_gap_through_stop_fills_at_open():
    n = 300
    closes = [100.0] * n
    c = {"c": closes, "h": [100.5] * n, "l": [99.5] * n, "o": [100.0] * n}
    for k in range(25, n, 25):  # every 25th day opens -10% (gap far through a 2% stop)
        c["o"][k], c["l"][k], c["h"][k] = 90.0, 89.0, 90.5
    r = run_js(f"histTP({json.dumps(c)},1,0.02,0.02,20)")
    assert r["ev"] < -1.5  # losses are ~-5R at the open, not -1R


def test_history_check_uses_full_history_not_chart_range():
    full = bars([100 * 1.01 ** i for i in range(300)])
    short = {k: v[-60:] for k, v in full.items()}
    short["hx"] = full
    a = run_js(f"histTP({json.dumps(full)},1,0.05,0.02,20)")
    b = run_js(f"histTP({json.dumps(short)},1,0.05,0.02,20)")
    assert a == b


def test_short_target_never_below_zero():
    c = _card(-0.5, price=4.0, atr_pct=14.0, levels={"res20": 5.35})
    c["sma50"], c["sma200"], c["stats"]["lo52"], c["stats"]["hi52"] = [None], [None], None, 6.0
    q = run_js(f"planCalc({json.dumps(c)})")
    assert q["t1"] > 0 and q["t2"] > 0 and q["t2"] <= q["t1"] < q["P"] < q["stop"]


def test_no_plan_without_volatility():
    q = run_js(f"planCalc({json.dumps(_card(0.6, atr_pct=0))})")
    assert q["dir"] == 0 and "rr" not in q  # neutral branch: no stop/target/size from a zero risk


def test_long_stop_never_below_five_percent_of_price():
    q = run_js(f"planCalc({json.dumps(_card(0.6, price=1.0, atr_pct=60.0))})")
    assert q["dir"] == 1 and q["stop"] >= 0.05 - 1e-12 and abs(q["rk"] - (1.0 - q["stop"])) < 1e-12


def test_short_targets_from_levels_floored():
    c = _card(-0.6, price=4.0, atr_pct=14.0, levels={"res20": 5.35})
    c["stats"]["lo52"] = 0.10
    q = run_js(f"planCalc({json.dumps(c)})")
    assert q["dir"] == -1 and q["t1"] >= 0.2 - 1e-12 and q["t2"] >= 0.2 - 1e-12 and q["t2"] <= q["t1"] + 1e-12


def test_page_formatter_has_no_negative_zero():
    page = _page()
    i = page.index("f=(x,d=1)=>")
    j = page.index("};", i) + 2
    code = "const " + page[i:j] + "\nconsole.log(JSON.stringify([f(-0.04),f(-0.04,2),f(-0.4),f(0.04),f(null)]))"
    out = subprocess.run([NODE], input=code, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert json.loads(out.stdout) == ["0.0", "-0.04", "-0.4", "0.0", "--"]


def test_clip_treats_missing_as_no_information():
    import math
    import app
    assert app._cl(float("nan"), 3) == 0.0 and app._cl(None, 3) == 0.0
    assert app._cl(6, 3) == 1.0 and app._cl(-1.5, 3) == -0.5 and not math.isnan(app._cl(0.0, 3))
