"""Tests for ci_checks.py: a good site passes, each kind of corruption is caught. Uses the real make_site.encrypt_data."""
import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
PW = "test-password-123"


def spb(p=0.53):
    return {"h": {k: {"p_final": p, "ci": [p - .05, p + .05]} for k in ("1", "5", "10")}}


def summary(sym="AAA", **over):
    d = {"a": {}, "c": {"price": 10.0}, "lean": {"score": 0.1}, "sp": spb()}
    d.update(over)
    return d


def build(tmp_path, monkeypatch, summaries=None, bar=None, calib=None, raw=None):
    site = tmp_path / "site"
    (site / "data" / "s").mkdir(parents=True)
    bar = bar or dt.date.today().isoformat()
    rows = [{"sym": s, "price": 10.0, "chg": 0.5, "score": 0.1} for s in (summaries or {"AAA": summary()})]
    (site / "data" / "index.json").write_text(json.dumps({"updated": "x", "bar": bar, "rows": rows}))
    for s, d in (summaries or {"AAA": summary()}).items():
        (site / "data" / "s" / f"{s}.json").write_text(raw if raw is not None else json.dumps(d))
    (site / "data" / "calib.json").write_text(json.dumps(calib or {"n_pred": 0, "days": 0, "kinds": {}}))
    (site / "data" / "leanlog.json").write_text(json.dumps({"n_pred": 0}))
    monkeypatch.setenv("SITE_DIR", str(site))
    monkeypatch.setenv("APP_PASSWORD", PW)
    sys.modules.pop("make_site", None)
    import make_site
    make_site.encrypt_data()
    return site


def test_good_site_passes(tmp_path, monkeypatch):
    import ci_checks as cc
    site = build(tmp_path, monkeypatch)
    assert cc.check_data(site, PW, min_stocks=1) == []


def test_wrong_password_and_unencrypted_site_fail(tmp_path, monkeypatch):
    import ci_checks as cc
    site = build(tmp_path, monkeypatch)
    assert cc.check_data(site, "nope", min_stocks=1)
    (site / "data" / "key.json").unlink()
    assert cc.check_data(site, PW, min_stocks=1)


@pytest.mark.parametrize("what", ["nan", "missing_sp", "bad_prob", "stale", "few_stocks", "bad_calib"])
def test_corruptions_are_caught(tmp_path, monkeypatch, what):
    import ci_checks as cc
    kw, min_stocks = {}, 1
    if what == "nan":
        kw["raw"] = '{"a":{},"c":{"price":NaN},"lean":{"score":0.1},"sp":{}}'
    if what == "missing_sp":
        kw["summaries"] = {"AAA": {"a": {}, "c": {"price": 10}, "lean": {"score": 0.1}}}
    if what == "bad_prob":
        kw["summaries"] = {"AAA": summary(sp=spb(1.4))}
    if what == "stale":
        kw["bar"] = (dt.date.today() - dt.timedelta(days=30)).isoformat()
    if what == "few_stocks":
        min_stocks = 100
    if what == "bad_calib":
        kw["calib"] = {"n_pred": 5, "days": 1, "kinds": {"up": {"1": {"said": 3.0, "was": 0.5, "skill_vs_uni": 0.0, "n": 5}}}}
    site = build(tmp_path, monkeypatch, **kw)
    assert cc.check_data(site, PW, min_stocks=min_stocks), what


def repo(tmp_path):
    r = tmp_path / "repo"
    (r / "probchart" / "live_log").mkdir(parents=True)
    f = r / "probchart" / "live_log" / "a.csv"
    f.write_bytes(b"date,sym\n2026-01-02,A\n")
    for c in (["init", "-q", "-b", "main"], ["config", "user.email", "t@t"], ["config", "user.name", "t"], ["config", "core.autocrlf", "false"],
              ["add", "-A"], ["commit", "-qm", "x"]):
        subprocess.run(["git", "-C", str(r), *c], check=True)
    return r, f


def test_append_only(tmp_path):
    import ci_checks as cc
    r, f = repo(tmp_path)
    assert cc.check_append_only(r) == []
    f.write_bytes(f.read_bytes() + b"2026-01-05,A\n")  # growing is fine
    assert cc.check_append_only(r) == []
    f.write_bytes(b"date,sym\n2026-01-02,B\n2026-01-05,A\n")  # editing an old row is not
    assert any("changed" in e for e in cc.check_append_only(r))
    f.unlink()  # neither is deleting
    assert any("removed" in e for e in cc.check_append_only(r))
