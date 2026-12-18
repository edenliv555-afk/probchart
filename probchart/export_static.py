"""Nightly static export for the phone app (runs on GitHub Actions, CLOUD=1).
Writes site/data/: one summary JSON per stock, index.json (all stocks ranked by lean score), leanlog.json.
Appends the day's lean scores to live_log/lean_predictions.csv (append-only) and resolves matured outcomes."""
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import app as A  # noqa: E402
import calib_live as CL  # noqa: E402


def _clean(o):
    """NaN/inf -> None, recursively (json.dumps would write bare NaN, which JSON.parse in the browser rejects)."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.floating):
        return _clean(float(o))
    return o


def _dumps(o, **kw):
    return json.dumps(_clean(o), ensure_ascii=False, default=A._jdef, allow_nan=False, **kw)

EXTRA = ["SPY", "QQQ", "IWM", "DIA"]
WATCH = HERE / "watchlist.txt"  # one symbol per line: extra stocks to compute for the app (edit on github.com)
if WATCH.exists():
    EXTRA += [w.strip().upper() for w in WATCH.read_text(encoding="utf-8").splitlines()
              if w.strip() and not w.strip().startswith("#") and w.strip().upper() not in EXTRA][:60]
OUT = Path(os.getenv("SITE_DIR", str(HERE.parent / "site"))) / "data"


def unlock_simfin():
    """Licensed data sits encrypted in the public repo (SimFin extract, sector map); decrypt with the Alpaca secret."""
    if not os.getenv("ALPACA_SECRET_KEY"):
        return
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    for enc in [HERE.parent / "data_cache" / "simfin_extract" / "us-income-annual.csv.enc", HERE / "sectors.json.enc"]:
        out = enc.with_suffix("")
        if out.exists() or not enc.exists():
            continue
        b = enc.read_bytes()
        key = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=b[:16], iterations=210000).derive(os.environ["ALPACA_SECRET_KEY"].encode())
        try:
            out.write_bytes(AESGCM(key).decrypt(b[16:28], b[28:], None))
        except Exception:
            raise SystemExit(f"ALPACA_SECRET_KEY in the repo secrets is not the key these files were locked with "
                             f"(length {len(os.environ['ALPACA_SECRET_KEY'])}, expected 44). Paste it again exactly.")


def main():
    t_start = datetime.now(A.NY)  # decisions about 'is the session over' use the START of the run: bars are downloaded after this moment
    t0 = time.time()
    for k in ("ALPACA_API_KEY_ID", "ALPACA_SECRET_KEY", "APP_PASSWORD"):  # pasted secrets often carry a stray space or newline
        if os.getenv(k):
            os.environ[k] = os.environ[k].strip().strip('"').strip("'")
    unlock_simfin()
    print("building models...", flush=True)
    A.build()
    print(f"models ready {time.time() - t0:.0f}s, computing {len(A._state.get('universe_syms', []))} stocks", flush=True)
    syms = list(dict.fromkeys(list(A._state.get("universe_syms", [])) + EXTRA))
    (OUT / "s").mkdir(parents=True, exist_ok=True)
    spy_last = A.get_hist("SPY").index[-1].strftime("%Y-%m-%d")
    rows, recs, crecs = [], [], []
    now = datetime.now(A.NY)
    def one(s):
        try:
            return s, A.summary(s, 1095, news_pages=2)
        except Exception as e:
            print(f"{s}: {e}", flush=True)
            return s, None

    with ThreadPoolExecutor(3) as ex:
        results = list(ex.map(one, syms))
    for i, (s, r) in enumerate(results):
        if r is None:
            continue
        (OUT / "s" / f"{s}.json").write_text(_dumps(r, separators=(",", ":")), encoding="utf-8")
        L, c = r["lean"], r["c"]
        rows.append({"sym": s, "price": c["price"], "chg": c["chg"], "score": L["score"], "line": L["line"],
                     "earn": bool(L["earn_soon"]), "sector": (c.get("sect") or {}).get("sector"),
                     "spark": [round(float(x), 2) for x in (c.get("c") or [])[-40:]],
                     **{k: round(v, 3) for k, v in ((r.get("sp") or {}).get("today") or {}).items() if k in ("z1", "zr", "beta", "vr", "pos52")}})
        if s not in EXTRA and c.get("dates", [""])[-1] == spy_last:
            recs.append({"date": spy_last, "logged_at": now.strftime("%Y-%m-%d %H:%M"), "sym": s, "price": c["price"],
                         "score": L["score"], "line": L["line"], "earn_soon": int(L["earn_soon"]),
                         "sig": json.dumps({x["n"]: x["s"] for x in L["sig"]}, ensure_ascii=False)})
        if s not in EXTRA and c.get("dates", [""])[-1] == spy_last:
            crecs += CL.make_records(spy_last, s, r.get("sp"))
        if i % 20 == 0:
            print(f"{i}/{len(syms)} {time.time() - t0:.0f}s", flush=True)
    # live record: log once per trading day, only after the close (16:20 ET)
    f = A.LIVE_DIR / "lean_predictions.csv"
    after_close = t_start.weekday() < 5 and t_start.hour * 60 + t_start.minute >= 16 * 60 + 20 and spy_last == t_start.strftime("%Y-%m-%d")
    logged = f.exists() and spy_last in set(A.pd.read_csv(f, usecols=["date"])["date"].astype(str))
    if recs and after_close and not logged:
        A.LIVE_DIR.mkdir(exist_ok=True)
        A.pd.DataFrame(recs).to_csv(f, mode="a", header=not f.exists(), index=False)
        print(f"logged {len(recs)} lean scores for {spy_last}")
    A.lean_resolve()
    # calibration record for stock_prob: forecasts are logged only after the close, outcomes resolved from real later prices
    pf, of = A.LIVE_DIR / "calib_predictions.csv", A.LIVE_DIR / "calib_outcomes.csv"
    rd = lambda p_: A.pd.read_csv(p_, dtype={"date": str, "sym": str}) if p_.exists() else None
    crecs += CL.add_pool_variant(crecs)
    if crecs and after_close:
        A.LIVE_DIR.mkdir(exist_ok=True)
        print(f"calib: logged {CL.append_new(pf, crecs)} forecasts for {spy_last}")
    preds = rd(pf)
    void = CL.load_void(A.LIVE_DIR / "calib_outcomes_void.csv")
    # only finished daily bars may resolve a forecast: before 16:30 ET on a weekday the last bar is still today's open session
    lc = A.pd.Timestamp(t_start.date()) if (t_start.weekday() >= 5 or t_start.hour * 60 + t_start.minute >= 16 * 60 + 30) else A.pd.Timestamp(t_start.date()) - A.pd.Timedelta(days=1)
    if preds is not None:
        print(f"calib: resolved {CL.append_rows(of, CL.resolve(preds, rd(of), lambda s_: A.get_hist(s_), last_complete=lc, void=void))} outcomes")
    (OUT / "calib.json").write_text(_dumps(CL.report(preds, rd(of), void)), encoding="utf-8")
    (OUT / "leanlog.json").write_text(_dumps(A.lean_report()), encoding="utf-8")
    rows.sort(key=lambda x: -x["score"])
    meta = {"updated": now.strftime("%Y-%m-%d %H:%M ET"), "bar": spy_last, "rows": rows}
    (OUT / "index.json").write_text(_dumps(meta), encoding="utf-8")
    print(f"done: {len(rows)} stocks in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
