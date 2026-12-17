"""Pre-publish checks, run by the nightly workflow. Fail loudly instead of publishing a broken or tampered site.
  python probchart/ci_checks.py data   <site_dir>      decrypt every data file with APP_PASSWORD and validate it
  python probchart/ci_checks.py append <repo_root>     live_log/*.csv may only GROW (old bytes unchanged, no file removed)
Exit code 1 and a list of problems if anything is wrong."""
import base64
import datetime as dt
import gzip
import json
import math
import os
import subprocess
import sys
from pathlib import Path


def _no_constants(x):
    raise ValueError(f"non-finite number in JSON: {x}")


def parse(txt):
    return json.loads(txt, parse_constant=_no_constants)


def make_reader(site_dir, password):
    """read(rel_json_path) -> parsed JSON from data/<rel>.bin (same format as make_site.encrypt_data)."""
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    d = Path(site_dir) / "data"
    k = json.loads((d / "key.json").read_text())
    key = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=base64.b64decode(k["salt"]), iterations=int(k["iter"])).derive(password.encode())
    aes = AESGCM(key)

    def read(rel):
        b = (d / Path(rel).with_suffix(".bin")).read_bytes()
        return parse(gzip.decompress(aes.decrypt(b[:12], b[12:], None)).decode("utf-8"))
    return read


def _num(x, lo=-math.inf, hi=math.inf):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and lo <= x <= hi


def check_data(site_dir, password, min_stocks=100, today=None, max_age_days=6):
    errs = []
    try:
        read = make_reader(site_dir, password)
        idx = read("index.json")
    except Exception as e:
        return [f"cannot decrypt/parse index.json ({type(e).__name__}: {e}): wrong password, unencrypted site, or broken export"]
    rows = idx.get("rows")
    if not isinstance(rows, list) or len(rows) < min_stocks:
        errs.append(f"index.json has {0 if not isinstance(rows, list) else len(rows)} stocks, expected >= {min_stocks}")
        rows = rows if isinstance(rows, list) else []
    try:
        bar = dt.date.fromisoformat(str(idx.get("bar")))
        age = ((today or dt.date.today()) - bar).days
        if age > max_age_days:
            errs.append(f"latest price bar {bar} is {age} days old (limit {max_age_days})")
    except ValueError:
        errs.append(f"index.json bar date invalid: {idx.get('bar')!r}")
    sp_bad = 0
    for r in rows:
        if not (isinstance(r.get("sym"), str) and _num(r.get("price"), 0.0001) and _num(r.get("chg")) and _num(r.get("score"), -1, 1)):
            errs.append(f"index row malformed: {r.get('sym')}")
            continue
        try:
            d = read(f"s/{r['sym']}.json")
        except Exception as e:
            errs.append(f"{r['sym']}: summary unreadable ({type(e).__name__}: {e})")
            continue
        miss = [k for k in ("a", "c", "lean", "sp") if k not in d]
        if miss:
            errs.append(f"{r['sym']}: summary missing {miss}")
            continue
        if not _num((d["c"] or {}).get("price"), 0.0001) or not _num((d["lean"] or {}).get("score"), -1, 1):
            errs.append(f"{r['sym']}: price or lean score invalid")
        hs = (d["sp"] or {}).get("h")
        ok = isinstance(hs, dict) and all(
            k in hs and "error" not in hs[k] and _num(hs[k].get("p_final"), 0, 1) and len(hs[k].get("ci") or []) == 2
            and hs[k]["ci"][0] <= hs[k]["p_final"] <= hs[k]["ci"][1] for k in ("1", "5", "10"))
        sp_bad += not ok
    if rows and sp_bad > len(rows) // 20:  # a few new listings may lack 260 days of history
        errs.append(f"{sp_bad}/{len(rows)} stocks have no valid probability block (stock_prob)")
    for name in ("calib.json", "leanlog.json"):
        try:
            c = read(name)
        except Exception as e:
            errs.append(f"{name} unreadable ({type(e).__name__}: {e})")
            continue
        if name == "calib.json":
            if not isinstance(c.get("kinds"), dict) or not _num(c.get("n_pred"), 0):
                errs.append("calib.json malformed")
                continue
            for kind, hh in c["kinds"].items():
                for h, x in hh.items():
                    if not (_num(x.get("said"), 0, 1) and _num(x.get("was"), 0, 1) and _num(x.get("skill_vs_uni"), -50, 1) and _num(x.get("n"), 1)):
                        errs.append(f"calib.json {kind}/{h} out of range")
    return errs


def check_append_only(repo_root, subdir="probchart/live_log"):
    """Every file under subdir at HEAD must still exist and start with exactly its old bytes."""
    root = Path(repo_root)

    def git(*a):
        return subprocess.run(["git", "-C", str(root), *a], capture_output=True)
    ls = git("ls-tree", "-r", "--name-only", "HEAD", subdir)
    if ls.returncode != 0:
        return []  # no HEAD yet (first commit): nothing to compare
    errs = []
    for name in ls.stdout.decode("utf-8").split("\n"):
        if not name.strip() or name.endswith(".keep"):
            continue
        old = git("show", f"HEAD:{name}").stdout
        f = root / name
        if not f.exists():
            errs.append(f"{name}: file was removed (live record must never shrink)")
        elif not f.read_bytes().startswith(old):
            errs.append(f"{name}: existing rows were changed (live record is append-only)")
    return errs


if __name__ == "__main__":
    mode, arg = sys.argv[1], sys.argv[2]
    problems = check_data(arg, os.environ["APP_PASSWORD"].strip()) if mode == "data" else check_append_only(arg)
    for p in problems:
        print("FAIL:", p)
    print("OK" if not problems else f"{len(problems)} problem(s)")
    sys.exit(1 if problems else 0)
