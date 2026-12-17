"""Render check: open the BUILT, encrypted site in a headless browser, log in with APP_PASSWORD and visit the main tabs.
Fails (exit 1) on any uncaught JS error or when a tab does not show its main section.
  python probchart/ci_render.py <site_dir>        (env: APP_PASSWORD; optional CI_BROWSER_CHANNEL=msedge for a local browser)"""
import functools
import http.server
import json
import os
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import ci_checks  # noqa: E402

TABS = [("sum", "סיכוי לעלייה לפי ההיסטוריה"), ("list", "כל המניות לפי הציון"), ("live", "לוח כיול")]


def main(site, pw):
    from playwright.sync_api import sync_playwright
    sym = ci_checks.make_reader(site, pw)("index.json")["rows"][0]["sym"]
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a, **k):
            pass
    handler = functools.partial(Quiet, directory=str(site))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/index.html"
    problems, js_errors = [], []
    with sync_playwright() as p:
        b = p.chromium.launch(channel=os.getenv("CI_BROWSER_CHANNEL") or None)
        ctx = b.new_context(viewport={"width": 390, "height": 844})
        ctx.add_init_script("try{localStorage.pcpw=%s;localStorage.sym=%s;localStorage.pcinst=1}catch(e){}" % (json.dumps(pw), json.dumps(sym)))
        page = ctx.new_page()
        page.on("pageerror", lambda e: js_errors.append(f"pageerror: {e}"))
        page.on("console", lambda m: m.type == "error" and "Failed to load resource" not in m.text and js_errors.append(f"console: {m.text}"))
        for tab, needle in TABS:
            page.goto(url)
            page.evaluate("t=>{localStorage.tab=t}", tab)
            page.reload()
            try:
                page.wait_for_function("document.getElementById('app') && document.getElementById('app').innerText.length > 200", timeout=60000)
                page.wait_for_timeout(1500)
            except Exception:
                problems.append(f"tab {tab}: nothing rendered within 60s")
                continue
            txt = page.evaluate("document.getElementById('app').textContent")  # textContent: collapsed mobile sections still count
            if needle not in txt:
                problems.append(f"tab {tab}: expected section {needle!r} is missing (page shows: {txt[:120]!r})")
        b.close()
    problems += js_errors
    srv.shutdown()
    return problems


if __name__ == "__main__":
    probs = main(sys.argv[1], os.environ["APP_PASSWORD"].strip())
    for x in probs:
        print("FAIL:", x)
    print("OK" if not probs else f"{len(probs)} problem(s)")
    sys.exit(1 if probs else 0)
