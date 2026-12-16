# probchart (phone app)

A personal stock dashboard: a "by the book" buy/sell lean, technical and fundamental analysis, volume profile, and a live record of how the lean actually performs.
Paper only, not investment advice.

- `probchart/export_static.py` runs on GitHub Actions (see `.github/workflows/nightly.yml`), computes every stock and writes JSON.
- `probchart/make_site.py` builds the installable page, which is published on the `gh-pages` branch (GitHub Pages).
- `probchart/live_log/` is the append-only live record (lean score each evening, outcome after 1/5/10 trading days).

Secrets needed in the repository settings: `ALPACA_API_KEY_ID`, `ALPACA_SECRET_KEY`.
