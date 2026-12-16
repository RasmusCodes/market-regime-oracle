"""SQL over the lab's outputs with DuckDB (optional: ``pip install "regime-oracle[sql]"``).

Every table is a view over a file that already exists: the committed exports and live ledger, and, when they are
present, the local-only portfolio returns and data panels. Nothing is copied and no database file is written.

    regime-oracle sql --list
    regime-oracle sql "SELECT as_of, spec_id, stress FROM ledger ORDER BY as_of DESC, spec_id LIMIT 8"

or from Python::

    from regime_oracle.sql import connect
    con = connect()
    con.sql("SELECT kind, count(*) FROM regime_history GROUP BY kind").df()

The panels (``panel_daily``, ``panel_french``, ``panel_daily_live``) hold vendor prices and stay on your machine:
they are read from data/, which is never committed, and nothing here writes them anywhere. The ledger keeps each
reading's probabilities as one ';'-separated string: ``CAST(string_split(probabilities, ';') AS DOUBLE[])``.
"""
from __future__ import annotations

from pathlib import Path

from .data.store import project_root

# committed CSV exports that are one table each
_EXPORTS = ["experiments", "crisis_timing", "portfolio_summary", "model_selection", "volatility_forecast_losses"]


def _lit(p: Path) -> str:
    return "'" + p.as_posix().replace("'", "''") + "'"


def _files(paths: list[Path]) -> str:
    return "[" + ", ".join(_lit(p) for p in paths) + "]"


def tables(root: Path | None = None) -> dict[str, tuple[str, str]]:
    """Name -> (SQL that reads it, description), for every source that exists under ``root``."""
    root = Path(root) if root is not None else project_root()
    ex, live, final, data = root / "results" / "exports", root / "results" / "live", root / "results" / "final", \
        root / "data"
    csv = "header = true, delim = ','"          # the ledger's probabilities contain ';', so never sniff the delimiter
    out: dict[str, tuple[str, str]] = {}
    if (live / "ledger.csv").exists():
        out["ledger"] = (f"SELECT * FROM read_csv({_lit(live / 'ledger.csv')}, {csv})",
                         "append-only live readings, one row per (as_of, spec_id); probabilities are ';'-separated")
    rt = sorted(live.glob("realtime_*.csv"))
    if rt:
        out["live_realtime"] = (f"SELECT * FROM read_csv({_files(rt)}, {csv}, union_by_name = true)",
                                "filtered probabilities after the registered sample (results/live/realtime_*.csv)")
    hist = sorted(ex.glob("regime_history_*.csv"))
    if hist:
        out["regime_history"] = (f"SELECT * FROM read_csv({_files(hist)}, {csv}, union_by_name = true)",
                                 "registered regime probabilities: real-time walk-forward and full-sample smoothed")
    for name in _EXPORTS:
        if (ex / f"{name}.csv").exists():
            out[name] = (f"SELECT * FROM read_csv({_lit(ex / f'{name}.csv')}, {csv})",
                         f"results/exports/{name}.csv")
    e3 = sorted(final.glob("E3_returns_*.parquet"))
    if e3:
        out["portfolio_returns"] = (
            "SELECT regexp_extract(filename, 'E3_returns_(.+)\\.parquet', 1) AS block, * EXCLUDE (filename) "
            f"FROM read_parquet({_files(e3)}, union_by_name = true, filename = true)",
            "daily net returns per strategy; \"<strategy>|high\" at the high cost (local: rebuilt by research --phase final)")
    panels = {"panel_daily": data / "processed" / "panel_daily.parquet",
              "panel_french": data / "processed" / "panel_french.parquet",
              "panel_daily_live": data / "live" / "processed" / "panel_daily.parquet"}
    for name, p in panels.items():
        if p.exists():
            what = "the live store, extended each weekday" if name.endswith("_live") else "the registered store"
            out[name] = (f"SELECT * FROM read_parquet({_lit(p)})",
                         f"point-in-time input panel, {what} (local only: vendor data, never committed)")
    return out


def connect(root: Path | None = None, database: str = ":memory:"):
    """A DuckDB connection with one view per source in :func:`tables`."""
    try:
        import duckdb
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError('DuckDB is optional: pip install "regime-oracle[sql]" (or pip install duckdb)') from e
    con = duckdb.connect(database)
    for name, (sql, _) in tables(root).items():
        con.execute(f'CREATE OR REPLACE VIEW "{name}" AS {sql}')
    return con


def query(sql: str, root: Path | None = None):
    """Run one query and return a pandas DataFrame."""
    con = connect(root)
    try:
        return con.sql(sql).df()
    finally:
        con.close()
