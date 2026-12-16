"""DuckDB views over the outputs (optional dependency: the module is skipped without duckdb)."""
import pandas as pd
import pytest

duckdb = pytest.importorskip("duckdb")

from regime_oracle import sql  # noqa: E402


def _write(root):
    live = root / "results" / "live"
    ex = root / "results" / "exports"
    live.mkdir(parents=True)
    ex.mkdir(parents=True)
    pd.DataFrame({"recorded_at": ["2026-12-08T04:45:37+00:00"] * 2, "as_of": ["2026-11-27"] * 2,
                  "spec_id": ["CORE4-G4", "EQ1-G3"], "n_states": [4, 3], "stress": [0.05, 0.03],
                  "probabilities": ["0.1;0.8;0.05;0.05", "0.5;0.47;0.03"]}).to_csv(live / "ledger.csv", index=False)
    # two specs with different numbers of states: the union matches columns by name
    pd.DataFrame({"date": ["2026-11-27"], "spec_id": ["CORE4-G4"], "p_0": [0.1], "p_1": [0.8], "p_2": [0.05],
                  "p_3": [0.05], "stress": [0.05]}).to_csv(live / "realtime_CORE4-G4.csv", index=False)
    pd.DataFrame({"date": ["2026-11-27", "2026-11-30"], "spec_id": ["EQ1-G3"] * 2, "p_0": [0.5, 0.4], "p_1": [0.47, 0.5],
                  "p_2": [0.03, 0.1], "stress": [0.03, 0.1]}).to_csv(live / "realtime_EQ1-G3.csv", index=False)
    pd.DataFrame({"experiment_id": ["E1"], "verdict": ["supported"]}).to_csv(ex / "experiments.csv", index=False)


def test_views_cover_existing_sources_only(tmp_path):
    _write(tmp_path)
    assert set(sql.tables(tmp_path)) == {"ledger", "live_realtime", "experiments"}


def test_queries_over_csv_sources(tmp_path):
    _write(tmp_path)
    con = sql.connect(tmp_path)
    try:
        assert con.sql("SELECT count(*) FROM ledger").fetchall() == [(2,)]
        df = con.sql("SELECT spec_id, count(*) AS n, max(p_3) AS p3 FROM live_realtime GROUP BY spec_id ORDER BY spec_id").df()
        assert df["n"].tolist() == [1, 2]
        assert df["p3"].iloc[0] == pytest.approx(0.05) and pd.isna(df["p3"].iloc[1])     # EQ1-G3 has no fourth state
        # the ';' inside the probabilities does not split the row, and the string casts to a list in SQL
        sums = con.sql("SELECT list_sum(CAST(string_split(probabilities, ';') AS DOUBLE[])) FROM ledger").fetchall()
        assert [round(s[0], 9) for s in sums] == [1.0, 1.0]
    finally:
        con.close()


def test_portfolio_returns_view_names_the_block(tmp_path):
    final = tmp_path / "results" / "final"
    final.mkdir(parents=True)
    idx = pd.Index(pd.to_datetime(["2020-01-02", "2020-01-03"]), name="date")
    pd.DataFrame({"BH": [0.01, -0.02], "BH|high": [0.0098, -0.02]}, index=idx).to_parquet(final / "E3_returns_daily-X-G2.parquet")
    out = sql.query('SELECT block, count(*) AS n, sum("BH|high") AS s FROM portfolio_returns GROUP BY block', tmp_path)
    assert out["block"].tolist() == ["daily-X-G2"]
    assert out["n"].iloc[0] == 2 and out["s"].iloc[0] == pytest.approx(-0.0102)


def test_cli_lists_and_queries(tmp_path, monkeypatch, capsys):
    _write(tmp_path)
    monkeypatch.setenv("REGIME_ORACLE_ROOT", str(tmp_path))
    from regime_oracle.cli import main
    assert main(["sql", "--list"]) == 0
    assert capsys.readouterr().out.split()[0] == "ledger"
    assert main(["sql", "SELECT spec_id FROM ledger ORDER BY spec_id", "--format", "csv"]) == 0
    assert capsys.readouterr().out.splitlines() == ["spec_id", "CORE4-G4", "EQ1-G3"]
    assert main(["sql", "SELECT max(date) AS last FROM live_realtime", "--format", "json"]) == 0
    assert '"last":"2026-11-30"' in capsys.readouterr().out.replace(" ", "")
