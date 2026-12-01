"""Local data store: raw downloads (one CSV per series) with a provenance manifest, and processed Parquet panels.

data/
  raw/<source>/<series>.csv       exactly what the provider returned, parsed to date + value columns
  raw/manifest.json               per series: source, symbol, url, fetched_at (UTC), rows, first/last date, sha256,
                                  license class and availability rule
  processed/panel_daily.parquet   point-in-time daily panel (see panel.py)
  processed/panel_french.parquet  1926+ market panel

The data folder is git-ignored: vendor rows are never committed or published.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from pathlib import Path

import pandas as pd
import yaml

__all__ = ["DataStore", "load_config", "project_root"]


def project_root() -> Path:
    env = os.environ.get("REGIME_ORACLE_ROOT")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / "pyproject.toml").exists() and (p / "src").exists():
            return p
    return Path.cwd()


def load_config(path: str | Path | None = None) -> dict:
    """The packaged config/data.yaml, or a user file (path or REGIME_ORACLE_CONFIG)."""
    path = path or os.environ.get("REGIME_ORACLE_CONFIG")
    if path is None:
        path = Path(__file__).resolve().parents[1] / "config" / "data.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class DataStore:
    def __init__(self, root: str | Path | None = None):
        root = Path(root) if root else Path(os.environ.get("REGIME_ORACLE_DATA", project_root() / "data"))
        self.root = root
        self.raw = root / "raw"
        self.processed = root / "processed"
        self.manifest_path = self.raw / "manifest.json"

    def exists(self) -> bool:
        return self.manifest_path.exists()

    def manifest(self) -> dict:
        if not self.manifest_path.exists():
            return {}
        with open(self.manifest_path, encoding="utf-8") as f:
            return json.load(f)

    def raw_path(self, source: str, sid: str) -> Path:
        return self.raw / source / f"{sid}.csv"

    def save_raw(self, sid: str, spec: dict, df: pd.DataFrame, url: str) -> dict:
        path = self.raw_path(spec["source"], sid)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        df.to_csv(tmp, index=False, date_format="%Y-%m-%d", lineterminator="\n")
        os.replace(tmp, path)
        entry = {"id": sid, "source": spec["source"], "symbol": spec["symbol"], "url": url,
                 "fetched_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
                 "rows": int(len(df)), "first": str(df["date"].min().date()) if len(df) else None,
                 "last": str(df["date"].max().date()) if len(df) else None, "sha256": _sha256(path),
                 "license": spec.get("license"), "lag": spec.get("lag"), "kind": spec.get("kind"),
                 "name": spec.get("name")}
        man = self.manifest()
        man[sid] = entry
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.manifest_path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(man, f, indent=1, sort_keys=True)
        os.replace(tmp, self.manifest_path)
        return entry

    def load_raw(self, sid: str, source: str) -> pd.DataFrame:
        df = pd.read_csv(self.raw_path(source, sid))
        df["date"] = pd.to_datetime(df["date"])
        return df

    def save_processed(self, name: str, df: pd.DataFrame) -> Path:
        self.processed.mkdir(parents=True, exist_ok=True)
        path = self.processed / f"{name}.parquet"
        df.to_parquet(path)
        return path

    def load_processed(self, name: str) -> pd.DataFrame:
        return pd.read_parquet(self.processed / f"{name}.parquet")

    def has_processed(self, name: str) -> bool:
        return (self.processed / f"{name}.parquet").exists()
