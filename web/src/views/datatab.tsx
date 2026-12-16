import React from "react";
import { REPO, useCtx } from "../data";
import { Card, Table } from "../components/ui";

export function DataTab() {
  const { B, L, base } = useCtx();
  const P = B.data ? B.data.provenance : [];
  const rules = B.data ? B.data.rules : {};
  return (
    <>
      <Card title="Sources and point-in-time rules">
        <Table head={["Series", "Source", "Licence class", "Known on", "First", "Last", "Fetched (UTC)", "SHA-256"]}
          rows={P.map((p) => [<>{p.series}<br /><span className="note">{p.name ?? ""}</span></>, <>{p.source} <span className="kbd">{p.symbol}</span></>, p.license,
            rules[p.availability_rule] ?? p.availability_rule, p.first, p.last, (p.fetched_at ?? "").replace("+00:00", ""), <span className="kbd">{(p.sha256 ?? "").slice(0, 12)}</span>])} />
        <p className="note">Vendor and research-licence series (Yahoo prices, Cboe VIX, Moody's spreads, Fama-French returns) are used for research but never published row by row: this page carries only model outputs and aggregate statistics. Decisions in every backtest are executed one trading day after the information date.{L ? ` Live readings after ${L.registered_end} come from the same sources, fetched each weekday evening into a separate store.` : ""}</p>
      </Card>
      <Card top title="Downloads and code">
        <ul>
          <li><a href={REPO}>Repository</a> · <a href={`${REPO}/blob/main/reports/REPORT.md`}>research report</a> · <a href={`${REPO}/tree/main/docs/tutorial`}>mathematical tutorial</a> · <a href={`${REPO}/blob/main/docs/PREREGISTRATION.md`}>pre-registration</a></li>
          <li>Standardised results: <a href={`${REPO}/tree/main/results/exports`}>results/exports</a> (regime state, real-time and smoothed probability histories, experiment table, portfolio summaries; JSON and CSV with schemas in <a href={`${REPO}/tree/main/schemas`}>schemas/</a>)</li>
          <li>Live readings: <a href={`${REPO}/blob/main/results/live/ledger.csv`}>results/live/ledger.csv</a> (append-only, one row per model and close) and <a href={`${REPO}/blob/main/results/live/live.json`}>live.json</a></li>
          <li>This page's data: <a href={`${base}data/bundle.json`}>bundle.json</a>, <a href={`${base}data/bundle_ksweep.json`}>bundle_ksweep.json</a>, <a href={`${base}data/bundle_portfolio.json`}>bundle_portfolio.json</a></li>
        </ul>
        <p className="note">{B.meta.disclaimer}</p>
      </Card>
    </>
  );
}
