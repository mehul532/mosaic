"use client";

import { FormEvent, useMemo, useState } from "react";
import { demoReport } from "../lib/demo-report";
import type {
  ResearchReport,
  VerificationVerdict,
  VerifiedClaim,
} from "../lib/contracts";

const API_BASE = process.env.NEXT_PUBLIC_MOSAIC_API_URL ?? "http://127.0.0.1:8000";

const pipeline = [
  ["01", "Plan", "Question decomposed"],
  ["02", "Retrieve", "Hybrid search + rerank"],
  ["03", "Analyze", "Four lenses in parallel"],
  ["04", "Verify", "Claims checked at source"],
] as const;

function verdictLabel(verdict: VerificationVerdict) {
  return verdict.replaceAll("_", " ");
}

function formatPercent(value: number) {
  return `${Math.round(value * 100)}%`;
}

function formatLatency(value: number) {
  return value >= 1000 ? `${(value / 1000).toFixed(1)}s` : `${value}ms`;
}

export function ResearchWorkbench() {
  const [ticker, setTicker] = useState("AAPL");
  const [question, setQuestion] = useState(demoReport.question);
  const [report, setReport] = useState<ResearchReport>(demoReport);
  const [selectedClaimId, setSelectedClaimId] = useState(
    demoReport.claims[0].claim.claim_id,
  );
  const [filter, setFilter] = useState<"all" | VerificationVerdict>("all");
  const [isLoading, setIsLoading] = useState(false);
  const [connectionNote, setConnectionNote] = useState<string | null>(null);

  const visibleClaims = useMemo(
    () =>
      report.claims.filter(
        (item) => filter === "all" || item.verification.verdict === filter,
      ),
    [filter, report.claims],
  );
  const selectedClaim =
    report.claims.find((item) => item.claim.claim_id === selectedClaimId) ??
    visibleClaims[0];

  function showSampleReport() {
    setReport(demoReport);
    setSelectedClaimId(demoReport.claims[0].claim.claim_id);
  }

  async function submitResearch(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setIsLoading(true);
    setConnectionNote(null);
    try {
      const response = await fetch(`${API_BASE}/v1/research`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ ticker, question }),
      });
      if (!response.ok) {
        const payload = (await response.json()) as { detail?: unknown };
        throw new Error(
          typeof payload.detail === "string"
            ? payload.detail
            : `Research request failed (${response.status}).`,
        );
      }
      const nextReport = (await response.json()) as ResearchReport;
      setReport(nextReport);
      setSelectedClaimId(nextReport.claims[0]?.claim.claim_id ?? "");
    } catch (error) {
      showSampleReport();
      setConnectionNote(
        error instanceof Error
          ? `${error.message} Showing the sample report instead.`
          : "The research service is unavailable. Showing the sample report instead.",
      );
    } finally {
      setIsLoading(false);
    }
  }

  return (
    <main className="shell">
      <header className="topbar">
        <a className="brand" href="#top" aria-label="Mosaic home">
          <span className="brand-mark" aria-hidden="true">
            <i />
            <i />
            <i />
            <i />
          </span>
          <span>MOSAIC</span>
        </a>
        <div className="topbar-rule" />
        <p>Public-information research, assembled and verified.</p>
        <div className="source-badge">
          <span /> Public sources only
        </div>
      </header>

      <section className="workspace" id="top">
        <aside className="query-panel">
          <div>
            <p className="eyebrow">Research brief</p>
            <h1>Ask the filing,<br />not the market.</h1>
            <p className="lede">
              Mosaic separates sourced facts from analysis, then checks every
              shippable claim against the evidence it cites.
            </p>
          </div>

          <form onSubmit={submitResearch}>
            <label htmlFor="ticker">Company</label>
            <div className="ticker-field">
              <span>$</span>
              <input
                id="ticker"
                name="ticker"
                value={ticker}
                onChange={(event) => setTicker(event.target.value.toUpperCase())}
                maxLength={12}
                pattern="[A-Za-z][A-Za-z0-9.-]*"
                aria-describedby="ticker-help"
              />
              <small id="ticker-help">SEC filer</small>
            </div>

            <label htmlFor="question">Question</label>
            <textarea
              id="question"
              name="question"
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              minLength={8}
              maxLength={2000}
              rows={6}
            />
            <button className="run-button" type="submit" disabled={isLoading}>
              <span>{isLoading ? "Researching…" : "Run research"}</span>
              <b aria-hidden="true">↗</b>
            </button>
            {connectionNote && <p className="connection-note">{connectionNote}</p>}
          </form>

          <div className="pipeline" aria-label="Research pipeline">
            {pipeline.map(([number, title, detail], index) => (
              <div className="pipeline-step" key={number}>
                <span>{number}</span>
                <div>
                  <strong>{title}</strong>
                  <small>{detail}</small>
                </div>
                <i className={isLoading && index < 3 ? "active" : "complete"} />
              </div>
            ))}
          </div>
        </aside>

        <article className="report-panel">
          <div className="report-heading">
            <div>
              <p className="eyebrow">Research memo · {report.company.cik}</p>
              <h2>
                {report.company.name} <span>{report.company.ticker}</span>
              </h2>
            </div>
            <div className={`status ${report.status}`}>
              <span /> {report.status}
            </div>
          </div>

          <div className="thesis-block">
            <div className="thesis-index">01</div>
            <div>
              <p>Investment thesis</p>
              <h3>{report.thesis}</h3>
            </div>
            <div className="lean-stamp">
              <small>Lean</small>
              <strong>{report.lean}</strong>
              <span>{formatPercent(report.confidence)} confidence</span>
            </div>
          </div>

          {report.warnings.length > 0 && (
            <div className="warning" role="status">
              <b>Evidence boundary</b>
              <span>{report.warnings.join(" ")}</span>
            </div>
          )}

          <div className="memo-grid">
            {report.sections.map((section, index) => (
              <section
                className={`memo-section ${section.insufficient_evidence ? "insufficient" : ""}`}
                key={section.title}
              >
                <div className="section-number">{String(index + 2).padStart(2, "0")}</div>
                <div>
                  <div className="section-title-row">
                    <h4>{section.title}</h4>
                    <span>{section.claim_ids.length} claims</span>
                  </div>
                  <p>{section.body}</p>
                  <div className="citation-row">
                    {section.claim_ids.map((claimId) => (
                      <button
                        key={claimId}
                        type="button"
                        onClick={() => setSelectedClaimId(claimId)}
                      >
                        View evidence {claimId.slice(-4)}
                      </button>
                    ))}
                    {section.insufficient_evidence && <em>Insufficient evidence</em>}
                  </div>
                </div>
              </section>
            ))}
          </div>
        </article>

        <aside className="verification-panel">
          <div className="verification-heading">
            <div>
              <p className="eyebrow">Grounding ledger</p>
              <h2>Claim audit</h2>
            </div>
            <div className="score-ring" aria-label={`${formatPercent(report.metrics.groundedness)} grounded`}>
              <span>{formatPercent(report.metrics.groundedness)}</span>
            </div>
          </div>

          <div className="filters" aria-label="Filter claims">
            {(["all", "supported", "insufficient_evidence"] as const).map((option) => (
              <button
                key={option}
                type="button"
                className={filter === option ? "selected" : ""}
                onClick={() => setFilter(option)}
              >
                {option === "all" ? "All" : verdictLabel(option)}
              </button>
            ))}
          </div>

          <div className="claim-list">
            {visibleClaims.length ? (
              visibleClaims.map((item, index) => (
                <ClaimCard
                  item={item}
                  index={index}
                  isSelected={item.claim.claim_id === selectedClaim?.claim.claim_id}
                  key={item.claim.claim_id}
                  onSelect={() => setSelectedClaimId(item.claim.claim_id)}
                />
              ))
            ) : (
              <p className="empty-filter">No claims match this verdict.</p>
            )}
          </div>

          {selectedClaim && (
            <div className="evidence-detail">
              <div className="detail-kicker">
                <span>Selected evidence</span>
                <b>{selectedClaim.claim.evidence_ids[0]?.slice(0, 15)}…</b>
              </div>
              <blockquote>{selectedClaim.claim.text}</blockquote>
              <dl>
                <div><dt>Method</dt><dd>{selectedClaim.verification.method.replaceAll("_", " ")}</dd></div>
                <div><dt>Support</dt><dd>{formatPercent(selectedClaim.verification.score)}</dd></div>
                <div><dt>Revision</dt><dd>{selectedClaim.verification.revision}</dd></div>
              </dl>
              <p>{selectedClaim.verification.rationale}</p>
            </div>
          )}

          <footer className="run-metadata">
            <div><span>Latency</span><b>{formatLatency(report.metrics.latency_ms)}</b></div>
            <div><span>Revisions</span><b>{report.metrics.revisions} / 3</b></div>
            <div><span>Citations</span><b>{formatPercent(report.metrics.citation_coverage)}</b></div>
            <p>{report.disclaimer}</p>
          </footer>
        </aside>
      </section>
    </main>
  );
}

function ClaimCard({
  item,
  index,
  isSelected,
  onSelect,
}: {
  item: VerifiedClaim;
  index: number;
  isSelected: boolean;
  onSelect: () => void;
}) {
  return (
    <button
      className={`claim-card ${item.verification.verdict} ${isSelected ? "selected" : ""}`}
      type="button"
      onClick={onSelect}
      aria-pressed={isSelected}
    >
      <span className="claim-number">C{String(index + 1).padStart(2, "0")}</span>
      <span className="claim-copy">
        <strong>{item.claim.text}</strong>
        <small>
          {item.claim.claim_type} · {item.verification.method.replaceAll("_", " ")}
        </small>
      </span>
      <span className="verdict-dot" aria-label={verdictLabel(item.verification.verdict)} />
    </button>
  );
}

