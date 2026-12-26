import type { ResearchReport } from "./contracts";

const evidence = {
  fundamentals: "fac_3f57bea679ada623e864afeb",
  bull: "txt_7df0a755bf21de7796fc22f2",
  bear: "txt_415d55772f9a383d5e1643dc",
  sentiment: "nws_90b23660633f9e44c046129e",
};

function claim(
  id: string,
  text: string,
  evidenceId: string,
  type: "numeric" | "factual" = "factual",
) {
  return {
    claim: {
      claim_id: id,
      text,
      claim_type: type,
      evidence_ids: [evidenceId],
      numeric_value: type === "numeric" ? "124300000000" : null,
      unit: type === "numeric" ? "USD" : null,
      period_end: type === "numeric" ? "2025-12-27" : null,
      analysis_label: false,
    },
    verification: {
      claim_id: id,
      revision: 0,
      verdict: "supported" as const,
      method: type === "numeric" ? "structured_numeric" : "semantic_entailment",
      score: 1,
      evidence_ids: [evidenceId],
      rationale:
        type === "numeric"
          ? "Value, unit, and period match structured evidence."
          : "The cited source span entails the claim.",
    },
  };
}

const claims = [
  claim(
    "clm_fundamentals",
    "Net sales were $124.3B for the period ending December 27, 2025.",
    evidence.fundamentals,
    "numeric",
  ),
  claim(
    "clm_bull",
    "Services revenue increased year over year, supported by continued growth in paid subscriptions.",
    evidence.bull,
  ),
  claim(
    "clm_bear",
    "Gross margin could face pressure from product mix, component costs, and foreign exchange movements.",
    evidence.bear,
  ),
  claim(
    "clm_sentiment",
    "Investor attention remained focused on services growth and product gross margins.",
    evidence.sentiment,
  ),
];

export const demoReport: ResearchReport = {
  schema_version: "1.0",
  run_id: "demo-aapl-2026-q1",
  status: "completed",
  company: { cik: "0000320193", ticker: "AAPL", name: "Apple Inc." },
  question: "What do current revenue, services momentum, margin risks, and sentiment suggest?",
  data_snapshot_at: "2026-01-31T00:00:00Z",
  lean: "neutral",
  confidence: 0.86,
  thesis:
    "Services momentum and a substantial revenue base support the quality case, while product mix, component costs, and foreign exchange keep the margin outlook balanced.",
  sections: [
    {
      title: "Fundamentals",
      body: "Net sales were $124.3B for the quarter. The figure is grounded in a structured XBRL fact rather than extracted from prose.",
      claim_ids: [claims[0].claim.claim_id],
      insufficient_evidence: false,
    },
    {
      title: "Bull case",
      body: "Services revenue increased year over year, with continued paid-subscription growth supporting the durability of the mix shift.",
      claim_ids: [claims[1].claim.claim_id],
      insufficient_evidence: false,
    },
    {
      title: "Bear case & red flags",
      body: "Product mix, component costs, and currency movements remain explicit sources of gross-margin pressure.",
      claim_ids: [claims[2].claim.claim_id],
      insufficient_evidence: false,
    },
    {
      title: "Sentiment",
      body: "Recent coverage centered on services momentum and product gross margin, keeping attention on execution rather than headline growth alone.",
      claim_ids: [claims[3].claim.claim_id],
      insufficient_evidence: false,
    },
  ],
  claims,
  predictions: [],
  warnings: [
    "Sample report with invented figures. It is not Apple data and no research run produced it.",
  ],
  metrics: {
    groundedness: 1,
    citation_coverage: 1,
    revisions: 0,
    latency_ms: 9184,
    provider_calls: 9,
    input_tokens: 0,
    output_tokens: 0,
    estimated_cost_usd: "0",
  },
  versions: {
    graph: "mosaic-graph-v1",
    prompts: "deterministic-v1",
    retrieval: "hybrid-rrf-v1",
    parser: "filing-html-v1/companyfacts-v1",
    model_routes: "deterministic-v1",
  },
  disclaimer: "Informational research only; not investment advice.",
};

