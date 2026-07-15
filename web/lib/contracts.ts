export type RunStatus = "pending" | "running" | "completed" | "partial" | "failed";
export type VerificationVerdict =
  | "supported"
  | "contradicted"
  | "insufficient_evidence"
  | "not_applicable";

export interface Company {
  cik: string;
  ticker: string;
  name: string;
}

export interface ClaimDraft {
  claim_id: string;
  text: string;
  claim_type:
    | "numeric"
    | "quote"
    | "factual"
    | "comparative"
    | "forecast"
    | "opinion"
    | "synthesis";
  evidence_ids: string[];
  numeric_value?: string | null;
  unit?: string | null;
  period_end?: string | null;
  analysis_label: boolean;
}

export interface ClaimVerification {
  claim_id: string;
  revision: number;
  verdict: VerificationVerdict;
  method: string;
  score: number;
  evidence_ids: string[];
  rationale: string;
}

export interface VerifiedClaim {
  claim: ClaimDraft;
  verification: ClaimVerification;
}

export interface MemoSection {
  title: string;
  body: string;
  claim_ids: string[];
  insufficient_evidence: boolean;
}

export interface ResearchReport {
  schema_version: "1.0";
  run_id: string;
  status: RunStatus;
  company: Company;
  question: string;
  data_snapshot_at: string;
  lean: "bull" | "neutral" | "bear";
  confidence: number;
  thesis: string;
  sections: MemoSection[];
  claims: VerifiedClaim[];
  predictions: Array<{
    statement: string;
    horizon: string;
    measurement_rule: string;
    evidence_ids: string[];
  }>;
  warnings: string[];
  metrics: {
    groundedness: number;
    citation_coverage: number;
    revisions: number;
    latency_ms: number;
    provider_calls: number;
    input_tokens: number;
    output_tokens: number;
    estimated_cost_usd: string;
  };
  versions: {
    graph: string;
    prompts: string;
    retrieval: string;
    parser: string;
    model_routes: string;
  };
  disclaimer: string;
}

