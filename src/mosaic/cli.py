"""Mosaic command-line interface."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mosaic.agents.providers import DeterministicModelProvider
from mosaic.agents.service import ResearchService, StaticCompanyResolver
from mosaic.config import Settings
from mosaic.demo import demo_evidence
from mosaic.domain.models import ResearchRequest
from mosaic.evals.runner import load_cases, run_retrieval_eval, write_report
from mosaic.retrieval.hybrid import HybridRetriever
from mosaic.storage.memory import InMemoryEvidenceStore, InMemoryRunStore


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mosaic")
    subcommands = parser.add_subparsers(dest="command", required=True)

    demo = subcommands.add_parser("demo", help="run the credential-free fixture demo")
    demo.add_argument(
        "--question",
        default="What do current revenue, services momentum, margin risks, and sentiment suggest?",
    )

    evaluate = subcommands.add_parser("eval", help="run the deterministic retrieval eval")
    evaluate.add_argument("manifest", type=Path)
    evaluate.add_argument("--k", type=int, default=5)
    evaluate.add_argument("--min-recall", type=float, default=0.8)
    evaluate.add_argument("--min-mrr", type=float, default=0.8)
    evaluate.add_argument("--output", type=Path)
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.command == "demo":
        report = _demo_service().run(ResearchRequest(ticker="AAPL", question=args.question))
        print(json.dumps(report.model_dump(mode="json"), indent=2))
        return
    if args.command == "eval":
        store = InMemoryEvidenceStore(demo_evidence())
        report = run_retrieval_eval(
            HybridRetriever(store),
            load_cases(args.manifest),
            k=args.k,
        )
        if args.output:
            write_report(report, args.output)
        print(json.dumps(report.model_dump(mode="json"), indent=2))
        if report.recall_at_k < args.min_recall or report.mrr < args.min_mrr:
            raise SystemExit(1)


def _demo_service() -> ResearchService:
    return ResearchService(
        evidence_store=InMemoryEvidenceStore(demo_evidence()),
        run_store=InMemoryRunStore(),
        resolver=StaticCompanyResolver(),
        provider=DeterministicModelProvider(),
        settings=Settings(environment="test"),
    )


if __name__ == "__main__":
    main()
