#!/usr/bin/env python3
# ruff: noqa: E501
"""Build the provisional retrieval-v1 golden manifest from the frozen SEC basket.

The cases in this script are deliberately source-verified, not human-approved.
Questions and concise expected answers are curated against stable evidence ids;
citation metadata is copied from the stored typed evidence at build time.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from pydantic import TypeAdapter

from mosaic.config import get_settings
from mosaic.domain.models import Evidence, FactEvidence
from mosaic.evals.contracts import (
    CitationReference,
    CitationRole,
    QuestionType,
    RetrievalEvalCase,
    ReviewerStatus,
    StructuredFactReference,
)
from mosaic.evals.manifest import load_snapshot, validate_retrieval_manifest
from mosaic.storage.postgres import PostgresDatabase

_EVIDENCE_ADAPTER: TypeAdapter[Evidence] = TypeAdapter(Evidence)


@dataclass(frozen=True)
class CaseSpec:
    ticker: str
    case_id: str
    question_type: QuestionType
    question: str
    expected_answer: str
    evidence_ids: tuple[str, ...]
    adversarial_tags: tuple[str, ...] = ()


TEXT_CASES: tuple[CaseSpec, ...] = (
    CaseSpec(
        "AAPL",
        "ret_aapl_single_01",
        QuestionType.single_fact,
        "Which characteristics make Apple's product and services markets highly competitive?",
        "Apple cites aggressive price competition, gross-margin pressure, frequent product introductions, short product life cycles, evolving standards, and rapid competitor adoption of technology.",
        ("txt_96b3e180cbddd8b7d02959a8",),
    ),
    CaseSpec(
        "AAPL",
        "ret_aapl_single_02",
        QuestionType.single_fact,
        "What factors drove Apple's product and Services gross-margin changes in fiscal 2025?",
        "Product gross margin rose on favorable costs and product mix, while its percentage was pressured by mix and tariffs. Services gross margin rose on higher net sales and service mix.",
        ("txt_7a96238e6ee510282713a415",),
    ),
    CaseSpec(
        "AAPL",
        "ret_aapl_multi_01",
        QuestionType.multi_hop,
        "What do Apple's disclosures say about both third-party digital-content dependence and the drivers of Services gross margin in 2025?",
        "Third-party content arrangements can be short and may not renew on reasonable terms. Services gross margin increased primarily because of higher Services net sales and a different service mix.",
        ("txt_173fd421c1f1495b56527c40", "txt_7a96238e6ee510282713a415"),
    ),
    CaseSpec(
        "AAPL",
        "ret_aapl_adversarial_01",
        QuestionType.adversarial,
        "Does Apple say inventory and supplier-held capital assets are protected from write-downs even when products become obsolete?",
        "No. Apple reviews inventory and other assets for recoverability and may record write-downs or impairments as rapid product obsolescence changes expected value.",
        ("txt_31b788c3abecacce33d2e19d",),
        ("negation_comparison_trap", "paraphrase_mismatch"),
    ),
    CaseSpec(
        "BDX",
        "ret_bdx_single_01",
        QuestionType.single_fact,
        "How does BD distribute disposable products and capital equipment in the United States?",
        "BD uses independent channels and direct sales; distributors broadly support disposable-product demand, while capital equipment is mostly sold directly to end users.",
        ("txt_bb0bf766b950a0e450a94025",),
    ),
    CaseSpec(
        "BDX",
        "ret_bdx_single_02",
        QuestionType.single_fact,
        "Why does BD believe it has sufficient liquidity for foreseeable operating needs?",
        "BD points to cash and equivalents, operating cash flow, and access to financing facilities, which also support R&D investment and strategic acquisitions.",
        ("txt_85b3ee0cbf57b726599b91e0",),
    ),
    CaseSpec(
        "BDX",
        "ret_bdx_multi_01",
        QuestionType.multi_hop,
        "What regulatory and customer-funding dependencies could affect BD's operating outlook?",
        "BD is implementing corrective actions after an FDA warning letter, with further FDA action still possible. Research customers may also cut or delay purchases when R&D budgets or government grants weaken.",
        ("txt_74653bc658d29d840b6df45f", "txt_08b7a08d2ebe411822034f69"),
    ),
    CaseSpec(
        "BDX",
        "ret_bdx_adversarial_01",
        QuestionType.adversarial,
        "Which 2025 noncash operating charge should not be confused with BD's pension-settlement costs for 2025 and 2023?",
        "The noncash operating charge was a $30 million R&D asset write-down in Life Sciences. Pension-settlement costs were $38 million in 2025 and $57 million in 2023.",
        ("txt_452efc4bf4bf528b3c7e40c0",),
        ("adjacent_line_confusion", "period_confusion"),
    ),
    CaseSpec(
        "STZ",
        "ret_stz_single_01",
        QuestionType.single_fact,
        "What does Constellation Brands identify as the largest packaging-cost component for beer?",
        "Packaging is the largest beer production-cost component, and glass bottles are the largest component within packaging materials.",
        ("txt_cc2a5114f9ca882a8f3f071b",),
    ),
    CaseSpec(
        "STZ",
        "ret_stz_single_02",
        QuestionType.single_fact,
        "What explained the decrease in Constellation Brands' beer net sales?",
        "Beer net sales fell because shipment volume declined by $323.0 million and product mix was unfavorable by $29.8 million, partly offset by $128.2 million of pricing benefit.",
        ("txt_0b600097c311e24e57e791de",),
    ),
    CaseSpec(
        "STZ",
        "ret_stz_multi_01",
        QuestionType.multi_hop,
        "How do competition and agricultural contamination or weather risks threaten Constellation Brands' performance?",
        "The company competes for purchases, shelf space, restaurant presence, and wholesaler attention on quality, price, brand, and distribution. Contamination, disease, pests, drought, frost, wildfire, and related conditions can reduce raw-material quality or availability and hurt sales.",
        ("txt_5809fd13e041afe2c72e09d3", "txt_7165d4dd696721a373daf84f"),
    ),
    CaseSpec(
        "STZ",
        "ret_stz_adversarial_01",
        QuestionType.adversarial,
        "What was Constellation Brands' fiscal-2025 Canopy exchangeable-share impairment, rather than the shares' post-write-down fair value?",
        "The impairment was $76.1 million; the exchangeable shares were written down to an estimated fair value of $21.2 million.",
        ("txt_7ffdc33687e547ab6ae78f90",),
        ("adjacent_line_confusion", "period_confusion"),
    ),
    CaseSpec(
        "NKE",
        "ret_nke_single_01",
        QuestionType.single_fact,
        "How many U.S. stores did NIKE report across its factory, in-line, and Converse formats?",
        "NIKE reported 212 NIKE factory stores, 75 NIKE in-line stores, and 60 Converse stores, for 347 total U.S. retail stores.",
        ("txt_33bcd32d8ad8bc4e59c5dcbc",),
    ),
    CaseSpec(
        "NKE",
        "ret_nke_single_02",
        QuestionType.single_fact,
        "How did NIKE's North America channels and footwear perform in fiscal 2026 versus 2025?",
        "Currency-neutral North America revenue rose 5% and wholesale rose 14%, while NIKE Direct fell 6%. Footwear revenue rose 5% as 6% unit growth was partly offset by lower average selling prices.",
        ("txt_3bb4bdf49ddd2fd5d4793770",),
    ),
    CaseSpec(
        "NKE",
        "ret_nke_multi_01",
        QuestionType.multi_hop,
        "How do NIKE's order volatility risks compare with its reported North America channel performance?",
        "NIKE warns that seasonal and event-driven demand can shift product mix and that customers can cancel or reschedule orders with little notice. In fiscal 2026, North America wholesale grew while NIKE Direct, digital, and store sales declined.",
        ("txt_34c5825974687a3b031952e1", "txt_3bb4bdf49ddd2fd5d4793770"),
    ),
    CaseSpec(
        "NKE",
        "ret_nke_adversarial_01",
        QuestionType.adversarial,
        "Does NIKE record a contingent liability for every legal proceeding or government investigation?",
        "No. NIKE records a contingent liability only when a loss is assessed as probable and the amount can be reasonably estimated.",
        ("txt_76c70760da6a5d9325b9e98b",),
        ("negation_comparison_trap", "paraphrase_mismatch"),
    ),
    CaseSpec(
        "CVS",
        "ret_cvs_single_01",
        QuestionType.single_fact,
        "Why can federal and state reporting compliance be operationally difficult for CVS?",
        "CVS faces extensive reporting requirements and penalties, depends on sometimes unavailable or unreliable third-party information, and must modify systems and devote significant resources to compliance.",
        ("txt_e577e1967bfa09e985e1a189",),
    ),
    CaseSpec(
        "CVS",
        "ret_cvs_single_02",
        QuestionType.single_fact,
        "How did CVS's operating cash flow change in 2025 compared with 2024?",
        "Net cash provided by operating activities increased from $9.107 billion in 2024 to $10.639 billion in 2025, a $1.532 billion or 16.8% increase.",
        ("txt_b12ea873491841cfe2b251a2",),
    ),
    CaseSpec(
        "CVS",
        "ret_cvs_multi_01",
        QuestionType.multi_hop,
        "What do CVS's filings say about competitive enrollment pressure and the composition of Health Services revenue?",
        "Enrollment faces competition from new ventures, private exchanges, consulting firms, retailers, and employers choosing to self-fund. Health Services revenue includes retail copayments, including about $10.9 billion in 2025.",
        ("txt_bbbc1daa2dbb2e588178d3a1", "txt_8161512006d118d369206f14"),
    ),
    CaseSpec(
        "CVS",
        "ret_cvs_multi_02",
        QuestionType.multi_hop,
        "How do CVS's risk-factor and market-risk disclosures characterize cybersecurity exposure?",
        "Security incidents can require major remediation, disrupt operations, and damage brand and reputation. CVS and its vendors have experienced cyberattacks and expect them to continue as an operational risk.",
        ("txt_84ea54debf442d15abc9d6bd", "txt_a06eb260d1d8beec39d8710e"),
    ),
    CaseSpec(
        "LYB",
        "ret_lyb_single_01",
        QuestionType.single_fact,
        "What goodwill impairment did LyondellBasell record for its O&P-EAI and APS segments in 2025?",
        "LyondellBasell recorded $972 million of noncash impairment charges and fully wrote down goodwill in the O&P-EAI and APS segments.",
        ("txt_db91636882047fa95223f114",),
    ),
    CaseSpec(
        "LYB",
        "ret_lyb_single_02",
        QuestionType.single_fact,
        "How did LyondellBasell describe its first-quarter 2026 demand and operating-rate outlook?",
        "The company expected seasonally improved demand in O&P-EAI, support for polyethylene price increases in the Americas, normalized oxyfuel profitability, and operating rates aligned with global demand and inventory levels.",
        ("txt_590629857fb7ac5b0909c05c",),
    ),
    CaseSpec(
        "LYB",
        "ret_lyb_multi_01",
        QuestionType.multi_hop,
        "How could chemical regulation interact with LyondellBasell's near-term demand and operating-rate outlook?",
        "TSCA, REACH, or similar rules could restrict chemicals, raise customer costs, and reduce demand. Against that risk, LyondellBasell was aligning first-quarter 2026 operating rates with global demand while expecting some seasonal improvement.",
        ("txt_af9b352f46e360dd48df3f16", "txt_590629857fb7ac5b0909c05c"),
    ),
    CaseSpec(
        "LYB",
        "ret_lyb_multi_02",
        QuestionType.multi_hop,
        "What do LyondellBasell's disclosures show about acquisition-integration risk and the 2025 impairment trigger?",
        "Acquisitions can create integration, compliance, cost, liability, management-distraction, and retention risks. In 2025, a prolonged European petrochemical and global automotive downturn plus lower market capitalization triggered impairment testing in O&P-EAI and APS.",
        ("txt_07bfa4554d2dac057678c33e", "txt_a230ae61ed088c235b97de8e"),
    ),
    CaseSpec(
        "ISRG",
        "ret_isrg_single_01",
        QuestionType.single_fact,
        "Does robotic technology itself change the Medicare payment classification for an inpatient surgical admission?",
        "No. Intuitive Surgical says robotic technology does not influence the MS-DRG assignment or payment for an inpatient surgical admission.",
        ("txt_112047520e84fcf8bae506da",),
    ),
    CaseSpec(
        "ISRG",
        "ret_isrg_single_02",
        QuestionType.single_fact,
        "Why did Intuitive Surgical's research and development expense increase in 2025?",
        "R&D expense increased because of project costs for a broader set of product initiatives and higher headcount and personnel costs, including share-based compensation.",
        ("txt_243c62bf09731e1dbc2aa5cc",),
    ),
    CaseSpec(
        "ISRG",
        "ret_isrg_multi_01",
        QuestionType.multi_hop,
        "What transition risks does Intuitive Surgical face from evolving European and UK medical-device rules?",
        "The EU moved from the Medical Devices Directive to the Medical Devices Regulation, requiring certificate transition. The UK is developing a separate Great Britain framework whose divergence from EU law could delay approvals, while Northern Ireland remains under EU MDR.",
        ("txt_2c861bd01562d183bf12ac44", "txt_7ea712a17e7ad6da8a20bb22"),
    ),
    CaseSpec(
        "ISRG",
        "ret_isrg_adversarial_01",
        QuestionType.adversarial,
        "How much of Intuitive Surgical's $2.53 billion in purchase commitments was expected within one year?",
        "$2.37 billion was expected within one year; $2.53 billion was the total commitment and obligation amount.",
        ("txt_4d60e67b1d3fefb9aa4abcce",),
        ("adjacent_line_confusion", "period_confusion"),
    ),
    CaseSpec(
        "ROK",
        "ret_rok_single_01",
        QuestionType.single_fact,
        "How does Rockwell Automation describe its supplier base and the related dependency?",
        "Rockwell says raw materials are generally available competitively and it has a broad supplier base, but it depends on suppliers and subcontractors meeting quality, performance, and delivery requirements.",
        ("txt_3405d8c6ef771b8da6ae53de",),
    ),
    CaseSpec(
        "ROK",
        "ret_rok_single_02",
        QuestionType.single_fact,
        "How does Rockwell Automation say its technology supports customer sustainability efforts?",
        "Rockwell says its technology adds data transparency and scales solutions across energy, water, and waste, including energy-management software and analytics-enabled water systems.",
        ("txt_2c96463ec1a0baf91da9f70f",),
    ),
    CaseSpec(
        "ROK",
        "ret_rok_multi_01",
        QuestionType.multi_hop,
        "What operational dependencies does Rockwell identify across cybersecurity and its supply base?",
        "AI is making cyberattacks more sophisticated in an already elevated threat environment. Rockwell also depends on suppliers and subcontractors meeting specifications and delivery schedules despite having a broad supplier base.",
        ("txt_e6101f7ba15712b044acdca9", "txt_3405d8c6ef771b8da6ae53de"),
    ),
    CaseSpec(
        "ROK",
        "ret_rok_adversarial_01",
        QuestionType.adversarial,
        "Could new tariffs lower Rockwell Automation's manufacturing costs and improve profitability?",
        "No. Rockwell says new or higher tariffs can raise material, component, finished-goods, manufacturing, and supply-chain costs and can adversely affect profitability.",
        ("txt_0106eeda741948cf86e1daee",),
        ("negation_comparison_trap", "paraphrase_mismatch"),
    ),
    CaseSpec(
        "TER",
        "ret_ter_single_01",
        QuestionType.single_fact,
        "What customer-concentration exposure did Teradyne report for 2024 and 2023?",
        "One customer represented about 13% of consolidated revenue in 2024, while one Semiconductor Test customer represented about 10% in 2023.",
        ("txt_99f5a9666048c5c25f8f9d01",),
    ),
    CaseSpec(
        "TER",
        "ret_ter_single_02",
        QuestionType.single_fact,
        "Why did Teradyne acquire Quantifi Photonics in May 2025?",
        "Teradyne paid $127.2 million for Quantifi to add scalable photonic integrated-circuit test solutions and use its engineering and technology in Product Test and the UltraFlexplus Semiconductor Test platform.",
        ("txt_bc44ad177c9dce783d378a8c",),
    ),
    CaseSpec(
        "TER",
        "ret_ter_multi_01",
        QuestionType.multi_hop,
        "How does Teradyne's contract-manufacturing risk relate to its Quantifi product-expansion strategy?",
        "Teradyne warns that disruption at contract manufacturers can delay sales and make alternative sourcing costly. Its Quantifi acquisition expands photonics testing and is intended to enhance Product Test and UltraFlexplus capabilities.",
        ("txt_6bb1a557e6695ce0e4494e1f", "txt_bc44ad177c9dce783d378a8c"),
    ),
    CaseSpec(
        "TER",
        "ret_ter_multi_02",
        QuestionType.multi_hop,
        "What technology and competitive risks could erode demand for Teradyne's current products?",
        "Electronics, semiconductor, and robotics products can be displaced by advanced substitutes, reducing demand and prices. Competitors continue to launch products with equal or better performance, and industry consolidation can weaken Teradyne's position.",
        ("txt_01d5857a2e824f92baad42f1", "txt_a869f6bcea42a6c5fc83eb28"),
    ),
    CaseSpec(
        "SYM",
        "ret_sym_single_01",
        QuestionType.single_fact,
        "How did Symbotic's fiscal-2025 revenue change, including Systems and recurring service categories?",
        "Total revenue rose 26% to $2.247 billion. Systems revenue rose 24%, software maintenance and support rose 109%, and operations services rose 44%.",
        ("txt_b062b8f1151ea215fab6bf1f",),
    ),
    CaseSpec(
        "SYM",
        "ret_sym_multi_01",
        QuestionType.multi_hop,
        "What do Symbotic's Walmart agreement and liquidity disclosures show about long-lived customer obligations and cash funding?",
        "The Walmart arrangement includes implementation economics, at least 15 years of software support, spare-parts terms, and possible royalties. Symbotic says customer payments at system-contract inception and continuation are a principal liquidity source.",
        ("txt_0bedeacf01efd49b3cfd66af", "txt_41b3179ebcbc1102dbc3a938"),
    ),
    CaseSpec(
        "SYM",
        "ret_sym_multi_02",
        QuestionType.multi_hop,
        "What control-remediation and regulatory-compliance burdens does Symbotic disclose?",
        "Management is implementing and testing controls to remediate material weaknesses but may not do so promptly. Symbotic also faces worker-safety and privacy rules and cannot guarantee its compliance program will prevent violations or fines.",
        ("txt_2eff98da644c17f71f93da7b", "txt_bf9df135ee72ff77720bf2c5"),
    ),
    CaseSpec(
        "SYM",
        "ret_sym_adversarial_01",
        QuestionType.adversarial,
        "Does Symbotic say every new system or software launch will necessarily recover its development and customer-acquisition costs?",
        "No. Symbotic warns that new offerings may not be accepted, may raise acquisition or service costs, and may generate too little revenue to recover development and acquisition spending.",
        ("txt_0c268f81f643b0a323f8dd0e",),
        ("negation_comparison_trap", "paraphrase_mismatch"),
    ),
)


STRUCTURED_FACTS: dict[str, str] = {
    "AAPL": "fac_5e0bd2d3ce257d865900c4b8",
    "BDX": "fac_6614463312fa5cd9d1bf051a",
    "STZ": "fac_ad4ca61b86ab90da6fd7a761",
    "NKE": "fac_089309e570275033f9ae9222",
    "CVS": "fac_723c8ee5cfab97115a391244",
    "LYB": "fac_dc0c0acfd407999edd619216",
    "ISRG": "fac_d63d77f1d7bfcc86f69b8797",
    "ROK": "fac_0e38458f385e71b02e4332df",
    "TER": "fac_b0ac3bb9f3af539de67fb9b2",
    "SYM": "fac_8ee22b97d47fad72f19b444a",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, default=Path("evals/snapshots/sec-basket-v1.json"))
    parser.add_argument("--output", type=Path, default=Path("evals/golden/retrieval_v1.jsonl"))
    parser.add_argument("--database-url")
    return parser.parse_args()


def citation_for(evidence: Evidence, *, primary: bool) -> CitationReference:
    return CitationReference(
        evidence_id=evidence.evidence_id,
        source_id=evidence.source.source_id,
        accession=evidence.source.accession,
        form=evidence.source.form,
        filed_at=evidence.source.filed_at,
        section_path=tuple(getattr(evidence, "section_path", ())),
        page=getattr(evidence, "page", None),
        role=CitationRole.primary if primary else CitationRole.supporting,
    )


def structured_case(
    *,
    ticker: str,
    company_cik: str,
    snapshot_id: str,
    fact: FactEvidence,
) -> RetrievalEvalCase:
    period = (
        f"from {fact.period_start.isoformat()} through {fact.period_end.isoformat()}"
        if fact.period_start
        else f"as of {fact.period_end.isoformat()}"
    )
    label = fact.label or fact.concept
    return RetrievalEvalCase(
        case_id=f"ret_{ticker.lower()}_xbrl_01",
        snapshot_id=snapshot_id,
        ticker=ticker,
        company_cik=company_cik,
        question=f"For the period {period}, what did {ticker} report for {label}?",
        question_type=QuestionType.structured_xbrl,
        expected_answer=f"{ticker} reported {fact.value} {fact.unit} for {label} for the period {period}.",
        gold_evidence_ids=(fact.evidence_id,),
        citations=(citation_for(fact, primary=True),),
        structured_fact=StructuredFactReference(
            evidence_id=fact.evidence_id,
            taxonomy=fact.taxonomy,
            concept=fact.concept,
            value=fact.value,
            unit=fact.unit,
            period_end=fact.period_end,
            fiscal_period=fact.fiscal_period,
        ),
        reviewer_status=ReviewerStatus.source_verified,
        reviewer_notes="Provisional source-verified case; human approval pending.",
    )


def main() -> None:
    args = parse_args()
    settings = get_settings()
    snapshot = load_snapshot(args.snapshot)
    company_by_ticker = {company.ticker: company for company in snapshot.companies}
    required_ids = {evidence_id for spec in TEXT_CASES for evidence_id in spec.evidence_ids} | set(
        STRUCTURED_FACTS.values()
    )
    database = PostgresDatabase(args.database_url or settings.database_url)
    database.open()
    try:
        with database.pool.connection() as connection:
            rows = connection.execute(
                "SELECT evidence_id, body FROM evidence WHERE evidence_id = ANY(%s)",
                (sorted(required_ids),),
            ).fetchall()
        evidence_by_id = {
            str(row["evidence_id"]): _EVIDENCE_ADAPTER.validate_python(row["body"]) for row in rows
        }
        missing = sorted(required_ids - set(evidence_by_id))
        if missing:
            raise RuntimeError(f"missing curated evidence ids: {', '.join(missing)}")

        cases: list[RetrievalEvalCase] = []
        for spec in TEXT_CASES:
            company = company_by_ticker[spec.ticker]
            evidence = tuple(evidence_by_id[item] for item in spec.evidence_ids)
            cases.append(
                RetrievalEvalCase(
                    case_id=spec.case_id,
                    snapshot_id=snapshot.snapshot_id,
                    ticker=spec.ticker,
                    company_cik=company.company_cik,
                    question=spec.question,
                    question_type=spec.question_type,
                    expected_answer=spec.expected_answer,
                    gold_evidence_ids=spec.evidence_ids,
                    citations=tuple(
                        citation_for(item, primary=index == 0)
                        for index, item in enumerate(evidence)
                    ),
                    adversarial_tags=spec.adversarial_tags,
                    reviewer_status=ReviewerStatus.source_verified,
                    reviewer_notes="Provisional source-verified case; human approval pending.",
                )
            )
        for ticker in snapshot.tickers:
            company = company_by_ticker[ticker]
            fact = evidence_by_id[STRUCTURED_FACTS[ticker]]
            if not isinstance(fact, FactEvidence):
                raise TypeError(f"structured evidence for {ticker} is not a FactEvidence record")
            cases.append(
                structured_case(
                    ticker=ticker,
                    company_cik=company.company_cik,
                    snapshot_id=snapshot.snapshot_id,
                    fact=fact,
                )
            )

        report = validate_retrieval_manifest(cases, database=database, snapshot=snapshot)
        if not report.valid:
            raise RuntimeError("manifest validation failed: " + "; ".join(report.issues))
        cases.sort(key=lambda case: (snapshot.tickers.index(case.ticker), case.case_id))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        content = "\n".join(
            json.dumps(case.model_dump(mode="json"), separators=(",", ":")) for case in cases
        )
        args.output.write_text(content + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "output": str(args.output),
                    "snapshot_id": snapshot.snapshot_id,
                    "cases": len(cases),
                    "valid": report.valid,
                    "reviewer_status": "source_verified",
                    "provisional": True,
                },
                indent=2,
            )
        )
    finally:
        database.close()


if __name__ == "__main__":
    main()
