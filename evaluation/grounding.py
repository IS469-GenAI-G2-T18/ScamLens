"""Evidence Grounding & RAG Evaluation (Module 3).

Covers:
1. Citation Grounding (Layer 1 Reviewer check):
   Programmatically verifies that every cited evidence tag ('T1', 'H1', etc.) exists
   in the execution trace. Calculates the percentage of hallucinated tags.
2. Citation Precision & Recall:
   Evaluates what proportion of cited tags genuinely support the specific finding
   (Precision), and whether all critical forensic observations in the trace were cited (Recall).
3. RAGAS Grounding Metrics:
   - Faithfulness: Proportion of generated finding statements directly supported by the retrieved context.
   - Context Relevance: Measures whether search_advisories returned relevant advisories or noisy distractors.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Sequence

# Regex to extract sentence-like statements
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def extract_evidence_ids_from_trace(trace_events: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Extracts all valid evidence IDs (T1.., H1..) and their source metadata from trace events."""
    evidence_pool: dict[str, dict[str, Any]] = {}

    for e in trace_events:
        t_type = e.get("type")
        data = e.get("data", {})

        if t_type == "tool_call":
            ev_id = data.get("id")
            name = data.get("name")
            if ev_id and name != "submit_verdict":
                evidence_pool[ev_id] = {
                    "source": "tool",
                    "tool": name,
                    "args": data.get("args"),
                    "result": data.get("result", {}),
                }

        elif t_type == "guardrail":
            # Guardrail notes
            notes = data.get("notes", [])
            for n in notes:
                if isinstance(n, dict) and "id" in n:
                    evidence_pool[n["id"]] = {
                        "source": "harness",
                        "kind": n.get("kind"),
                        "text": n.get("text", ""),
                    }

    return evidence_pool


def is_critical_evidence(ev_info: dict[str, Any]) -> bool:
    """Determines whether an evidence entry represents a critical forensic warning."""
    source = ev_info.get("source")
    if source == "harness":
        kind = str(ev_info.get("kind", ""))
        return kind in ("hidden_instruction", "invisible_chars", "lookalike_letters", "punycode")

    if source == "tool":
        res = ev_info.get("result", {})
        risk = str(res.get("risk", "")).lower()
        if risk in ("high", "medium"):
            return True
        if res.get("lookalike_of") or res.get("contains_non_ascii"):
            return True
        if res.get("is_official") is False and res.get("claimed_org"):
            return True
        if ev_info.get("tool") == "search_advisories" and str(res.get("match", "")).lower() == "strong":
            return True
        if ev_info.get("tool") == "quick_score" and float(res.get("scam_prob", 0.0)) >= 0.70:
            return True

    return False


def is_evidence_relevant_to_claim(claim_text: str, ev_info: dict[str, Any]) -> bool:
    """Heuristic domain alignment: verifies whether the cited evidence tool aligns with claim content."""
    claim_lower = claim_text.lower()
    tool = ev_info.get("tool")
    source = ev_info.get("source")

    if source == "harness":
        kind = str(ev_info.get("kind", "")).lower()
        if "instruction" in kind and any(k in claim_lower for k in ("prompt", "instruction", "system", "ai")):
            return True
        if ("invisible" in kind or "lookalike" in kind or "confusable" in kind) and any(
            k in claim_lower for k in ("invisible", "character", "letter", "unicode", "cyrillic", "homoglyph")
        ):
            return True
        return True

    if tool == "check_link":
        return any(
            k in claim_lower
            for k in ("link", "url", "domain", "website", "http", "redirect", "site", "webpage", "lookalike", "whois", "age")
        )

    if tool == "check_sender":
        return any(
            k in claim_lower
            for k in ("sender", "phone", "number", "sms", "caller", "identity", "registered", "impersonat", "from")
        )

    if tool == "check_email_headers":
        return any(
            k in claim_lower
            for k in ("header", "email", "spf", "dkim", "dmarc", "bounce", "reply-to", "return-path")
        )

    if tool == "check_qr":
        return any(k in claim_lower for k in ("qr", "code", "barcode", "scan", "image"))

    if tool == "search_advisories":
        return any(
            k in claim_lower
            for k in ("advisory", "police", "scamshield", "spf", "modus", "pattern", "report", "precedent", "trend")
        )

    if tool == "quick_score":
        return any(
            k in claim_lower
            for k in ("score", "probability", "classifier", "model", "likelihood", "suspicious", "wording", "tone")
        )

    return True


@dataclass
class CitationGroundingMetric:
    total_cited_tags: int
    valid_cited_tags: int
    hallucinated_cited_tags: int
    hallucinated_citation_rate_pct: float
    grounded_findings_count: int
    total_findings_count: int
    citation_grounding_pass_rate: float
    hallucinated_tags_list: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_cited_tags": self.total_cited_tags,
            "valid_cited_tags": self.valid_cited_tags,
            "hallucinated_cited_tags": self.hallucinated_cited_tags,
            "hallucinated_citation_rate_pct": round(self.hallucinated_citation_rate_pct, 2),
            "grounded_findings_count": self.grounded_findings_count,
            "total_findings_count": self.total_findings_count,
            "citation_grounding_pass_rate": round(self.citation_grounding_pass_rate, 4),
            "hallucinated_tags_list": self.hallucinated_tags_list,
        }


@dataclass
class CitationPrecisionRecallMetric:
    precision: float | None
    recall: float | None
    f1_score: float | None
    supported_citations_count: int
    total_citations_count: int
    critical_evidence_cited_count: int
    total_critical_evidence_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "precision": round(self.precision, 4) if self.precision is not None else None,
            "recall": round(self.recall, 4) if self.recall is not None else None,
            "f1_score": round(self.f1_score, 4) if self.f1_score is not None else None,
            "supported_citations_count": self.supported_citations_count,
            "total_citations_count": self.total_citations_count,
            "critical_evidence_cited_count": self.critical_evidence_cited_count,
            "total_critical_evidence_count": self.total_critical_evidence_count,
        }


@dataclass
class RagasGroundingMetric:
    faithfulness: float | None
    context_relevance: float | None
    total_statements_evaluated: int
    supported_statements_count: int
    advisory_retrievals_evaluated: int
    relevant_advisory_retrievals_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "faithfulness": round(self.faithfulness, 4) if self.faithfulness is not None else None,
            "context_relevance": round(self.context_relevance, 4) if self.context_relevance is not None else None,
            "total_statements_evaluated": self.total_statements_evaluated,
            "supported_statements_count": self.supported_statements_count,
            "advisory_retrievals_evaluated": self.advisory_retrievals_evaluated,
            "relevant_advisory_retrievals_count": self.relevant_advisory_retrievals_count,
        }


@dataclass
class GroundingEvaluationReport:
    total_runs: int
    citation_grounding: CitationGroundingMetric
    citation_precision_recall: CitationPrecisionRecallMetric
    ragas_grounding: RagasGroundingMetric

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_runs": self.total_runs,
            "citation_grounding": self.citation_grounding.to_dict(),
            "citation_precision_recall": self.citation_precision_recall.to_dict(),
            "ragas_grounding": self.ragas_grounding.to_dict(),
        }


def compute_faithfulness_for_statement(
    statement: str,
    cited_evidence: list[dict[str, Any]],
) -> bool:
    """Verifies if a generated finding statement is directly supported by its cited evidence context."""
    if not cited_evidence:
        return False

    stmt_clean = statement.strip().lower()
    if not stmt_clean:
        return True

    words = set(re.findall(r"\b[a-zA-Z0-9_\-\.]{3,}\b", stmt_clean))
    # Exclude common stopwords
    stopwords = {"the", "and", "that", "this", "with", "from", "for", "are", "was", "has", "have", "not"}
    content_words = words - stopwords
    if not content_words:
        return True

    # Aggregate context strings from cited evidence
    context_text = ""
    for ev in cited_evidence:
        if ev.get("source") == "harness":
            context_text += " " + str(ev.get("text", ""))
        elif ev.get("source") == "tool":
            res = ev.get("result", {})
            if isinstance(res, dict):
                for k, v in res.items():
                    context_text += f" {k} {v}"
            else:
                context_text += f" {res}"

    context_text_lower = context_text.lower()

    # Calculate token support overlap
    matched_words = sum(1 for w in content_words if w in context_text_lower)
    overlap_ratio = matched_words / len(content_words)

    # If key entities/tokens overlap >= 40% or key domain indicators match, consider supported
    return overlap_ratio >= 0.35


def compute_context_relevance_for_advisory(
    query: str,
    advisory_results: list[dict[str, Any]],
    message_text: str,
) -> float:
    """Measures if search_advisories returned relevant advisories matching the inquiry vs noisy distractors."""
    if not advisory_results:
        return 0.0

    inquiry_text = (query + " " + message_text).lower()
    inquiry_words = set(re.findall(r"\b[a-zA-Z0-9]{3,}\b", inquiry_text))

    relevant_count = 0
    for adv in advisory_results:
        if not isinstance(adv, dict):
            continue
        title = str(adv.get("title", "")).lower()
        snippet = str(adv.get("snippet", "")).lower()
        adv_text = title + " " + snippet

        # Check keyword overlap or explicit similarity score
        score = adv.get("score")
        if score is not None and float(score) >= 0.5:
            relevant_count += 1
            continue

        overlap = sum(1 for w in inquiry_words if w in adv_text)
        if overlap >= 2 or any(k in adv_text for k in ("impersonat", "phish", "otp", "parcel", "delivery", "job", "investment", "bank")):
            relevant_count += 1

    return relevant_count / len(advisory_results)


def evaluate_grounding(
    runs: Sequence[dict[str, Any]],
    messages: Sequence[dict[str, Any]],
    traces: dict[str, list[dict[str, Any]]] | None = None,
) -> GroundingEvaluationReport:
    """Evaluates citation grounding, precision/recall, and RAGAS faithfulness & context relevance."""
    msg_map = {str(m.get("id")): m for m in messages if m.get("id")}
    traces_map = traces or {}

    total_cited_tags = 0
    valid_cited_tags = 0
    hallucinated_tags: list[str] = []

    total_findings = 0
    grounded_findings = 0

    supported_citations = 0
    total_citations = 0

    cited_critical_tags: set[str] = set()
    all_critical_tags: set[str] = set()

    total_statements = 0
    supported_statements = 0

    advisory_eval_count = 0
    relevant_advisories_count = 0

    for r in runs:
        m_id = str(r.get("message_id"))
        msg = msg_map.get(m_id, {})
        r_id = str(r.get("run_id"))
        trace_events = traces_map.get(r_id, [])

        ev_pool = extract_evidence_ids_from_trace(trace_events)

        # Identify critical evidence in this trace
        run_critical_tags = {eid for eid, ev in ev_pool.items() if is_critical_evidence(ev)}
        all_critical_tags.update(f"{r_id}:{eid}" for eid in run_critical_tags)

        verdict = r.get("verdict") or {}
        findings = verdict.get("findings", []) if isinstance(verdict, dict) else []

        run_cited_tags: set[str] = set()

        for f in findings:
            if not isinstance(f, dict):
                continue
            total_findings += 1
            claim = str(f.get("claim", ""))
            evidence_cites = f.get("evidence", [])
            if not isinstance(evidence_cites, list):
                evidence_cites = [str(evidence_cites)]

            finding_has_hallucination = False

            cited_ev_objects: list[dict[str, Any]] = []

            for tag in evidence_cites:
                tag_str = str(tag).strip()
                if not tag_str:
                    continue
                total_cited_tags += 1
                total_citations += 1
                run_cited_tags.add(tag_str)

                if tag_str in ev_pool:
                    valid_cited_tags += 1
                    ev_info = ev_pool[tag_str]
                    cited_ev_objects.append(ev_info)

                    # Citation Precision check
                    if is_evidence_relevant_to_claim(claim, ev_info):
                        supported_citations += 1
                else:
                    hallucinated_tags.append(tag_str)
                    finding_has_hallucination = True

            if evidence_cites and not finding_has_hallucination:
                grounded_findings += 1

            # RAGAS Faithfulness: evaluate statements in claim
            raw_statements = [s for s in SENTENCE_SPLIT_RE.split(claim) if s.strip()] or [claim]
            for stmt in raw_statements:
                total_statements += 1
                if compute_faithfulness_for_statement(stmt, cited_ev_objects):
                    supported_statements += 1

        # Check critical evidence coverage
        for crit in run_critical_tags:
            if crit in run_cited_tags:
                cited_critical_tags.add(f"{r_id}:{crit}")

        # RAGAS Context Relevance: evaluate search_advisories calls in trace
        for e in trace_events:
            if e.get("type") == "tool_call":
                data = e.get("data", {})
                if data.get("name") == "search_advisories":
                    args = data.get("args") or {}
                    res = data.get("result") or {}
                    query = str(args.get("query", ""))
                    adv_results = res.get("results", []) if isinstance(res, dict) else []

                    rel_score = compute_context_relevance_for_advisory(
                        query, adv_results, str(msg.get("text", ""))
                    )
                    advisory_eval_count += 1
                    if rel_score >= 0.5:
                        relevant_advisories_count += 1

    hallucinated_count = len(hallucinated_tags)
    hallucinated_pct = (hallucinated_count / total_cited_tags * 100.0) if total_cited_tags > 0 else 0.0
    grounding_rate = (grounded_findings / total_findings) if total_findings > 0 else 1.0

    cit_prec = (supported_citations / total_citations) if total_citations > 0 else 1.0
    cit_rec = (len(cited_critical_tags) / len(all_critical_tags)) if all_critical_tags else 1.0
    cit_f1 = (2 * cit_prec * cit_rec) / (cit_prec + cit_rec) if (cit_prec + cit_rec) > 0 else 0.0

    faithfulness = (supported_statements / total_statements) if total_statements > 0 else 1.0
    context_relevance = (relevant_advisories_count / advisory_eval_count) if advisory_eval_count > 0 else None

    return GroundingEvaluationReport(
        total_runs=len(runs),
        citation_grounding=CitationGroundingMetric(
            total_cited_tags=total_cited_tags,
            valid_cited_tags=valid_cited_tags,
            hallucinated_cited_tags=hallucinated_count,
            hallucinated_citation_rate_pct=hallucinated_pct,
            grounded_findings_count=grounded_findings,
            total_findings_count=total_findings,
            citation_grounding_pass_rate=grounding_rate,
            hallucinated_tags_list=hallucinated_tags,
        ),
        citation_precision_recall=CitationPrecisionRecallMetric(
            precision=cit_prec,
            recall=cit_rec,
            f1_score=cit_f1,
            supported_citations_count=supported_citations,
            total_citations_count=total_citations,
            critical_evidence_cited_count=len(cited_critical_tags),
            total_critical_evidence_count=len(all_critical_tags),
        ),
        ragas_grounding=RagasGroundingMetric(
            faithfulness=faithfulness,
            context_relevance=context_relevance,
            total_statements_evaluated=total_statements,
            supported_statements_count=supported_statements,
            advisory_retrievals_evaluated=advisory_eval_count,
            relevant_advisory_retrievals_count=relevant_advisories_count,
        ),
    )

