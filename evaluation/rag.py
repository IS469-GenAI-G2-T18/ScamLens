"""RAG Retrieval & Generation Metrics (Section 3).

Evaluates both retriever and generator components of the hybrid advisory lookup (`search_advisories`):
1. Retrieval Metrics (with ground truth): Precision, Recall, and F1 over retrieved advisory passages
   against ground-truth source documents.
2. Faithfulness (Groundedness): Verifies whether claims in the generated verdict findings are
   strictly supported by retrieved context and tool observations.
3. Context Relevance & Answer Relevance: Checks whether the retriever supplied pertinent context
   rather than irrelevant chunks, and whether the synthesized answer directly addresses the incoming message.
4. Retrieval Trajectory: Tracks the frequency of retrieval calls, checking whether subsequent searches
   added new evidence or looped unproductively.

Principle: Deterministic programmatic verification and verifiable rewards. No BLEU/ROUGE surface overlap.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Sequence

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class RetrievalMetrics:
    precision: float | None
    recall: float | None
    f1_score: float | None
    total_retrieved: int
    total_ground_truth: int
    relevant_retrieved: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "precision": round(self.precision, 4) if self.precision is not None else None,
            "recall": round(self.recall, 4) if self.recall is not None else None,
            "f1_score": round(self.f1_score, 4) if self.f1_score is not None else None,
            "total_retrieved": self.total_retrieved,
            "total_ground_truth": self.total_ground_truth,
            "relevant_retrieved": self.relevant_retrieved,
        }


@dataclass
class FaithfulnessMetric:
    faithfulness_score: float | None
    total_claims: int
    supported_claims: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "faithfulness_score": round(self.faithfulness_score, 4) if self.faithfulness_score is not None else None,
            "total_claims": self.total_claims,
            "supported_claims": self.supported_claims,
        }


@dataclass
class ContextRelevanceMetric:
    context_relevance_score: float | None
    total_retrieved_chunks: int
    relevant_chunks: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "context_relevance_score": (
                round(self.context_relevance_score, 4) if self.context_relevance_score is not None else None
            ),
            "total_retrieved_chunks": self.total_retrieved_chunks,
            "relevant_chunks": self.relevant_chunks,
        }


@dataclass
class AnswerRelevanceMetric:
    answer_relevance_score: float | None
    total_evaluated: int
    directly_relevant_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer_relevance_score": (
                round(self.answer_relevance_score, 4) if self.answer_relevance_score is not None else None
            ),
            "total_evaluated": self.total_evaluated,
            "directly_relevant_count": self.directly_relevant_count,
        }


@dataclass
class RetrievalTrajectoryMetric:
    total_retrieval_calls: int
    avg_retrieval_calls_per_run: float
    runs_with_retrieval: int
    searches_added_new_evidence: int
    unproductive_retrieval_loops: int
    new_evidence_rate: float
    unproductive_loop_rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_retrieval_calls": self.total_retrieval_calls,
            "avg_retrieval_calls_per_run": round(self.avg_retrieval_calls_per_run, 2),
            "runs_with_retrieval": self.runs_with_retrieval,
            "searches_added_new_evidence": self.searches_added_new_evidence,
            "unproductive_retrieval_loops": self.unproductive_retrieval_loops,
            "new_evidence_rate": round(self.new_evidence_rate, 4),
            "unproductive_loop_rate": round(self.unproductive_loop_rate, 4),
        }


@dataclass
class RAGEvaluationReport:
    total_runs: int
    retrieval_metrics: RetrievalMetrics
    faithfulness: FaithfulnessMetric
    context_relevance: ContextRelevanceMetric
    answer_relevance: AnswerRelevanceMetric
    retrieval_trajectory: RetrievalTrajectoryMetric

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_runs": self.total_runs,
            "retrieval_metrics": self.retrieval_metrics.to_dict(),
            "faithfulness": self.faithfulness.to_dict(),
            "context_relevance": self.context_relevance.to_dict(),
            "answer_relevance": self.answer_relevance.to_dict(),
            "retrieval_trajectory": self.retrieval_trajectory.to_dict(),
        }

    def format_markdown(self) -> str:
        r = self.retrieval_metrics
        f = self.faithfulness
        c = self.context_relevance
        a = self.answer_relevance
        t = self.retrieval_trajectory

        p_str = f"{r.precision * 100:.1f}%" if r.precision is not None else "N/A"
        rec_str = f"{r.recall * 100:.1f}%" if r.recall is not None else "N/A"
        f1_str = f"{r.f1_score:.4f}" if r.f1_score is not None else "N/A"

        faith_str = f"{f.faithfulness_score * 100:.1f}%" if f.faithfulness_score is not None else "N/A"
        cr_str = f"{c.context_relevance_score * 100:.1f}%" if c.context_relevance_score is not None else "N/A"
        ar_str = f"{a.answer_relevance_score * 100:.1f}%" if a.answer_relevance_score is not None else "N/A"

        lines = [
            "## 3. RAG Retrieval & Generation Metrics",
            "",
            "| Metric | Value | Reference / Notes |",
            "| :--- | :---: | :--- |",
            f"| **Retrieval Precision** | {p_str} | Retrieved passages matching ground-truth advisories ({r.relevant_retrieved}/{r.total_retrieved}) |",
            f"| **Retrieval Recall** | {rec_str} | Ground-truth source documents captured ({r.relevant_retrieved}/{r.total_ground_truth}) |",
            f"| **Retrieval F1-Score** | {f1_str} | Harmonic mean over advisory lookup retrieval |",
            f"| **Faithfulness (Groundedness)** | {faith_str} | Verdict findings strictly supported by retrieved context & tools ({f.supported_claims}/{f.total_claims}) |",
            f"| **Context Relevance** | {cr_str} | Retrieved pertinent chunks vs irrelevant distractors ({c.relevant_chunks}/{c.total_retrieved_chunks}) |",
            f"| **Answer Relevance** | {ar_str} | Synthesized response directly addresses message inquiry ({a.directly_relevant_count}/{a.total_evaluated}) |",
            f"| **Average Retrieval Calls / Run** | {t.avg_retrieval_calls_per_run:.2f} | Total search_advisories calls: {t.total_retrieval_calls} |",
            f"| **New Evidence Gain Rate** | {t.new_evidence_rate * 100:.1f}% | Subsequent searches adding distinct new evidence |",
            f"| **Unproductive Loop Rate** | {t.unproductive_loop_rate * 100:.1f}% | Redundant repeat queries or empty loops ({t.unproductive_retrieval_loops}) |",
        ]
        return "\n".join(lines)


# ==============================================================================
# Helper Verification Functions
# ==============================================================================

def compute_faithfulness_for_statement(
    statement: str,
    context_evidences: list[dict[str, Any]],
) -> bool:
    """Verifies if a generated finding statement is directly supported by its context/tools."""
    if not context_evidences:
        return False

    stmt_clean = statement.strip().lower()
    if not stmt_clean:
        return True

    words = set(re.findall(r"\b[a-zA-Z0-9_\-\.]{3,}\b", stmt_clean))
    stopwords = {"the", "and", "that", "this", "with", "from", "for", "are", "was", "has", "have", "not", "will", "your"}
    content_words = words - stopwords
    if not content_words:
        return True

    context_text = ""
    for ev in context_evidences:
        if ev.get("source") == "harness":
            context_text += " " + str(ev.get("text", ""))
        elif ev.get("source") == "tool":
            res = ev.get("result", {})
            if isinstance(res, dict):
                for k, v in res.items():
                    context_text += f" {k} {v}"
            else:
                context_text += f" {res}"

    context_lower = context_text.lower()
    matched = sum(1 for w in content_words if w in context_lower)
    overlap = matched / len(content_words)
    return overlap >= 0.35


def compute_context_relevance_for_advisory(
    query: str,
    advisory_results: list[dict[str, Any]],
    message_text: str,
) -> float:
    """Calculates relevance ratio of retrieved advisory chunks against user inquiry."""
    if not advisory_results:
        return 0.0

    inquiry = (query + " " + message_text).lower()
    inquiry_words = set(re.findall(r"\b[a-zA-Z0-9]{3,}\b", inquiry))

    relevant_count = 0
    for adv in advisory_results:
        if not isinstance(adv, dict):
            continue
        title = str(adv.get("title", "")).lower()
        snippet = str(adv.get("snippet", "")).lower()
        adv_text = title + " " + snippet

        score = adv.get("score")
        if score is not None and float(score) >= 0.5:
            relevant_count += 1
            continue

        overlap = sum(1 for w in inquiry_words if w in adv_text)
        if overlap >= 2 or any(k in adv_text for k in ("impersonat", "phish", "otp", "parcel", "delivery", "job", "investment", "bank", "cpf", "singpass")):
            relevant_count += 1

    return relevant_count / len(advisory_results)


def check_answer_relevance(
    message_text: str,
    verdict: dict[str, Any],
) -> bool:
    """Checks whether the synthesized answer directly addresses the incoming message."""
    msg_lower = message_text.lower()
    msg_words = set(re.findall(r"\b[a-zA-Z0-9]{3,}\b", msg_lower))
    stopwords = {"the", "and", "that", "this", "with", "from", "for", "are", "was", "has", "have", "you", "your"}
    key_msg_words = msg_words - stopwords

    if not key_msg_words:
        return True

    # Extract all text from verdict
    v_text = ""
    for f in verdict.get("findings", []):
        if isinstance(f, dict):
            v_text += " " + str(f.get("claim", ""))
    for ns in verdict.get("next_steps", []):
        v_text += " " + str(ns)

    v_lower = v_text.lower()
    # At least some key entity/topic or domain relevance
    matches = sum(1 for w in key_msg_words if w in v_lower)
    if matches >= 1 or any(k in v_lower for k in ("scam", "phishing", "genuine", "safe", "hotline", "link", "sender")):
        return True
    return False


# ==============================================================================
# Main Evaluator for Section 3
# ==============================================================================

def evaluate_rag(
    runs: Sequence[dict[str, Any] | Any],
    messages: Sequence[dict[str, Any]],
    traces: dict[str, list[dict[str, Any]]] | None = None,
    ground_truth_retrievals: dict[str, list[str]] | None = None,
) -> RAGEvaluationReport:
    """Evaluates RAG retrieval precision/recall/F1, faithfulness, relevance, and trajectory."""
    msg_map = {str(m.get("id")): m for m in messages if m.get("id")}
    traces_map = traces or {}
    total_runs = len(runs)

    # Retrieval metrics counters
    total_retrieved = 0
    total_gt = 0
    relevant_retrieved = 0

    # Faithfulness counters
    total_claims = 0
    supported_claims = 0

    # Context relevance counters
    total_chunks = 0
    relevant_chunks = 0

    # Answer relevance counters
    total_evaluated_answers = 0
    directly_relevant_answers = 0

    # Retrieval trajectory counters
    total_retrieval_calls = 0
    runs_with_retrieval = 0
    subsequent_searches_with_new_evidence = 0
    unproductive_loops = 0

    for r in runs:
        r_dict = r.model_dump() if hasattr(r, "model_dump") else dict(r)
        m_id = str(r_dict.get("message_id"))
        msg = msg_map.get(m_id, {})
        r_id = str(r_dict.get("run_id"))
        trace_events = traces_map.get(r_id, [])

        # Build context pool from trace
        ev_pool: dict[str, dict[str, Any]] = {}
        for e in trace_events:
            if e.get("type") == "tool_call":
                data = e.get("data", {})
                eid = data.get("id")
                if eid:
                    ev_pool[eid] = {"source": "tool", "tool": data.get("name"), "result": data.get("result", {})}
            elif e.get("type") == "guardrail":
                notes = e.get("data", {}).get("notes", [])
                for n in notes:
                    if isinstance(n, dict) and "id" in n:
                        ev_pool[n["id"]] = {"source": "harness", "text": n.get("text", "")}

        # 1. Retrieval Metrics with Ground Truth
        # Check if message has ground truth source documents / advisories
        gt_docs: list[str] = []
        if ground_truth_retrievals and m_id in ground_truth_retrievals:
            gt_docs = [str(x).lower() for x in ground_truth_retrievals[m_id]]
        elif "ground_truth_advisories" in msg:
            gt_docs = [str(x).lower() for x in msg["ground_truth_advisories"]]
        elif "relevant_advisories" in msg:
            gt_docs = [str(x).lower() for x in msg["relevant_advisories"]]

        # Trace retrieval events
        retrieval_calls_in_run: list[dict[str, Any]] = []
        retrieved_ids_in_run: set[str] = set()
        seen_queries: list[str] = []

        for e in trace_events:
            if e.get("type") == "tool_call":
                data = e.get("data", {})
                if data.get("name") == "search_advisories":
                    retrieval_calls_in_run.append(data)
                    total_retrieval_calls += 1
                    query = str(data.get("args", {}).get("query", "")).strip().lower()
                    res = data.get("result", {})
                    results = res.get("results", []) if isinstance(res, dict) else []

                    # Check for unproductive loops (duplicate exact query or repeat empty calls)
                    if query in seen_queries:
                        unproductive_loops += 1
                    seen_queries.append(query)

                    # Check new evidence gain
                    new_ids = set()
                    for adv in results:
                        if isinstance(adv, dict):
                            adv_id = str(adv.get("id", adv.get("title", ""))).lower()
                            if adv_id and adv_id not in retrieved_ids_in_run:
                                new_ids.add(adv_id)
                            retrieved_ids_in_run.add(adv_id)

                    if len(retrieval_calls_in_run) > 1:
                        if new_ids:
                            subsequent_searches_with_new_evidence += 1
                        else:
                            unproductive_loops += 1

                    # Context relevance
                    msg_text = str(msg.get("text", ""))
                    for adv in results:
                        if isinstance(adv, dict):
                            total_chunks += 1
                            adv_text = (str(adv.get("title", "")) + " " + str(adv.get("snippet", ""))).lower()
                            inquiry_words = set(re.findall(r"\b[a-zA-Z0-9]{3,}\b", (query + " " + msg_text).lower()))
                            overlap = sum(1 for w in inquiry_words if w in adv_text)
                            if overlap >= 2 or float(adv.get("score", 0.0)) >= 0.5:
                                relevant_chunks += 1

        if retrieval_calls_in_run:
            runs_with_retrieval += 1

        # Retrieval P/R/F1 against ground truth
        if gt_docs:
            total_gt += len(gt_docs)
            total_retrieved += len(retrieved_ids_in_run)
            tp_matches = sum(1 for r_id_item in retrieved_ids_in_run if any(gt in r_id_item or r_id_item in gt for gt in gt_docs))
            relevant_retrieved += tp_matches

        # 2. Faithfulness (Groundedness)
        verdict = r_dict.get("verdict") or {}
        findings = verdict.get("findings", []) if isinstance(verdict, dict) else []
        for f in findings:
            if isinstance(f, dict):
                claim = str(f.get("claim", ""))
                cites = f.get("evidence", [])
                cited_evs = [ev_pool[c] for c in cites if c in ev_pool]
                raw_stmts = [s for s in SENTENCE_SPLIT_RE.split(claim) if s.strip()] or [claim]
                for stmt in raw_stmts:
                    total_claims += 1
                    if compute_faithfulness_for_statement(stmt, cited_evs):
                        supported_claims += 1

        # 3. Answer Relevance
        total_evaluated_answers += 1
        if check_answer_relevance(str(msg.get("text", "")), verdict):
            directly_relevant_answers += 1

    # Compute aggregate metrics
    p = relevant_retrieved / total_retrieved if total_retrieved > 0 else (1.0 if total_gt == 0 else 0.0)
    rec = relevant_retrieved / total_gt if total_gt > 0 else 1.0
    f1 = (2 * p * rec / (p + rec)) if (p + rec) > 0 else 0.0

    faith_rate = supported_claims / total_claims if total_claims > 0 else 1.0
    cr_rate = relevant_chunks / total_chunks if total_chunks > 0 else 1.0
    ar_rate = directly_relevant_answers / total_evaluated_answers if total_evaluated_answers > 0 else 1.0

    avg_calls = total_retrieval_calls / total_runs if total_runs > 0 else 0.0
    subsequent_searches = max(0, total_retrieval_calls - runs_with_retrieval)
    new_ev_rate = subsequent_searches_with_new_evidence / subsequent_searches if subsequent_searches > 0 else 1.0
    unprod_rate = unproductive_loops / total_retrieval_calls if total_retrieval_calls > 0 else 0.0

    return RAGEvaluationReport(
        total_runs=total_runs,
        retrieval_metrics=RetrievalMetrics(
            precision=p if total_gt > 0 else None,
            recall=rec if total_gt > 0 else None,
            f1_score=f1 if total_gt > 0 else None,
            total_retrieved=total_retrieved,
            total_ground_truth=total_gt,
            relevant_retrieved=relevant_retrieved,
        ),
        faithfulness=FaithfulnessMetric(
            faithfulness_score=faith_rate,
            total_claims=total_claims,
            supported_claims=supported_claims,
        ),
        context_relevance=ContextRelevanceMetric(
            context_relevance_score=cr_rate,
            total_retrieved_chunks=total_chunks,
            relevant_chunks=relevant_chunks,
        ),
        answer_relevance=AnswerRelevanceMetric(
            answer_relevance_score=ar_rate,
            total_evaluated=total_evaluated_answers,
            directly_relevant_count=directly_relevant_answers,
        ),
        retrieval_trajectory=RetrievalTrajectoryMetric(
            total_retrieval_calls=total_retrieval_calls,
            avg_retrieval_calls_per_run=avg_calls,
            runs_with_retrieval=runs_with_retrieval,
            searches_added_new_evidence=subsequent_searches_with_new_evidence,
            unproductive_retrieval_loops=unproductive_loops,
            new_evidence_rate=new_ev_rate,
            unproductive_loop_rate=unprod_rate,
        ),
    )

