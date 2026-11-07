"""Advisory search: finds the official scam advisories that best match a description of a message.

Advisories live in data/advisories.csv, one row per advisory:
    title, text (how the scam works), advice (what to do), advice_origin ("source" if the advice
    is on the source page, "general" if it is general good practice), examples (typical scam
    messages, separated by " | "), genuine_examples (real messages on the same topic that are NOT
    scams, e.g. a genuine bank alert), source (link), scam_type, date

How a search works
1. Each advisory is split into passages: its summary, plus each example message on its own.
   Examples let a query that sounds like a scam message match a message-like passage, while
   the summary matches a query that describes the scam ("fake job asking for deposits").
2. Two scorers rank the passages, and an advisory gets the score of its best passage:
   - meaning ("embedding"): sentence-transformers turns text into vectors, so "parcel stuck,
     pay to release" matches "fee to redeliver your package". Model: SCAMLENS_EMBED_MODEL
     (default all-MiniLM-L6-v2), downloaded on first use.
   - words ("keyword"): TF-IDF, so exact names like DBS, SingPost or Telegram count strongly.
3. "hybrid" (the default) merges the two rankings with reciprocal rank fusion: an advisory
   ranked high by either scorer rises to the top.
4. Each result gets a 0-1 `score` and the whole search gets `match`: strong, weak or none.
   A match shows the message follows a known scam *pattern*; it is not proof by itself, because
   genuine messages are often about the same topic (a real "new payee added" bank alert reads a lot
   like the phishing version). So:
5. Genuine look-alikes are scored too. If the message is closer to any genuine example
   than to the advisory's scam passages, the match is capped at "weak" and the result says so
   (`closer_to_genuine`), and the agent should rely on the link and sender checks instead.

SCAMLENS_ADVISORY_SEARCH picks "hybrid", "embedding" or "keyword". If the embedding model
can't be loaded, the search falls back to keyword and says so in `note`.
"""
from __future__ import annotations

import csv
import math
import os
import re
import threading
from collections import Counter
from functools import lru_cache
from pathlib import Path

from .query_rewriter import analyze_and_rewrite_query, should_trigger_rewrite
from .vector_store import AdvisoryVectorStore

DATA = Path(__file__).resolve().parent.parent / "data" / "advisories.csv"
DEFAULT_MODEL = "all-MiniLM-L6-v2"
SNIPPET_CHARS = 400
RRF_K = 60  # standard reciprocal rank fusion constant

# score needed for a "strong" / "weak" match. Embedding cosine runs higher than TF-IDF cosine.
# Tune them with `python eval_advisories.py`, which prints the scores of right and wrong answers.
THRESHOLDS = {
    "embedding": (0.55, 0.35),
    "keyword": (0.35, 0.18),
}

_STOP = set("""a an and are as at be been but by can for from has have if in into is it its of on or
that the their them then there they this to was were when which who will with you your i me my we our
please here now""".split())


def _path() -> str:
    return os.getenv("SCAMLENS_ADVISORIES", str(DATA))


@lru_cache(maxsize=4)
def _load(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r.get("text", "").strip()]


@lru_cache(maxsize=4)
def _passages(path: str) -> tuple[list[str], list[int], list[str]]:
    """(passage texts, advisory index of each, what each passage is) for every advisory.
    Kinds: "summary", "example: <text>" (a scam message), "genuine: <text>" (a real look-alike)."""
    texts, owner, kind = [], [], []
    for i, r in enumerate(_load(path)):
        texts.append(f"{r['title']}. {r['text']}")
        owner.append(i)
        kind.append("summary")
        for ex in (r.get("examples") or "").split("|"):
            if ex.strip():
                texts.append(ex.strip())
                owner.append(i)
                kind.append(f"example: {ex.strip()}")
        for ex in (r.get("genuine_examples") or "").split("|"):
            if ex.strip():
                texts.append(ex.strip())
                owner.append(i)
                kind.append(f"genuine: {ex.strip()}")
    return texts, owner, kind


# ---- keyword scorer (TF-IDF, no dependencies) -------------------------------------

def _stem(w: str) -> str:
    """Crude suffix stripping so "liking", "likes" and "like" match."""
    for suffix in ("ing", "ed", "es", "s", "e"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            return w[: -len(suffix)]
    return w


def _words(text: str) -> list[str]:
    return [_stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP and len(w) > 1]


def _unit(v: dict) -> dict:
    norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
    return {w: x / norm for w, x in v.items()}


@lru_cache(maxsize=4)
def _tfidf_index(path: str):
    docs = [Counter(_words(t)) for t in _passages(path)[0]]
    df = Counter(w for d in docs for w in d)
    idf = {w: math.log((1 + len(docs)) / (1 + n)) + 1 for w, n in df.items()}
    return idf, [_unit({w: c * idf[w] for w, c in d.items()}) for d in docs]


def keyword_scores(query: str, path: str) -> list[float]:
    """TF-IDF cosine between the query and every passage."""
    idf, vecs = _tfidf_index(path)
    q = _unit({w: c * idf[w] for w, c in Counter(_words(query)).items() if w in idf})
    return [sum(x * d.get(w, 0.0) for w, x in q.items()) for d in vecs]


# ---- embedding scorer --------------------------------------------------------------

_model_lock = threading.Lock()  # the server warms the model up in a background thread


def _embedding_index(path: str, model_name: str):
    with _model_lock:  # so a search during warm-up waits instead of loading a second copy
        return _cached_embedding_index(path, model_name)


@lru_cache(maxsize=4)
def _cached_embedding_index(path: str, model_name: str):
    from sentence_transformers import SentenceTransformer  # optional dependency

    model = SentenceTransformer(model_name)
    return model, model.encode(_passages(path)[0], normalize_embeddings=True, show_progress_bar=False)


def warm_up() -> bool:
    """Load the embedding model now (e.g. when the server starts) so the first search isn't slow.
    Returns False if meaning-based search is off or unavailable; searches then use keywords."""
    if os.getenv("SCAMLENS_ADVISORY_SEARCH", "hybrid").lower() == "keyword":
        return False
    try:
        _embedding_index(_path(), os.getenv("SCAMLENS_EMBED_MODEL", DEFAULT_MODEL))
        return True
    except Exception:
        return False


def embedding_scores(query: str, path: str) -> list[float]:
    """Cosine similarity between the query's embedding and every passage's."""
    model, vecs = _embedding_index(path, os.getenv("SCAMLENS_EMBED_MODEL", DEFAULT_MODEL))
    q = model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
    return [float(x) for x in vecs @ q]


# ---- combining -------------------------------------------------------------------

def _best_per_advisory(scores: list[float], owner: list[int], n: int,
                       use: list[bool]) -> list[tuple[float, int]]:
    """For each advisory: (its best score among the passages marked in `use`, that passage's index)."""
    best = [(-1.0, -1)] * n
    for p, (s, a) in enumerate(zip(scores, owner)):
        if use[p] and s > best[a][0]:
            best[a] = (s, p)
    return best


def _ranks(best: list[tuple[float, int]]) -> list[int]:
    order = sorted(range(len(best)), key=lambda a: best[a][0], reverse=True)
    rank = [0] * len(best)
    for r, a in enumerate(order, start=1):
        rank[a] = r
    return rank


def _match(score: float, method: str) -> str:
    strong, weak = THRESHOLDS["embedding" if method in ("hybrid", "embedding") else "keyword"]
    return "strong" if score >= strong else "weak" if score >= weak else "none"


MEANING = {
    "strong": "The message closely follows a known scam pattern. Treat this as one warning sign and "
              "confirm it with the link, sender or payment checks; on its own it does not prove a scam.",
    "weak": "Partial resemblance only. Search again with more specific words, or rely on other checks.",
    "none": "No advisory covers this. That does not mean the message is safe; it may be a scam type "
            "not in the list yet.",
}


_store_lock = threading.Lock()
_vector_store: AdvisoryVectorStore | None = None


def _get_vector_store() -> AdvisoryVectorStore:
    global _vector_store
    with _store_lock:
        if _vector_store is None:
            _vector_store = AdvisoryVectorStore(csv_path=_path())
            _vector_store.build_from_csv()
        return _vector_store


def _single_search(query: str, k: int = 3) -> dict:
    if not query or not query.strip():
        return {"ok": False, "error": "No search query given"}
    path = _path()
    rows = _load(path)
    if not rows:
        return {"ok": False, "error": f"No advisories found in {path}"}
    _, owner, kind = _passages(path)
    is_scam = [not k.startswith("genuine:") for k in kind]
    is_genuine = [not x for x in is_scam]
    n = len(rows)

    method = os.getenv("SCAMLENS_ADVISORY_SEARCH", "hybrid").lower()
    note = None

    if method in ("chroma", "vector"):
        try:
            store = _get_vector_store()
            hits = store.query(query, n_results=15)
            advs, closest_gen = store.aggregate_advisories(hits, k=k)
            if not advs:
                return {"ok": True, "query": query, "method": method, "match": "none",
                        "what_the_match_means": MEANING["none"], "results": []}
            top_score = advs[0]["score"]
            match = _match(top_score, "embedding")
            if "closer_to_genuine" in advs[0] and match == "strong":
                match = "weak"
            out = {
                "ok": True,
                "query": query,
                "method": method,
                "match": match,
                "what_the_match_means": MEANING[match],
                "results": advs,
            }
            if "closer_to_genuine" in advs[0] and match != "none":
                out["warning"] = ("The message is closer to a genuine message of this kind than to the scam "
                                  "examples. Rely on the link and sender checks before calling it a scam.")
            return out
        except Exception as e:
            note = f"chromadb search unavailable ({type(e).__name__}); falling back to hybrid"
            method = "hybrid"

    emb_raw = None
    if method in ("hybrid", "embedding"):
        try:
            emb_raw = embedding_scores(query, path)
        except Exception as e:  # package missing or model can't download: still answer
            note = f"meaning-based search unavailable ({type(e).__name__}); used keyword search only"
            method = "keyword"
    kw_raw = keyword_scores(query, path) if method != "embedding" else None
    emb = _best_per_advisory(emb_raw, owner, n, is_scam) if method != "keyword" else None
    kw = _best_per_advisory(kw_raw, owner, n, is_scam) if kw_raw is not None else None
    # the score used for display and for the genuine look-alike comparison
    shown_raw = kw_raw if method == "keyword" else emb_raw
    # the closest genuine look-alike across all advisories (a real "new payee" alert is a genuine
    # look-alike for every bank phishing advisory, not only the one it is listed under)
    g_best = max(((x, p) for p, x in enumerate(shown_raw) if is_genuine[p]), default=(0.0, -1))

    if method == "hybrid":
        r_emb, r_kw = _ranks(emb), _ranks(kw)
        fused = [1 / (RRF_K + r_emb[a]) + 1 / (RRF_K + r_kw[a]) for a in range(len(rows))]
        order = sorted(range(len(rows)), key=lambda a: fused[a], reverse=True)
        shown = emb  # report the meaning score, which reads naturally from 0 to 1
    else:
        shown = emb if method == "embedding" else kw
        order = sorted(range(len(rows)), key=lambda a: shown[a][0], reverse=True)

    k = max(1, min(int(k), 5))
    results = []
    for a in order[:k]:
        score, passage = shown[a]
        r = rows[a]
        results.append({
            "title": r["title"],
            "snippet": r["text"][:SNIPPET_CHARS],
            "advice": r.get("advice", ""),
            "source": r["source"],
            "scam_type": r.get("scam_type", ""),
            "date": r.get("date", ""),
            "score": round(min(1.0, max(0.0, score)), 2),
            "matched_on": kind[passage] if passage >= 0 else "summary",
            "advice_origin": r.get("advice_origin", ""),
        })
        g_score, g_passage = g_best
        if g_passage >= 0 and g_score > 0 and g_score >= score:
            results[-1]["closer_to_genuine"] = kind[g_passage].split(": ", 1)[1]

    match = _match(results[0]["score"], method)
    if "closer_to_genuine" in results[0] and match == "strong":
        match = "weak"
    out = {"ok": True, "query": query, "method": method, "match": match,
           "what_the_match_means": MEANING[match], "results": results}
    if "closer_to_genuine" in results[0] and match != "none":
        out["warning"] = ("The message is closer to a genuine message of this kind than to the scam "
                          "examples. Rely on the link and sender checks before calling it a scam.")
    if note:
        out["note"] = note
    return out


def search_advisories(query: str, k: int = 3, allow_rewrite: bool = True) -> dict:
    """Agentic search for Singapore scam advisories with query rewriting on low confidence."""
    res = _single_search(query, k=k)
    if not res.get("ok") or not res.get("results"):
        return res

    top_score = res["results"][0]["score"]
    match = res.get("match", "none")

    if allow_rewrite and should_trigger_rewrite(top_score, match):
        rw = analyze_and_rewrite_query(query)
        if rw.was_rewritten:
            res_rw = _single_search(rw.rewritten_query, k=k)
            if res_rw.get("ok") and res_rw.get("results"):
                rw_top = res_rw["results"][0]["score"]
                rw_match = res_rw.get("match", "none")
                # Adopt rewrite if score improves or match confidence improves
                if rw_top > top_score or (rw_match == "strong" and match != "strong"):
                    res_rw["was_rewritten"] = True
                    res_rw["original_query"] = query
                    res_rw["rewritten_query"] = rw.rewritten_query
                    res_rw["rewrite_theme"] = rw.matched_theme
                    if rw.suggested_followup:
                        res_rw["suggested_query_rewrite"] = rw.suggested_followup
                    return res_rw
        res["was_rewritten"] = False
        if rw.suggested_followup:
            res["suggested_query_rewrite"] = rw.suggested_followup
    else:
        res["was_rewritten"] = False

    return res
