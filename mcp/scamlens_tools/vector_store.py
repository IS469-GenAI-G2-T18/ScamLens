"""Vector store layer for Singapore Police Force and ScamShield advisories (Member 3).

Embeds official scam advisories into a persistent ChromaDB vector store
(under `mcp/data/chroma_db/`) using all-MiniLM-L6-v2 embeddings.

Passages indexed per advisory:
1. Summary passage: title + full description of modus operandi.
2. Scam examples: realistic scam message templates and phishing text.
3. Genuine examples: real look-alike alerts (e.g. authentic DBS payee alert)
   used to detect and prevent false-positive classifications.
"""
from __future__ import annotations

import csv
import hashlib
import os
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_CSV = DATA_DIR / "advisories.csv"
DEFAULT_CHROMA_DIR = DATA_DIR / "chroma_db"
COLLECTION_NAME = "scamlens_advisories"
SNIPPET_CHARS = 400


def get_embedding_function():
    """Return an embedding function for ChromaDB (prefers SentenceTransformers, falls back to Chroma Default)."""
    try:
        from chromadb.utils import embedding_functions

        model_name = os.getenv("SCAMLENS_EMBED_MODEL", "all-MiniLM-L6-v2")
        return embedding_functions.SentenceTransformerEmbeddingFunction(model_name=model_name)
    except Exception:
        try:
            from chromadb.utils import embedding_functions

            return embedding_functions.DefaultEmbeddingFunction()
        except Exception:
            return None


class AdvisoryVectorStore:
    def __init__(
        self,
        persist_dir: str | Path | None = None,
        csv_path: str | Path | None = None,
        embedding_fn=None,
    ):
        self.persist_dir = Path(persist_dir or os.getenv("SCAMLENS_CHROMA_DIR", str(DEFAULT_CHROMA_DIR)))
        self.csv_path = Path(csv_path or os.getenv("SCAMLENS_ADVISORIES", str(DEFAULT_CSV)))
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        self._embedding_fn = embedding_fn or get_embedding_function()
        self._client = None
        self._collection = None

    @property
    def client(self):
        if self._client is None:
            import chromadb

            self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        return self._client

    @property
    def collection(self):
        if self._collection is None:
            # Cosine distance space: distance = 1 - cosine_similarity
            metadata = {"hnsw:space": "cosine"}
            kwargs: dict[str, Any] = {"name": COLLECTION_NAME, "metadata": metadata}
            if self._embedding_fn is not None:
                kwargs["embedding_function"] = self._embedding_fn

            self._collection = self.client.get_or_create_collection(**kwargs)
        return self._collection

    def _csv_hash(self) -> str:
        """Compute MD5 of source CSV to track if re-indexing is required."""
        if not self.csv_path.exists():
            return ""
        return hashlib.md5(self.csv_path.read_bytes()).hexdigest()

    def build_from_csv(self, force: bool = False) -> int:
        """Parse advisories CSV, split into passages, and populate the vector store.
        Returns the total number of passages indexed."""
        col = self.collection
        hash_file = self.persist_dir / "advisories_source.md5"
        curr_hash = self._csv_hash()
        last_hash = hash_file.read_text().strip() if hash_file.exists() else ""

        if not force and col.count() > 0 and curr_hash == last_hash:
            return col.count()

        if col.count() > 0:
            # Reset existing collection documents
            self.client.delete_collection(COLLECTION_NAME)
            self._collection = None
            col = self.collection

        with open(self.csv_path, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r.get("text", "").strip()]

        documents: list[str] = []
        ids: list[str] = []
        metadatas: list[dict[str, Any]] = []

        for adv_idx, r in enumerate(rows):
            title = r.get("title", "").strip()
            text = r.get("text", "").strip()
            advice = r.get("advice", "").strip()
            source = r.get("source", "").strip()
            scam_type = r.get("scam_type", "").strip()
            date = r.get("date", "").strip()
            advice_origin = r.get("advice_origin", "general").strip()
            snippet = text[:SNIPPET_CHARS]

            base_meta = {
                "advisory_id": int(adv_idx),
                "title": title,
                "snippet": snippet,
                "advice": advice,
                "source": source,
                "scam_type": scam_type,
                "date": date,
                "advice_origin": advice_origin,
            }

            # 1. Summary passage
            summary_doc = f"{title}. {text}"
            documents.append(summary_doc)
            ids.append(f"adv_{adv_idx}_sum")
            metadatas.append({**base_meta, "kind": "summary", "is_scam": True})

            # 2. Scam examples
            examples = [e.strip() for e in (r.get("examples") or "").split("|") if e.strip()]
            for ex_idx, ex in enumerate(examples):
                documents.append(ex)
                ids.append(f"adv_{adv_idx}_ex_{ex_idx}")
                metadatas.append({**base_meta, "kind": f"example: {ex}", "is_scam": True})

            # 3. Genuine look-alikes
            gen_examples = [g.strip() for g in (r.get("genuine_examples") or "").split("|") if g.strip()]
            for g_idx, g_ex in enumerate(gen_examples):
                documents.append(g_ex)
                ids.append(f"adv_{adv_idx}_gen_{g_idx}")
                metadatas.append({**base_meta, "kind": f"genuine: {g_ex}", "is_scam": False})

        if documents:
            col.add(documents=documents, ids=ids, metadatas=metadatas)

        hash_file.write_text(curr_hash)
        return len(documents)

    def query(
        self,
        query_text: str,
        n_results: int = 15,
        is_scam: bool | None = None,
    ) -> list[dict[str, Any]]:
        """Query ChromaDB and return passage-level hits with similarity scores in [0, 1]."""
        col = self.collection
        if col.count() == 0:
            self.build_from_csv()

        total = col.count()
        if total == 0:
            return []

        limit = min(n_results, total)
        where_filter = None
        if is_scam is not None:
            where_filter = {"is_scam": {"$eq": bool(is_scam)}}

        res = col.query(
            query_texts=[query_text],
            n_results=limit,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        hits: list[dict[str, Any]] = []
        if not res or not res["ids"] or not res["ids"][0]:
            return hits

        for doc_id, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
            # In cosine space: similarity = 1 - distance
            score = round(max(0.0, min(1.0, 1.0 - float(dist))), 4)
            hits.append({
                "id": doc_id,
                "text": doc,
                "score": score,
                "advisory_id": int(meta.get("advisory_id", -1)),
                "title": meta.get("title", ""),
                "snippet": meta.get("snippet", ""),
                "advice": meta.get("advice", ""),
                "source": meta.get("source", ""),
                "scam_type": meta.get("scam_type", ""),
                "date": meta.get("date", ""),
                "kind": meta.get("kind", "summary"),
                "is_scam": bool(meta.get("is_scam", True)),
                "advice_origin": meta.get("advice_origin", "general"),
            })

        return hits

    def aggregate_advisories(
        self,
        hits: list[dict[str, Any]],
        k: int = 3,
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        """Aggregate passage hits by advisory (taking the best scoring scam passage for each advisory)
        and compare against genuine look-alike passages.
        Returns: (ranked_advisories, closest_genuine_hit_if_any)."""
        best_per_adv: dict[int, dict[str, Any]] = {}
        closest_genuine: dict[str, Any] | None = None

        for hit in hits:
            if not hit["is_scam"]:
                if closest_genuine is None or hit["score"] > closest_genuine["score"]:
                    closest_genuine = hit
            else:
                adv_id = hit["advisory_id"]
                if adv_id not in best_per_adv or hit["score"] > best_per_adv[adv_id]["score"]:
                    best_per_adv[adv_id] = hit

        # Rank advisories by best scam passage score
        sorted_advisories = sorted(best_per_adv.values(), key=lambda h: h["score"], reverse=True)

        results = []
        for h in sorted_advisories[: max(1, min(k, 5))]:
            entry = {
                "title": h["title"],
                "snippet": h["snippet"],
                "advice": h["advice"],
                "source": h["source"],
                "scam_type": h["scam_type"],
                "date": h["date"],
                "score": round(h["score"], 2),
                "matched_on": h["kind"],
                "advice_origin": h["advice_origin"],
            }
            if closest_genuine and closest_genuine["score"] >= h["score"]:
                gen_text = closest_genuine["kind"].split(": ", 1)[-1]
                entry["closer_to_genuine"] = gen_text
            results.append(entry)

        return results, closest_genuine

    def count(self) -> int:
        return self.collection.count()

    def reset(self) -> None:
        try:
            self.client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
        self._collection = None
        hash_file = self.persist_dir / "advisories_source.md5"
        if hash_file.exists():
            hash_file.unlink()

