"""Hybrid retrieval engine: ChromaDB dense + BM25Okapi sparse + RRF + Cross-Encoder reranking."""

import re
import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import chromadb
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from backend.config import get_settings
from backend.storage import StorageManager
from backend.telemetry import StageTimings, measure_stage

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[-_][a-zA-Z0-9]+)*")
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def tokenize(text: str) -> List[str]:
    """Consistent tokenizer preserving hyphenated/underscored codes like ERR-429 and SEC-USB-04."""
    return _TOKEN_RE.findall(text.lower())


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    document_name: str
    department: str
    chunk_index: int
    section_heading: str
    page_number: Optional[int]
    source_locator: str
    text: str
    flagged_injection: bool
    dense_rank: Optional[int]
    dense_similarity: Optional[float]
    sparse_rank: Optional[int]
    sparse_score: Optional[float]
    rrf_score: float
    reranker_score: float


class HybridRetriever:
    """Manages embeddings, ChromaDB collection, BM25 index, RRF fusion, and Cross-Encoder reranking."""

    def __init__(
        self,
        storage: StorageManager,
        embedder: Optional[SentenceTransformer] = None,
        reranker: Optional[CrossEncoder] = None,
        chroma_client: Optional[Any] = None,
    ) -> None:
        self.storage = storage
        self.settings = get_settings()
        self._index_lock = threading.RLock()

        self._embedder = embedder
        self._reranker = reranker
        self._client = chroma_client or chromadb.PersistentClient(
            path=str(self.settings.chroma_path)
        )
        self._collection = self._client.get_or_create_collection(
            name="verirag_chunks",
            metadata={"hnsw:space": "cosine"},
        )

        # In-memory BM25 state rebuilt from ready SQLite chunks
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_chunks: List[Dict[str, Any]] = []

    def _get_embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            self._embedder = SentenceTransformer(self.settings.embedding_model)
        return self._embedder

    def _get_reranker(self) -> CrossEncoder:
        if self._reranker is None:
            self._reranker = CrossEncoder(self.settings.reranker_model)
        return self._reranker

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Embed document/sentence texts with normalization."""
        model = self._get_embedder()
        vecs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)

    def embed_query(self, query: str) -> List[float]:
        """Embed query with BGE retrieval instruction prefix when applicable."""
        model = self._get_embedder()
        q_text = (
            f"{_BGE_QUERY_PREFIX}{query}"
            if "bge" in self.settings.embedding_model.lower()
            else query
        )
        vec = model.encode([q_text], normalize_embeddings=True, show_progress_bar=False)[0]
        return vec.tolist()

    def rebuild_bm25(self) -> int:
        """Rebuild BM25 index from all ready chunks in SQLite."""
        with self._index_lock:
            chunks = self.storage.get_ready_chunks()
            self._bm25_chunks = chunks
            if chunks:
                corpus_tokens = [tokenize(c["text"]) for c in chunks]
                self._bm25 = BM25Okapi(corpus_tokens)
            else:
                self._bm25 = None
            return len(chunks)

    def reconcile_indexes(self) -> Dict[str, int]:
        """Reconcile ChromaDB vectors and BM25 against SQLite ready documents on startup."""
        with self._index_lock:
            ready_chunks = self.storage.get_ready_chunks()
            ready_by_id = {c["chunk_id"]: c for c in ready_chunks}

            existing = self._collection.get(include=[])
            existing_ids = set(existing.get("ids", []))

            missing_ids = [cid for cid in ready_by_id if cid not in existing_ids]
            orphaned_ids = [cid for cid in existing_ids if cid not in ready_by_id]

            if orphaned_ids:
                self._collection.delete(ids=orphaned_ids)

            if missing_ids:
                missing_chunks = [ready_by_id[cid] for cid in missing_ids]
                self.upsert_chunks(missing_chunks)

            bm25_count = self.rebuild_bm25()
            return {
                "ready_chunks": len(ready_chunks),
                "rebuilt_vectors": len(missing_ids),
                "removed_orphans": len(orphaned_ids),
                "bm25_chunks": bm25_count,
            }

    def upsert_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        """Embed and upsert chunks into ChromaDB using scalar metadata only (no nulls)."""
        if not chunks:
            return
        with self._index_lock:
            texts = [c["text"] for c in chunks]
            embeddings = self.embed_texts(texts).tolist()
            ids = [c["chunk_id"] for c in chunks]
            metadatas = []
            for c in chunks:
                meta: Dict[str, Any] = {
                    "document_id": str(c["document_id"]),
                    "document_name": str(c["document_name"]),
                    "department": str(c["department"]),
                    "chunk_index": int(c["chunk_index"]),
                    "section_heading": str(c["section_heading"]),
                    "source_locator": str(c["source_locator"]),
                }
                if c.get("page_number") is not None:
                    meta["page_number"] = int(c["page_number"])
                metadatas.append(meta)

            self._collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
            )

    def delete_document_vectors(self, document_id: str) -> None:
        """Delete all vectors belonging to a document from ChromaDB."""
        with self._index_lock:
            self._collection.delete(where={"document_id": document_id})

    def _build_chroma_where(
        self,
        document_ids: Optional[List[str]],
        department: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        clauses: List[Dict[str, Any]] = []
        if document_ids:
            clauses.append({"document_id": {"$in": document_ids}})
        if department:
            clauses.append({"department": department})
        if not clauses:
            return None
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}

    def retrieve_branches(
        self,
        query: str,
        document_ids: Optional[List[str]] = None,
        department: Optional[str] = None,
        timings: Optional[StageTimings] = None,
    ) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Tuple[int, float]], Dict[str, Tuple[int, float]]]:
        """Execute filtered dense and sparse retrieval branches before fusion."""
        timings = timings or StageTimings()
        with self._index_lock:
            filtered_chunks = self.storage.get_ready_chunks(
                document_ids=document_ids, department=department
            )
            if not filtered_chunks:
                return {}, {}, {}

            chunk_map = {c["chunk_id"]: c for c in filtered_chunks}

            dense_hits: Dict[str, Tuple[int, float]] = {}
            with measure_stage() as t_dense:
                n_dense = min(self.settings.top_k_dense, len(filtered_chunks))
                where_filter = self._build_chroma_where(document_ids, department)
                q_vec = self.embed_query(query)
                res = self._collection.query(
                    query_embeddings=[q_vec],
                    n_results=n_dense,
                    where=where_filter,
                    include=["distances"],
                )
                ids_list = (res.get("ids") or [[]])[0]
                dist_list = (res.get("distances") or [[]])[0]
                for rank_idx, (cid, dist) in enumerate(zip(ids_list, dist_list), start=1):
                    if cid in chunk_map:
                        similarity = round(max(-1.0, min(1.0, 1.0 - float(dist))), 6)
                        dense_hits[cid] = (rank_idx, similarity)
            timings.dense_ms += t_dense["ms"]

            sparse_hits: Dict[str, Tuple[int, float]] = {}
            with measure_stage() as t_sparse:
                q_tokens = tokenize(query)
                if q_tokens and self._bm25 is not None:
                    if document_ids or department:
                        sub_tokens = [tokenize(c["text"]) for c in filtered_chunks]
                        sub_bm25 = BM25Okapi(sub_tokens)
                        scores = sub_bm25.get_scores(q_tokens)
                        target_chunks = filtered_chunks
                    else:
                        scores = self._bm25.get_scores(q_tokens)
                        target_chunks = self._bm25_chunks

                    scored_pairs = [
                        (target_chunks[i]["chunk_id"], float(scores[i]))
                        for i in range(len(target_chunks))
                        if float(scores[i]) > 0.0 and target_chunks[i]["chunk_id"] in chunk_map
                    ]
                    if not scored_pairs and len(target_chunks) <= 2:
                        q_set = set(q_tokens)
                        for ch in target_chunks:
                            if ch["chunk_id"] not in chunk_map:
                                continue
                            overlap = len(q_set & set(tokenize(ch["text"])))
                            if overlap > 0:
                                scored_pairs.append((ch["chunk_id"], float(overlap)))

                    scored_pairs.sort(key=lambda x: (-x[1], x[0]))
                    for rank_idx, (cid, sc) in enumerate(
                        scored_pairs[: self.settings.top_k_sparse], start=1
                    ):
                        sparse_hits[cid] = (rank_idx, round(sc, 6))
            timings.sparse_ms += t_sparse["ms"]

            return chunk_map, dense_hits, sparse_hits

    def fuse_candidates(
        self,
        dense_hits: Dict[str, Tuple[int, float]],
        sparse_hits: Dict[str, Tuple[int, float]],
        timings: Optional[StageTimings] = None,
    ) -> List[Tuple[str, float]]:
        """Fuse dense and sparse candidate ranks using RRF (k=60)."""
        timings = timings or StageTimings()
        with measure_stage() as t_fusion:
            candidate_ids = sorted(set(dense_hits.keys()) | set(sparse_hits.keys()))
            if not candidate_ids:
                return []
            fused: List[Tuple[str, float]] = []
            k = self.settings.rrf_k
            for cid in candidate_ids:
                score = 0.0
                if cid in dense_hits:
                    score += 1.0 / (k + dense_hits[cid][0])
                if cid in sparse_hits:
                    score += 1.0 / (k + sparse_hits[cid][0])
                fused.append((cid, round(score, 8)))
            fused.sort(key=lambda x: (-x[1], x[0]))
            top_fused = fused[: self.settings.top_k_dense]
        timings.fusion_ms += t_fusion["ms"]
        return top_fused

    def rerank_candidates(
        self,
        query: str,
        chunk_map: Dict[str, Dict[str, Any]],
        dense_hits: Dict[str, Tuple[int, float]],
        sparse_hits: Dict[str, Tuple[int, float]],
        top_fused: List[Tuple[str, float]],
        timings: Optional[StageTimings] = None,
    ) -> List[RetrievedChunk]:
        """Rerank top fused candidates with MiniLM cross-encoder."""
        timings = timings or StageTimings()
        if not top_fused:
            return []
        with measure_stage() as t_rerank:
            reranker = self._get_reranker()
            pairs = [(query, chunk_map[cid]["text"]) for cid, _ in top_fused]
            raw_scores = reranker.predict(pairs)
            reranked: List[RetrievedChunk] = []
            for (cid, rrf_sc), ce_sc in zip(top_fused, raw_scores):
                c = chunk_map[cid]
                d_rank, d_sim = dense_hits.get(cid, (None, None))
                s_rank, s_sc = sparse_hits.get(cid, (None, None))
                reranked.append(
                    RetrievedChunk(
                        chunk_id=cid,
                        document_id=c["document_id"],
                        document_name=c["document_name"],
                        department=c["department"],
                        chunk_index=c["chunk_index"],
                        section_heading=c["section_heading"],
                        page_number=c.get("page_number"),
                        source_locator=c["source_locator"],
                        text=c["text"],
                        flagged_injection=bool(c.get("flagged_injection")),
                        dense_rank=d_rank,
                        dense_similarity=d_sim,
                        sparse_rank=s_rank,
                        sparse_score=s_sc,
                        rrf_score=rrf_sc,
                        reranker_score=round(float(ce_sc), 6),
                    )
                )
            reranked.sort(key=lambda x: (-x.reranker_score, x.chunk_id))
        timings.rerank_ms += t_rerank["ms"]
        return reranked[: self.settings.top_k_rerank]

    def retrieve(
        self,
        query: str,
        document_ids: Optional[List[str]] = None,
        department: Optional[str] = None,
        timings: Optional[StageTimings] = None,
    ) -> List[RetrievedChunk]:
        """Run filtered dense + sparse retrieval, RRF fusion, and Cross-Encoder reranking."""
        timings = timings or StageTimings()
        chunk_map, dense_hits, sparse_hits = self.retrieve_branches(
            query=query, document_ids=document_ids, department=department, timings=timings
        )
        if not chunk_map:
            return []
        top_fused = self.fuse_candidates(dense_hits, sparse_hits, timings=timings)
        return self.rerank_candidates(
            query=query,
            chunk_map=chunk_map,
            dense_hits=dense_hits,
            sparse_hits=sparse_hits,
            top_fused=top_fused,
            timings=timings,
        )
