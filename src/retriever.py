"""Pencarian semantik top-k, metadata filtering, dan mekanisme tidak ditemukan."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import chromadb
from sentence_transformers import SentenceTransformer

from config import CHROMA_DIR, ExperimentConfig, get_config


@dataclass
class RetrievalHit:
    rank: int
    chunk_id: str
    doc_id: str
    title: str
    url: str
    source_type: str
    chunk_index: int
    distance: float
    similarity: float
    snippet: str


@dataclass
class SearchResponse:
    query: str
    found: bool
    reason: str
    best_distance: Optional[float]
    threshold: float
    hits: List[RetrievalHit]


class VectorRetriever:
    """Retriever ChromaDB untuk pencarian top-k dengan metadata filter & threshold."""

    def __init__(
        self,
        config: ExperimentConfig,
        chroma_dir: Path = CHROMA_DIR,
        model: Optional[SentenceTransformer] = None,
    ) -> None:
        self.config = config
        self.client = chromadb.PersistentClient(path=str(chroma_dir))
        self.collection = self.client.get_collection(name=config.collection_name)
        self.model = model or SentenceTransformer(config.model_name)

    def search_chunks(
        self,
        query: str,
        top_k: int = 10,
        where: Optional[Dict[str, object]] = None,
        threshold: Optional[float] = None,
    ) -> SearchResponse:
        """Mencari potongan (chunk) paling relevan untuk satu query."""
        cleaned = query.strip()
        if not cleaned:
            return SearchResponse(
                query=query,
                found=False,
                reason="Query kosong tidak dapat diproses.",
                best_distance=None,
                threshold=threshold if threshold is not None else self.config.distance_threshold,
                hits=[],
            )

        active_threshold = (
            threshold if threshold is not None else self.config.distance_threshold
        )

        query_embedding = self.model.encode(
            [cleaned],
            normalize_embeddings=self.config.normalize_embeddings,
            show_progress_bar=False,
        ).tolist()

        query_kwargs: Dict[str, object] = {
            "query_embeddings": query_embedding,
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            query_kwargs["where"] = where

        raw = self.collection.query(**query_kwargs)
        ids = raw["ids"][0] if raw["ids"] else []
        docs = raw["documents"][0] if raw["documents"] else []
        metas = raw["metadatas"][0] if raw["metadatas"] else []
        dists = raw["distances"][0] if raw["distances"] else []

        if not ids:
            return SearchResponse(
                query=cleaned,
                found=False,
                reason="Tidak ada kandidat dokumen yang cocok dengan filter metadata.",
                best_distance=None,
                threshold=active_threshold,
                hits=[],
            )

        hits: List[RetrievalHit] = []
        for idx, (cid, doc_text, meta, dist) in enumerate(
            zip(ids, docs, metas, dists), start=1
        ):
            distance_val = float(dist)
            # Pada cosine distance ChromaDB, distance = 1 - cosine_similarity
            similarity_val = 1.0 - distance_val
            snippet = doc_text.replace("\n", " ").strip()
            if len(snippet) > 220:
                snippet = snippet[:217] + "..."
            hits.append(
                RetrievalHit(
                    rank=idx,
                    chunk_id=cid,
                    doc_id=str(meta.get("doc_id", "")),
                    title=str(meta.get("title", "")),
                    url=str(meta.get("url", "")),
                    source_type=str(meta.get("source_type", "")),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    distance=distance_val,
                    similarity=similarity_val,
                    snippet=snippet,
                )
            )

        best_dist = hits[0].distance
        if best_dist > active_threshold:
            return SearchResponse(
                query=cleaned,
                found=False,
                reason=(
                    f"Tidak ditemukan: jarak terdekat ({best_dist:.4f}) melebihi "
                    f"ambang batas ({active_threshold:.4f})."
                ),
                best_distance=best_dist,
                threshold=active_threshold,
                hits=[],
            )

        # Hanya simpan hit yang memenuhi threshold
        valid_hits = [h for h in hits if h.distance <= active_threshold]
        return SearchResponse(
            query=cleaned,
            found=True,
            reason="Ditemukan hasil relevan.",
            best_distance=best_dist,
            threshold=active_threshold,
            hits=valid_hits,
        )

    def rank_doc_ids(
        self,
        query: str,
        top_k_docs: int = 10,
        fetch_chunks: int = 40,
        where: Optional[Dict[str, object]] = None,
    ) -> List[Dict[str, object]]:
        """Mengagregasi hasil chunk menjadi peringkat dokumen unik (doc_id) untuk evaluasi."""
        query_embedding = self.model.encode(
            [query.strip()],
            normalize_embeddings=self.config.normalize_embeddings,
            show_progress_bar=False,
        ).tolist()

        query_kwargs: Dict[str, object] = {
            "query_embeddings": query_embedding,
            "n_results": fetch_chunks,
            "include": ["metadatas", "distances"],
        }
        if where:
            query_kwargs["where"] = where

        raw = self.collection.query(**query_kwargs)
        metas = raw["metadatas"][0] if raw["metadatas"] else []
        dists = raw["distances"][0] if raw["distances"] else []

        best_by_doc: Dict[str, Dict[str, object]] = {}
        for meta, dist in zip(metas, dists):
            doc_id = str(meta.get("doc_id", ""))
            d_val = float(dist)
            if doc_id not in best_by_doc or d_val < float(best_by_doc[doc_id]["distance"]):
                best_by_doc[doc_id] = {
                    "doc_id": doc_id,
                    "title": str(meta.get("title", "")),
                    "url": str(meta.get("url", "")),
                    "distance": d_val,
                    "similarity": 1.0 - d_val,
                }

        ranked = sorted(best_by_doc.values(), key=lambda x: float(x["distance"]))
        return ranked[:top_k_docs]


def print_search_response(resp: SearchResponse) -> None:
    print(f"\nQuery      : {resp.query}")
    print(f"Status     : {'DITEMUKAN' if resp.found else 'TIDAK DITEMUKAN'} ({resp.reason})")
    if resp.best_distance is not None:
        print(f"Best dist  : {resp.best_distance:.4f} (threshold={resp.threshold:.4f})")

    for h in resp.hits:
        print(
            f"\n  [{h.rank}] {h.doc_id} (chunk {h.chunk_index}) | "
            f"source={h.source_type} | dist={h.distance:.4f} | sim={h.similarity:.4f}"
        )
        print(f"      Judul  : {h.title}")
        print(f"      URL    : {h.url}")
        print(f"      Cuplikan: {h.snippet}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pencarian semantik NFCorpus")
    parser.add_argument("query", type=str, help="Pertanyaan pencarian")
    parser.add_argument("--config", type=str, default="chunk_120_minilm")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--source-type", type=str, default=None, help="Filter: pubmed | pmc")
    parser.add_argument("--threshold", type=float, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = get_config(args.config)
    retriever = VectorRetriever(cfg)
    where_filter = {"source_type": args.source_type} if args.source_type else None
    response = retriever.search_chunks(
        query=args.query,
        top_k=args.top_k,
        where=where_filter,
        threshold=args.threshold,
    )
    print_search_response(response)
