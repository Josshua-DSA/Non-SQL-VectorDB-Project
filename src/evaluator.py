"""Evaluasi retrieval NFCorpus terhadap qrels resmi (Langkah 7 & 8)."""

import argparse
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Sequence

import chromadb
from sentence_transformers import SentenceTransformer

from config import CHROMA_DIR, CONFIGS, ExperimentConfig, get_config
from dataset_loader import DEFAULT_DATASET_DIR, load_qrels, load_queries

BASE_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = BASE_DIR / "docs"


def precision_at_k(ranked_doc_ids: Sequence[str], rel_map: Dict[str, int], k: int) -> float:
    top_k = ranked_doc_ids[:k]
    if k <= 0:
        return 0.0
    hits = sum(1 for doc_id in top_k if rel_map.get(doc_id, 0) > 0)
    return hits / k


def recall_at_k(ranked_doc_ids: Sequence[str], rel_map: Dict[str, int], k: int) -> float:
    relevant_total = sum(1 for score in rel_map.values() if score > 0)
    if relevant_total == 0:
        return 0.0
    top_k = ranked_doc_ids[:k]
    hits = sum(1 for doc_id in top_k if rel_map.get(doc_id, 0) > 0)
    return hits / relevant_total


def mrr_at_k(ranked_doc_ids: Sequence[str], rel_map: Dict[str, int], k: int) -> float:
    for idx, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        if rel_map.get(doc_id, 0) > 0:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(ranked_doc_ids: Sequence[str], rel_map: Dict[str, int], k: int) -> float:
    """Menghitung nDCG@k dengan graded relevance (gain = 2^rel - 1)."""
    dcg = 0.0
    for idx, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        rel = rel_map.get(doc_id, 0)
        if rel > 0:
            dcg += (2**rel - 1) / math.log2(idx + 1)

    ideal_rels = sorted((s for s in rel_map.values() if s > 0), reverse=True)[:k]
    idcg = sum((2**rel - 1) / math.log2(idx + 1) for idx, rel in enumerate(ideal_rels, start=1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_config(
    config: ExperimentConfig,
    split: str = "test",
    ks: Sequence[int] = (5, 10),
    fetch_chunks: int = 100,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    chroma_dir: Path = CHROMA_DIR,
) -> Dict[str, object]:
    """Mengevaluasi satu konfigurasi pada split qrels resmi."""
    start_time = time.time()
    queries = load_queries(dataset_dir)
    qrels = load_qrels(split=split, dataset_dir=dataset_dir)

    eval_qids = [qid for qid in qrels.keys() if qid in queries]
    query_texts = [queries[qid]["text"] for qid in eval_qids]

    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_collection(name=config.collection_name)

    model = SentenceTransformer(config.model_name)
    query_embeddings = model.encode(
        query_texts,
        batch_size=64,
        normalize_embeddings=config.normalize_embeddings,
        show_progress_bar=False,
    ).tolist()

    max_k = max(ks)
    metric_sums: Dict[str, float] = {}
    for k in ks:
        for m in ("precision", "recall", "mrr", "ndcg"):
            metric_sums[f"{m}@{k}"] = 0.0

    per_query_records: List[Dict[str, object]] = []

    for qid, qtext, qemb in zip(eval_qids, query_texts, query_embeddings):
        raw = collection.query(
            query_embeddings=[qemb],
            n_results=fetch_chunks,
            include=["metadatas", "distances"],
        )
        metas = raw["metadatas"][0] if raw["metadatas"] else []
        dists = raw["distances"][0] if raw["distances"] else []

        # Agregasi chunk -> peringkat dokumen unik berdasarkan distance terkecil
        best_by_doc: Dict[str, Dict[str, object]] = {}
        for meta, dist in zip(metas, dists):
            doc_id = str(meta.get("doc_id", ""))
            d_val = float(dist)
            if doc_id not in best_by_doc or d_val < float(best_by_doc[doc_id]["distance"]):
                best_by_doc[doc_id] = {
                    "doc_id": doc_id,
                    "title": str(meta.get("title", "")),
                    "distance": d_val,
                }

        ranked_docs = sorted(best_by_doc.values(), key=lambda x: float(x["distance"]))[:max_k]
        ranked_ids = [str(d["doc_id"]) for d in ranked_docs]
        rel_map = qrels[qid]

        q_metrics: Dict[str, float] = {}
        for k in ks:
            p = precision_at_k(ranked_ids, rel_map, k)
            r = recall_at_k(ranked_ids, rel_map, k)
            m = mrr_at_k(ranked_ids, rel_map, k)
            n = ndcg_at_k(ranked_ids, rel_map, k)
            metric_sums[f"precision@{k}"] += p
            metric_sums[f"recall@{k}"] += r
            metric_sums[f"mrr@{k}"] += m
            metric_sums[f"ndcg@{k}"] += n
            q_metrics[f"precision@{k}"] = p
            q_metrics[f"recall@{k}"] = r
            q_metrics[f"mrr@{k}"] = m
            q_metrics[f"ndcg@{k}"] = n

        per_query_records.append(
            {
                "query_id": qid,
                "query_text": qtext,
                "num_relevant_in_qrels": sum(1 for v in rel_map.values() if v > 0),
                "top_docs": [
                    {
                        "doc_id": d["doc_id"],
                        "title": d["title"],
                        "distance": round(float(d["distance"]), 4),
                        "qrel_score": rel_map.get(str(d["doc_id"]), 0),
                    }
                    for d in ranked_docs[:5]
                ],
                "metrics": {k_name: round(v, 4) for k_name, v in q_metrics.items()},
            }
        )

    n_queries = len(eval_qids)
    avg_metrics = {k_name: round(val / n_queries, 4) for k_name, val in metric_sums.items()}
    elapsed = round(time.time() - start_time, 2)

    # Ambil contoh terbaik dan contoh kegagalan (ndcg@10 terendah / recall@10 == 0)
    sorted_by_ndcg = sorted(per_query_records, key=lambda r: r["metrics"][f"ndcg@{max_k}"])
    failures = [r for r in sorted_by_ndcg if r["metrics"][f"recall@{max_k}"] == 0.0][:3]
    if not failures:
        failures = sorted_by_ndcg[:3]
    successes = sorted(
        per_query_records, key=lambda r: r["metrics"][f"ndcg@{max_k}"], reverse=True
    )[:3]

    return {
        "config": {
            "name": config.name,
            "model_name": config.model_name,
            "embedding_dim": config.embedding_dim,
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap,
            "normalize_embeddings": config.normalize_embeddings,
            "distance_metric": config.distance_metric,
            "total_chunks_indexed": collection.count(),
        },
        "split": split,
        "num_queries": n_queries,
        "elapsed_seconds": elapsed,
        "metrics": avg_metrics,
        "sample_successes": successes,
        "sample_failures": failures,
    }


def write_reports(results: List[Dict[str, object]]) -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = DOCS_DIR / "evaluation_results.json"
    md_path = DOCS_DIR / "evaluation_results.md"

    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Hasil Evaluasi Retrieval BEIR — NFCorpus (Split `test`)",
        "",
        f"Evaluasi dilakukan secara konsisten pada **{results[0]['num_queries']} query resmi** di `qrels/test.tsv` tanpa kebocoran label relevansi ke corpus.",
        "",
        "## 1. Definisi Metrik",
        "",
        "- **Precision@k:** proporsi dokumen relevan (`score > 0`) di antara `k` dokumen teratas.",
        "- **Recall@k:** proporsi dokumen relevan yang berhasil ditemukan di `k` dokumen teratas dibanding total dokumen relevan pada `qrels`.",
        "- **MRR@k (Mean Reciprocal Rank):** rata-rata dari `1 / rank` dokumen relevan pertama pada `k` teratas (`0` jika tidak ada yang relevan).",
        "- **nDCG@k (Normalized Discounted Cumulative Gain):** mengukur kualitas peringkat dengan memperhitungkan tingkat relevansi bergradasi (`score` 1 dan 2 pada NFCorpus) melalui rumus `DCG@k = sum((2^rel - 1) / log2(i + 1))` dibagi `IDCG@k`.",
        "",
        "## 2. Perbandingan Konfigurasi",
        "",
        "| Konfigurasi | Model Embedding | Chunk / Overlap | Chunks | P@5 | R@5 | MRR@5 | nDCG@5 | P@10 | R@10 | MRR@10 | nDCG@10 | Waktu (s) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for res in results:
        c = res["config"]
        m = res["metrics"]
        lines.append(
            f"| `{c['name']}` | `{c['model_name'].split('/')[-1]}` | {c['chunk_size']} / {c['chunk_overlap']} | "
            f"{c['total_chunks_indexed']} | {m['precision@5']:.4f} | {m['recall@5']:.4f} | "
            f"{m['mrr@5']:.4f} | {m['ndcg@5']:.4f} | {m['precision@10']:.4f} | "
            f"{m['recall@10']:.4f} | {m['mrr@10']:.4f} | {m['ndcg@10']:.4f} | {res['elapsed_seconds']} |"
        )

    best_res = max(results, key=lambda r: r["metrics"]["ndcg@10"])
    lines.extend(
        [
            "",
            f"Konfigurasi terbaik berdasarkan **nDCG@10** adalah **`{best_res['config']['name']}`** "
            f"(`nDCG@10 = {best_res['metrics']['ndcg@10']:.4f}`, `Recall@10 = {best_res['metrics']['recall@10']:.4f}`, `MRR@10 = {best_res['metrics']['mrr@10']:.4f}`).",
            "",
            "## 3. Contoh Kasus Berhasil & Kegagalan (Konfigurasi Terbaik)",
            "",
            "### Contoh Berhasil (nDCG@10 Tertinggi)",
        ]
    )

    for item in best_res["sample_successes"]:
        top1 = item["top_docs"][0]
        lines.append(
            f"- **{item['query_id']}** — *\"{item['query_text']}\"* "
            f"(nDCG@10={item['metrics']['ndcg@10']:.4f}, P@5={item['metrics']['precision@5']:.4f}) → "
            f"Top-1: `{top1['doc_id']}` (qrel={top1['qrel_score']}, dist={top1['distance']}) — {top1['title']}"
        )

    lines.extend(["", "### Contoh Kegagalan (`Recall@10 = 0`)"])
    for item in best_res["sample_failures"]:
        top1 = item["top_docs"][0]
        lines.append(
            f"- **{item['query_id']}** — *\"{item['query_text']}\"* "
            f"(total relevan di qrels={item['num_relevant_in_qrels']}, Recall@10={item['metrics']['recall@10']:.4f}) → "
            f"Top-1: `{top1['doc_id']}` (qrel={top1['qrel_score']}, dist={top1['distance']}) — {top1['title']}"
        )

    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nLaporan evaluasi disimpan ke:\n  - {json_path}\n  - {md_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluasi retrieval NFCorpus")
    parser.add_argument(
        "--config",
        type=str,
        default="all",
        help="Nama konfigurasi atau 'all' untuk membandingkan semua.",
    )
    parser.add_argument("--split", type=str, default="test", choices=("train", "dev", "test"))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    target_configs = (
        list(CONFIGS.values()) if args.config == "all" else [get_config(args.config)]
    )

    all_results: List[Dict[str, object]] = []
    for cfg in target_configs:
        res = evaluate_config(cfg, split=args.split)
        all_results.append(res)
        print(f"\n[{cfg.name}] split={args.split} ({res['num_queries']} queries, {res['elapsed_seconds']}s):")
        for k_name, v in res["metrics"].items():
            print(f"  {k_name:14s}: {v:.4f}")

    write_reports(all_results)
