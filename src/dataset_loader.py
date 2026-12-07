"""Loader terpisah untuk corpus, queries, dan qrels dataset BEIR (NFCorpus)."""

import csv
import json
from pathlib import Path
from typing import Dict, List

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = BASE_DIR / "data" / "nfcorpus"


def load_corpus(dataset_dir: Path = DEFAULT_DATASET_DIR) -> List[dict]:
    """Memuat seluruh dokumen dari corpus.jsonl."""
    corpus_path = dataset_dir / "corpus.jsonl"
    documents: List[dict] = []
    with corpus_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                documents.append(json.loads(line))
    return documents


def load_queries(dataset_dir: Path = DEFAULT_DATASET_DIR) -> Dict[str, dict]:
    """Memuat seluruh query dari queries.jsonl sebagai dict keyed by _id."""
    queries_path = dataset_dir / "queries.jsonl"
    queries: Dict[str, dict] = {}
    with queries_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                queries[item["_id"]] = item
    return queries


def load_qrels(
    split: str = "test", dataset_dir: Path = DEFAULT_DATASET_DIR
) -> Dict[str, Dict[str, int]]:
    """Memuat label relevansi (qrels) untuk split tertentu secara terpisah.

    Returns:
        Mapping {query_id: {corpus_id: score}}.
    """
    qrels_path = dataset_dir / "qrels" / f"{split}.tsv"
    qrels: Dict[str, Dict[str, int]] = {}
    with qrels_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            qid = row["query-id"].strip()
            cid = row["corpus-id"].strip()
            score = int(row["score"])
            qrels.setdefault(qid, {})[cid] = score
    return qrels
