"""Membuat embedding dan mengindeks chunk NFCorpus ke ChromaDB."""

import argparse
from pathlib import Path
import time
from typing import Optional

import chromadb
from sentence_transformers import SentenceTransformer

from chunker import chunk_corpus
from config import CHROMA_DIR, ExperimentConfig, get_config
from dataset_loader import DEFAULT_DATASET_DIR, load_corpus


def build_index(
    config: ExperimentConfig,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    chroma_dir: Path = CHROMA_DIR,
    reset: bool = False,
    batch_size: int = 128,
) -> int:
    """Membuat atau memperbarui koleksi ChromaDB untuk konfigurasi tertentu."""
    start_time = time.time()
    documents = load_corpus(dataset_dir)
    chunks = chunk_corpus(
        documents,
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        include_title_in_chunk=config.include_title_in_chunk,
    )

    print(
        f"[{config.name}] Corpus: {len(documents)} dokumen -> {len(chunks)} chunks "
        f"(chunk_size={config.chunk_size}, overlap={config.chunk_overlap})"
    )

    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))

    if reset:
        existing = [c.name for c in client.list_collections()]
        if config.collection_name in existing:
            client.delete_collection(name=config.collection_name)
            print(f"[{config.name}] Koleksi lama '{config.collection_name}' dihapus.")

    collection = client.get_or_create_collection(
        name=config.collection_name,
        metadata={
            "hnsw:space": config.distance_metric,
            "model_name": config.model_name,
            "embedding_dim": config.embedding_dim,
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap,
            "normalize_embeddings": config.normalize_embeddings,
        },
    )

    if collection.count() == len(chunks) and not reset:
        print(
            f"[{config.name}] Koleksi '{config.collection_name}' sudah terindeks "
            f"({collection.count()} chunks). Gunakan --reset untuk membangun ulang."
        )
        return collection.count()

    print(f"[{config.name}] Memuat model embedding: {config.model_name} ...")
    model = SentenceTransformer(config.model_name)

    total = len(chunks)
    for start in range(0, total, batch_size):
        batch = chunks[start : start + batch_size]
        texts = [c.text for c in batch]
        ids = [c.chunk_id for c in batch]
        metadatas = [c.metadata for c in batch]

        embeddings = model.encode(
            texts,
            batch_size=64,
            normalize_embeddings=config.normalize_embeddings,
            show_progress_bar=False,
        ).tolist()

        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
        done = min(start + batch_size, total)
        if done % (batch_size * 5) == 0 or done == total:
            print(f"[{config.name}] Terindeks {done}/{total} chunks...")

    elapsed = time.time() - start_time
    print(
        f"[{config.name}] Selesai! Total di koleksi '{config.collection_name}': "
        f"{collection.count()} chunks dalam {elapsed:.1f} detik."
    )
    return collection.count()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Indeks dataset NFCorpus ke ChromaDB")
    parser.add_argument(
        "--config",
        type=str,
        default="chunk_120_minilm",
        help="Nama konfigurasi di src/config.py (atau 'all' untuk semua).",
    )
    parser.add_argument("--reset", action="store_true", help="Hapus dan bangun ulang indeks.")
    parser.add_argument("--batch-size", type=int, default=128, help="Ukuran batch upsert.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.config == "all":
        from config import CONFIGS

        for cfg in CONFIGS.values():
            build_index(cfg, reset=args.reset, batch_size=args.batch_size)
    else:
        cfg = get_config(args.config)
        build_index(cfg, reset=args.reset, batch_size=args.batch_size)
