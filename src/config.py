"""Konfigurasi eksperimen chunking, embedding, dan vector database."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = BASE_DIR / "chroma_data"


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    collection_name: str
    model_name: str
    embedding_dim: int
    chunk_size: int
    chunk_overlap: int
    normalize_embeddings: bool = True
    distance_metric: str = "cosine"
    distance_threshold: float = 0.65
    include_title_in_chunk: bool = True


CONFIGS: Dict[str, ExperimentConfig] = {
    "chunk_120_minilm": ExperimentConfig(
        name="chunk_120_minilm",
        collection_name="nfcorpus_chunk120_minilm",
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        embedding_dim=384,
        chunk_size=120,
        chunk_overlap=20,
        normalize_embeddings=True,
        distance_metric="cosine",
        distance_threshold=0.65,
        include_title_in_chunk=True,
    ),
    "chunk_250_minilm": ExperimentConfig(
        name="chunk_250_minilm",
        collection_name="nfcorpus_chunk250_minilm",
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        embedding_dim=384,
        chunk_size=250,
        chunk_overlap=50,
        normalize_embeddings=True,
        distance_metric="cosine",
        distance_threshold=0.65,
        include_title_in_chunk=True,
    ),
    "chunk_250_multilingual": ExperimentConfig(
        name="chunk_250_multilingual",
        collection_name="nfcorpus_chunk250_multilingual",
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        embedding_dim=384,
        chunk_size=250,
        chunk_overlap=50,
        normalize_embeddings=True,
        distance_metric="cosine",
        distance_threshold=0.65,
        include_title_in_chunk=True,
    ),
}


def get_config(name: str) -> ExperimentConfig:
    if name not in CONFIGS:
        available = ", ".join(CONFIGS.keys())
        raise ValueError(f"Konfigurasi '{name}' tidak ditemukan. Pilihan: {available}")
    return CONFIGS[name]
