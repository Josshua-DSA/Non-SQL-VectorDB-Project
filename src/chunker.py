"""Strategi parsing dan chunking dokumen NFCorpus dengan metadata asal."""

from dataclasses import dataclass
from typing import Dict, List


@dataclass
class DocumentChunk:
    chunk_id: str
    text: str
    metadata: Dict[str, object]


def extract_source_type(url: str) -> str:
    """Menentukan tipe sumber dari URL asli yang tersedia pada metadata corpus."""
    lowered = url.lower()
    if "/pmc" in lowered:
        return "pmc"
    if "/pubmed" in lowered:
        return "pubmed"
    return "other"


def split_words(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    """Memecah teks menjadi potongan berbasis jumlah kata dengan overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size harus > 0")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap harus >= 0 dan < chunk_size")

    words = text.split()
    if not words:
        return []

    if len(words) <= chunk_size:
        return [" ".join(words)]

    chunks: List[str] = []
    step = chunk_size - chunk_overlap
    for start in range(0, len(words), step):
        end = start + chunk_size
        chunk_words = words[start:end]
        if not chunk_words:
            break
        chunks.append(" ".join(chunk_words))
        if end >= len(words):
            break
    return chunks


def chunk_corpus(
    documents: List[dict],
    chunk_size: int,
    chunk_overlap: int,
    include_title_in_chunk: bool = True,
) -> List[DocumentChunk]:
    """Mengubah daftar dokumen BEIR menjadi list DocumentChunk.

    Catatan: qrels TIDAK pernah dimasukkan ke metadata agar tidak terjadi
    kebocoran informasi evaluasi.
    """
    all_chunks: List[DocumentChunk] = []

    for doc in documents:
        doc_id = str(doc.get("_id", "")).strip()
        title = str(doc.get("title", "")).strip()
        raw_text = str(doc.get("text", "")).strip()
        meta_raw = doc.get("metadata") or {}
        url = str(meta_raw.get("url", "")).strip()

        if not doc_id or not raw_text:
            continue

        body_chunks = split_words(raw_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        total_chunks = len(body_chunks)
        source_type = extract_source_type(url)

        for idx, chunk_body in enumerate(body_chunks):
            chunk_text = f"{title}\n\n{chunk_body}" if (include_title_in_chunk and title) else chunk_body
            chunk_id = f"{doc_id}__chunk_{idx}"
            all_chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    text=chunk_text,
                    metadata={
                        "doc_id": doc_id,
                        "title": title,
                        "url": url,
                        "source_type": source_type,
                        "source_dataset": "beir_nfcorpus",
                        "chunk_index": idx,
                        "total_chunks": total_chunks,
                        "word_count": len(chunk_body.split()),
                    },
                )
            )

    return all_chunks
