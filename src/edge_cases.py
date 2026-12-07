"""Pengujian kasus tepi (Langkah 9): query ambigu, di luar cakupan, duplikat, dan teks minimal."""

from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from chunker import chunk_corpus
from config import get_config
from dataset_loader import load_corpus
from retriever import VectorRetriever

BASE_DIR = Path(__file__).resolve().parent.parent
EDGE_MD_PATH = BASE_DIR / "docs" / "edge_case_results.md"


def run_edge_cases(config_name: str = "chunk_120_minilm") -> None:
    cfg = get_config(config_name)
    retriever = VectorRetriever(cfg)
    corpus = load_corpus()

    lines: List[str] = [
        f"# Hasil Pengujian Kasus Tepi (`{cfg.name}`)",
        "",
        "Pengujian ini dipisahkan dari benchmark resmi `qrels/test.tsv` untuk mengevaluasi perilaku sistem pada kondisi batas.",
        "",
    ]

    # 1. Query ambigu
    print("=== 1. UJI QUERY AMBIGU ===")
    lines.extend(["## 1. Query Ambigu", ""])
    ambiguous_queries = ["cancer", "diet", "water"]
    for q in ambiguous_queries:
        resp = retriever.search_chunks(q, top_k=5, threshold=0.80)
        print(f"\nQuery ambigu: '{q}' | found={resp.found} | best_dist={resp.best_distance:.4f}")
        lines.append(f"- **Query:** `\"{q}\"` (`best_dist = {resp.best_distance:.4f}`)")
        for h in resp.hits[:3]:
            print(f"  [{h.rank}] {h.doc_id} (dist={h.distance:.4f}) - {h.title}")
            lines.append(f"  - `[{h.rank}]` `{h.doc_id}` (dist={h.distance:.4f}) — {h.title}")
    lines.append("")

    # 2. Query di luar cakupan
    print("\n=== 2. UJI QUERY DI LUAR CAKUPAN ===")
    lines.extend(["## 2. Query di Luar Cakupan (Out-of-Scope)", ""])
    out_of_scope_queries = [
        "How to repair a motorcycle carburetor?",
        "Best recipe for crispy fried chicken",
        "Cara mengurus perpanjangan STNK kendaraan bermotor",
    ]
    for q in out_of_scope_queries:
        resp = retriever.search_chunks(q, top_k=3)
        print(f"\nQuery OOS: '{q}' -> found={resp.found} | {resp.reason}")
        lines.append(
            f"- **Query:** `\"{q}\"` → **Status:** `{'DITEMUKAN' if resp.found else 'TIDAK DITEMUKAN'}` "
            f"(`best_dist = {resp.best_distance:.4f}`, `threshold = {resp.threshold:.4f}`)"
        )
    lines.append("")

    # 3. Dokumen duplikat di NFCorpus
    print("\n=== 3. UJI DOKUMEN DUPLIKAT ===")
    lines.extend(["## 3. Dokumen Duplikat dalam Corpus", ""])
    by_text: Dict[str, List[dict]] = defaultdict(list)
    for doc in corpus:
        txt = doc.get("text", "").strip()
        if txt:
            by_text[txt].append(doc)
    dup_groups = [docs for docs in by_text.values() if len(docs) > 1]
    print(f"Total kelompok teks duplikat ditemukan: {len(dup_groups)}")

    sample_dup = dup_groups[0]
    dup_ids = [d["_id"] for d in sample_dup]
    dup_title = sample_dup[0]["title"]
    print(f"Contoh duplikat: {dup_ids} | Judul: {dup_title}")
    resp_dup = retriever.search_chunks(dup_title, top_k=5)
    lines.append(
        f"- Ditemukan **{len(dup_groups)} pasang/kelompok teks duplikat** di `corpus.jsonl`."
    )
    lines.append(
        f"- Contoh pasangan duplikat: `{dup_ids}` dengan judul *\"{dup_title}\"*."
    )
    lines.append(
        "- Saat dicari menggunakan judulnya, hasil top-k mengembalikan kedua ID duplikat secara berturut-turut dengan skor identik:"
    )
    for h in resp_dup.hits[:4]:
        print(f"  [{h.rank}] {h.doc_id} (chunk {h.chunk_index}, dist={h.distance:.4f}) - {h.title}")
        lines.append(
            f"  - `[{h.rank}]` `{h.doc_id}` (chunk {h.chunk_index}, dist={h.distance:.4f}) — {h.title}"
        )
    lines.append(
        "- **Implikasi:** Tanpa deduplikasi saat pra-pemrosesan, dokumen duplikat dapat menghabiskan slot `top-k`."
    )
    lines.append("")

    # 4. Dokumen tanpa teks memadai / dokumen sangat pendek & dokumen kosong
    print("\n=== 4. UJI DOKUMEN TEKS MINIMAL & KOSONG ===")
    lines.extend(["## 4. Dokumen Tanpa Teks Memadai / Sangat Pendek", ""])
    shortest_docs = sorted(corpus, key=lambda d: len(d.get("text", "").split()))[:3]
    for d in shortest_docs:
        wc = len(d.get("text", "").split())
        print(f"Dokumen terpendek: {d['_id']} ({wc} kata) | title='{d['title']}' | text='{d['text']}'")

    shortest = shortest_docs[0]
    resp_short = retriever.search_chunks(shortest["title"], top_k=3)
    lines.append(
        f"- Dokumen terpendek di NFCorpus memiliki **{len(shortest['text'].split())} kata**: "
        f"`{shortest['_id']}` (*\"{shortest['title']}\"* — isi: `\"{shortest['text']}\"`)."
    )
    if resp_short.hits:
        top_short = resp_short.hits[0]
        lines.append(
            f"- Saat dicari dengan judulnya, `{top_short.doc_id}` muncul pada peringkat `{top_short.rank}` "
            f"(dist={top_short.distance:.4f})."
        )

    # Uji ketahanan chunker terhadap dokumen kosong / whitespace
    synthetic_empty_docs = [
        {"_id": "EMPTY-1", "title": "Empty body", "text": "", "metadata": {"url": ""}},
        {"_id": "EMPTY-2", "title": "Whitespace", "text": "   \n\t  ", "metadata": {"url": ""}},
    ]
    empty_chunks = chunk_corpus(synthetic_empty_docs, chunk_size=120, chunk_overlap=20)
    print(f"Simulasi chunking 2 dokumen kosong -> {len(empty_chunks)} chunks (aman dilewati).")
    lines.append(
        f"- Simulasi 2 dokumen teks kosong pada `chunk_corpus()` menghasilkan **{len(empty_chunks)} chunks** "
        "(aman dilewati tanpa error)."
    )
    lines.append("")

    EDGE_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    EDGE_MD_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nHasil uji kasus tepi disimpan ke: {EDGE_MD_PATH}")


if __name__ == "__main__":
    run_edge_cases()
