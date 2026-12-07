"""Inspeksi struktur dan statistik dataset BEIR NFCorpus (Langkah 2 & 3)."""

from collections import Counter
from pathlib import Path
import statistics

from dataset_loader import DEFAULT_DATASET_DIR, load_corpus, load_qrels, load_queries

BASE_DIR = Path(__file__).resolve().parent.parent
STATS_MD_PATH = BASE_DIR / "docs" / "dataset_stats.md"


def inspect_nfcorpus(dataset_dir: Path = DEFAULT_DATASET_DIR) -> None:
    corpus = load_corpus(dataset_dir)
    queries = load_queries(dataset_dir)

    # Statistik corpus
    corpus_ids = [doc.get("_id", "") for doc in corpus]
    corpus_keys = sorted({k for doc in corpus for k in doc.keys()})
    metadata_keys = sorted(
        {k for doc in corpus for k in (doc.get("metadata") or {}).keys()}
    )

    empty_text_ids = [doc["_id"] for doc in corpus if not doc.get("text", "").strip()]
    short_text_ids = [
        doc["_id"] for doc in corpus if 0 < len(doc.get("text", "").strip()) < 50
    ]
    empty_title_ids = [doc["_id"] for doc in corpus if not doc.get("title", "").strip()]

    text_counts = Counter(doc.get("text", "").strip() for doc in corpus)
    duplicate_texts = sum(1 for txt, cnt in text_counts.items() if txt and cnt > 1)
    duplicate_text_rows = sum(cnt - 1 for txt, cnt in text_counts.items() if txt and cnt > 1)

    word_lengths = [len(doc.get("text", "").split()) for doc in corpus]
    char_lengths = [len(doc.get("text", "")) for doc in corpus]

    # Statistik queries
    query_keys = sorted({k for q in queries.values() for k in q.keys()})
    query_word_lengths = [len(q.get("text", "").split()) for q in queries.values()]

    # Statistik qrels per split
    split_stats = {}
    for split in ("train", "dev", "test"):
        qrels = load_qrels(split=split, dataset_dir=dataset_dir)
        total_pairs = sum(len(docs) for docs in qrels.values())
        score_dist = Counter(
            score for docs in qrels.values() for score in docs.values()
        )
        missing_qids = [qid for qid in qrels if qid not in queries]
        corpus_id_set = set(corpus_ids)
        missing_cids = sum(
            1 for docs in qrels.values() for cid in docs if cid not in corpus_id_set
        )
        split_stats[split] = {
            "unique_queries": len(qrels),
            "total_pairs": total_pairs,
            "score_dist": dict(sorted(score_dist.items())),
            "missing_qids": len(missing_qids),
            "missing_cids": missing_cids,
        }

    # Cetak ringkasan ke terminal
    print("=== STRUKTUR & STATISTIK DATASET BEIR NFCorpus ===")
    print(f"Lokasi dataset        : {dataset_dir}")
    print(f"Field corpus          : {corpus_keys} (metadata keys: {metadata_keys})")
    print(f"Jumlah dokumen corpus : {len(corpus)} (ID unik: {len(set(corpus_ids))})")
    print(f"Dokumen teks kosong   : {len(empty_text_ids)}")
    print(f"Dokumen teks < 50 char: {len(short_text_ids)}")
    print(f"Dokumen judul kosong  : {len(empty_title_ids)}")
    print(f"Teks duplikat         : {duplicate_texts} teks unik ({duplicate_text_rows} baris ekstra)")
    print(
        "Panjang teks (kata)   : "
        f"min={min(word_lengths)}, median={statistics.median(word_lengths):.0f}, "
        f"mean={statistics.mean(word_lengths):.1f}, max={max(word_lengths)}"
    )
    print(
        "Panjang teks (karakter): "
        f"min={min(char_lengths)}, median={statistics.median(char_lengths):.0f}, "
        f"mean={statistics.mean(char_lengths):.1f}, max={max(char_lengths)}"
    )
    print(f"\nField queries         : {query_keys}")
    print(f"Jumlah total queries  : {len(queries)}")
    print(
        "Panjang query (kata)  : "
        f"min={min(query_word_lengths)}, median={statistics.median(query_word_lengths):.0f}, "
        f"mean={statistics.mean(query_word_lengths):.1f}, max={max(query_word_lengths)}"
    )

    print("\nStatistik Qrels per Split:")
    for split, st in split_stats.items():
        print(
            f"  - {split:5s}: {st['unique_queries']} queries unik, "
            f"{st['total_pairs']} pasangan query-dokumen, "
            f"distribusi skor={st['score_dist']}, "
            f"missing_qids={st['missing_qids']}, missing_cids={st['missing_cids']}"
        )

    print("\nContoh 1 Dokumen Corpus:")
    sample_doc = corpus[0]
    print(f"  _id     : {sample_doc['_id']}")
    print(f"  title   : {sample_doc['title']}")
    print(f"  text    : {sample_doc['text'][:200]}...")
    print(f"  metadata: {sample_doc.get('metadata')}")

    sample_qid = next(iter(load_qrels("test", dataset_dir)))
    print("\nContoh 1 Query & Qrels (split=test):")
    print(f"  query_id: {sample_qid}")
    print(f"  text    : {queries[sample_qid]['text']}")
    print(f"  qrels   : {dict(list(load_qrels('test', dataset_dir)[sample_qid].items())[:5])}")

    # Simpan dokumentasi statistik ke docs/dataset_stats.md
    STATS_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    md_lines = [
        "# Statistik & Struktur Dataset BEIR — NFCorpus",
        "",
        "- **Sumber resmi:** `https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip`",
        "- **Dokumentasi BEIR:** `https://github.com/beir-cellar/beir`",
        "- **Split evaluasi resmi yang dipakai:** `test` (memastikan `qrels` terpisah dari proses retrieval)",
        "",
        "## 1. Struktur Berkas",
        "",
        f"- `corpus.jsonl`: field `{corpus_keys}`, `metadata` berisi `{metadata_keys}`",
        f"- `queries.jsonl`: field `{query_keys}`",
        "- `qrels/{train,dev,test}.tsv`: kolom `query-id`, `corpus-id`, `score`",
        "",
        "## 2. Ringkasan Statistik Corpus & Queries",
        "",
        "| Komponen | Nilai |",
        "| :--- | :--- |",
        f"| Jumlah dokumen (`corpus.jsonl`) | {len(corpus)} (ID unik: {len(set(corpus_ids))}) |",
        f"| Dokumen teks kosong | {len(empty_text_ids)} |",
        f"| Dokumen teks pendek (< 50 karakter) | {len(short_text_ids)} |",
        f"| Dokumen judul kosong | {len(empty_title_ids)} |",
        f"| Teks dokumen duplikat | {duplicate_texts} teks unik ({duplicate_text_rows} baris duplikat) |",
        f"| Panjang dokumen (kata) | min={min(word_lengths)}, median={statistics.median(word_lengths):.0f}, rata-rata={statistics.mean(word_lengths):.1f}, max={max(word_lengths)} |",
        f"| Panjang dokumen (karakter) | min={min(char_lengths)}, median={statistics.median(char_lengths):.0f}, rata-rata={statistics.mean(char_lengths):.1f}, max={max(char_lengths)} |",
        f"| Jumlah total queries (`queries.jsonl`) | {len(queries)} |",
        f"| Panjang query (kata) | min={min(query_word_lengths)}, median={statistics.median(query_word_lengths):.0f}, rata-rata={statistics.mean(query_word_lengths):.1f}, max={max(query_word_lengths)} |",
        "",
        "## 3. Ringkasan Statistik Qrels per Split",
        "",
        "| Split | Query Unik | Pasangan Query-Dokumen | Distribusi Skor Relevansi |",
        "| :--- | :---: | :---: | :--- |",
    ]
    for split, st in split_stats.items():
        md_lines.append(
            f"| `{split}` | {st['unique_queries']} | {st['total_pairs']} | `{st['score_dist']}` |"
        )
    md_lines.append("")
    STATS_MD_PATH.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"\nRingkasan disimpan ke: {STATS_MD_PATH}")


if __name__ == "__main__":
    inspect_nfcorpus()
