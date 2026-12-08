# Proyek Akhir — Pencarian Semantik dan Evaluasi Retrieval Berbasis Vector Database (BEIR NFCorpus)

Prototipe sistem pencarian semantik (*semantic search*) dan evaluasi *information retrieval* menggunakan **ChromaDB** dan **Sentence Transformers** pada dataset publik **BEIR — NFCorpus**.

> **Peringatan Penting:** Seluruh dokumen dalam dataset NFCorpus berasal dari literatur biomedis/nutrisi publik untuk keperluan benchmark *retrieval*. Hasil pencarian sistem ini **bukan nasihat medis** dan tidak boleh digunakan untuk diagnosis atau keputusan klinis.

---

## 1. Sumber Dataset, Versi, Lisensi, dan Sitasi

- **Dataset:** BEIR — NFCorpus (*Nutrition Facts Corpus*)
- **Tautan Resmi BEIR:** https://github.com/beir-cellar/beir
- **Tautan Hugging Face:** https://huggingface.co/datasets/BeIR/beir
- **Unduhan Langsung (`nfcorpus.zip`, 2.34 MB):** https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip
- **Lisensi:** Mengikuti lisensi benchmark BEIR / NFCorpus (penggunaan riset dan akademik non-komersial; rujuk repositori BEIR untuk detail lisensi tiap korpus).
- **Berkas Dataset yang Digunakan:**
  - `corpus.jsonl` (`6073.6 KB`): **3.633 dokumen** unik (`_id`, `title`, `text`, `metadata.url`), panjang 13–1.460 kata (median 224 kata).
  - `queries.jsonl` (`431.1 KB`): **3.237 query** berbahasa Inggris.
  - `qrels/train.tsv` (`2445.9 KB`): 2.590 query unik (110.575 pasangan).
  - `qrels/dev.tsv` (`252.2 KB`): 324 query unik (11.385 pasangan).
  - `qrels/test.tsv` (`273.0 KB`): **323 query unik** (12.334 pasangan, skor relevansi `1` dan `2`) — digunakan sebagai **split evaluasi resmi** dan dipisahkan sepenuhnya dari metadata corpus.

### Sitasi
- Thakur, N., Reimers, N., Rücklé, A., Srivastava, A., & Gurevych, I. (2021). *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models*. NeurIPS 2021 Datasets and Benchmarks Track.
- Boteva, V., Gholipour, D., Sokolov, A., & Riezler, S. (2016). *A Full-Text Learning to Rank Dataset for Medical Information Retrieval*. ECIR 2016.

---

## 2. Arsitektur & Diagram Pipeline

```mermaid
flowchart LR
    A["BEIR NFCorpus<br/>(corpus.jsonl)"] --> B["Parsing & Chunking<br/>(word window + title + metadata)"]
    B --> C["Embedding Model<br/>(SentenceTransformer, L2-norm)"]
    C --> D["Vector Store<br/>(ChromaDB, Cosine HNSW)"]
    Q["User Query /<br/>queries.jsonl"] --> C2["Query Embedding"]
    C2 --> D
    D --> E["Retrieval & Filtering<br/>(top-k, where filter, threshold 0.65)"]
    E --> F["Output Peringkat /<br/>Status Tidak Ditemukan"]
    E --> G["Evaluasi Retrieval<br/>(P@k, R@k, MRR@k, nDCG@k)"]
    QR["qrels/test.tsv<br/>(Terpisah)"] --> G
```

Alur ringkas:
`corpus.jsonl → chunking (word-based + overlap + metadata) → embedding (SentenceTransformer) → ChromaDB (cosine) → retrieval (top-k + metadata filter + threshold) → evaluasi terpisah terhadap qrels/test.tsv`

---

## 3. Struktur Proyek

```text
Proyek Akhir/
├── docs/
│   ├── dataset_stats.md          # Statistik corpus, queries, dan qrels
│   ├── evaluation_results.md     # Ringkasan tabel metrik & analisis kegagalan
│   ├── evaluation_results.json   # Data mentah evaluasi seluruh konfigurasi
│   └── edge_case_results.md      # Hasil pengujian kasus tepi (Langkah 9)
├── src/
│   ├── download_dataset.py       # Pengunduh dataset resmi nfcorpus.zip
│   ├── dataset_loader.py         # Loader terpisah corpus, queries, qrels
│   ├── inspect_dataset.py        # Inspeksi struktur & statistik dataset
│   ├── config.py                 # Definisi konfigurasi eksperimen
│   ├── chunker.py                # Sliding-window chunking + metadata sumber
│   ├── indexer.py                # Pembuat embedding & indeks ChromaDB
│   ├── retriever.py              # Pencarian top-k, metadata filter, & threshold
│   ├── evaluator.py              # Evaluasi metrik P@k, R@k, MRR@k, nDCG@k
│   └── edge_cases.py             # Uji query ambigu, OOS, duplikat, teks pendek
├── requirements.txt
├── proyek_akhir_05_vector_database.md
└── README.md
```

---

## 4. Konfigurasi Eksperimen

Seluruh konfigurasi didefinisikan di [`src/config.py`](src/config.py) dengan metrik jarak **Cosine** (`hnsw:space = "cosine"`), normalisasi vektor aktif (`normalize_embeddings = True`), penyertaan judul di tiap chunk (`include_title_in_chunk = True`), dan `distance_threshold = 0.65` untuk mekanisme *"tidak ditemukan"*.

| Nama Konfigurasi | Model Embedding | Dimensi | Chunk Size (kata) | Overlap (kata) | Total Chunks |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `chunk_120_minilm` | `sentence-transformers/all-MiniLM-L6-v2` | 384 | 120 | 20 | 9.158 |
| `chunk_250_minilm` | `sentence-transformers/all-MiniLM-L6-v2` | 384 | 250 | 50 | 4.808 |
| `chunk_250_multilingual` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 384 | 250 | 50 | 4.808 |

Metadata yang disimpan per chunk hanya berasal dari field `corpus.jsonl`: `doc_id`, `title`, `url`, `source_type` (`pubmed`/`pmc`/`other` dari URL), `source_dataset`, `chunk_index`, `total_chunks`, dan `word_count`. Label `qrels` **tidak pernah** dimasukkan ke indeks atau metadata.

---

## 5. Cara Menjalankan

```bash
# 1. Buat virtual environment & install dependensi
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Unduh dataset resmi BEIR NFCorpus
python src/download_dataset.py

# 3. Inspeksi struktur & statistik dataset
python src/inspect_dataset.py

# 4. Bangun indeks ChromaDB untuk seluruh konfigurasi
python src/indexer.py --config all

# 5. Contoh pencarian semantik, metadata filtering, & uji threshold
python src/retriever.py "Do Cholesterol Statin Drugs Cause Breast Cancer?" --config chunk_120_minilm --top-k 5
python src/retriever.py "Do Cholesterol Statin Drugs Cause Breast Cancer?" --config chunk_120_minilm --top-k 3 --source-type pmc
python src/retriever.py "How to repair a motorcycle carburetor?" --config chunk_120_minilm

# 6. Jalankan evaluasi benchmark resmi (split test: 323 queries)
python src/evaluator.py --config all --split test

# 7. Jalankan pengujian kasus tepi
python src/edge_cases.py
```

---

## 6. Hasil Evaluasi Retrieval (`qrels/test.tsv` — 323 Query)

| Konfigurasi | P@5 | R@5 | MRR@5 | nDCG@5 | P@10 | R@10 | MRR@10 | nDCG@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`chunk_120_minilm`** | **0.3071** | **0.1226** | **0.5246** | **0.3572** | **0.2399** | **0.1570** | **0.5314** | **0.3265** |
| `chunk_250_minilm` | 0.3046 | 0.1177 | 0.5056 | 0.3429 | **0.2406** | 0.1542 | 0.5108 | 0.3159 |
| `chunk_250_multilingual` | 0.2297 | 0.0788 | 0.3983 | 0.2546 | 0.1848 | 0.1011 | 0.4074 | 0.2357 |

Detail lengkap termasuk definisi matematis metrik, contoh hasil sukses, contoh kegagalan (`PLAIN-227`, `PLAIN-320`), dan hasil uji kasus tepi tersedia di [`docs/evaluation_results.md`](docs/evaluation_results.md) dan [`docs/edge_case_results.md`](docs/edge_case_results.md).

---

## 7. Keterbatasan Benchmark, Bias Domain, Privasi, dan Biaya Komputasi

1. **Keterbatasan Benchmark (`Incomplete Qrels` & Dominasi Keyword):**
   - Pada NFCorpus, tidak semua dokumen relevan di corpus dianotasi untuk setiap query (*incomplete relevance judgments*). Misalnya pada query `PLAIN-320` (*"Breast Cancer and Diet"*), sistem mengembalikan `MED-2437` (*"Diet and breast cancer: understanding risks and benefits"*, `dist=0.1734`), tetapi dinilai `qrel=0` oleh benchmark.
   - Pencarian vektor murni (*dense retrieval*) dapat gagal menangkap nama entitas spesifik/langka seperti pada `PLAIN-227` (*"Increasing Muscle Strength with Fenugreek"*), yang dapat diperbaiki di masa depan dengan *hybrid search* (BM25 + dense vector).
   - Pada dataset terdapat **40 pasang teks duplikat** (`MED-118` & `MED-2651`) dan dokumen sangat pendek (`13` kata, misalnya `MED-1016` yang hanya mengulang judul).
2. **Bias Domain & Cakupan Bahasa:**
   - NFCorpus berfokus pada literatur biomedis/nutrisi berbahasa Inggris (mayoritas abstrak PubMed). Model multilingual (`paraphrase-multilingual-MiniLM-L12-v2`) mengalami penurunan skor signifikan (`nDCG@10 = 0.2357`) dibanding model khusus bahasa Inggris (`0.3136`–`0.3265`).
   - Karena korpus banyak membahas makanan/nutrisi, query kuliner di luar cakupan (*"Best recipe for crispy fried chicken"*, `dist=0.5928`) dapat lolos dari ambang batas `0.65` karena berdekatan dengan abstrak tentang daging goreng (*fried meat*).
3. **Privasi & Keamanan:**
   - Dataset bersifat publik (abstrak artikel ilmiah tanpa data rekam medis pasien pribadi). Jika sistem diterapkan pada dokumen klinis internal, diperlukan kontrol akses, enkripsi penyimpanan, dan penghapusan informasi identitas pasien (PII).
4. **Biaya Komputasi:**
   - Pada perangkat lokal, *indexing* 9.158 chunk (`chunk_120_minilm`) membutuhkan `47.1 detik`, sedangkan evaluasi 323 query hanya membutuhkan `~3.2 detik`. Ukuran chunk lebih kecil menghasilkan hampir 2× lipat jumlah vektor (`9.158` vs `4.808`), sehingga meningkatkan kebutuhan memori dan waktu *indexing*.
