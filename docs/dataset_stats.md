# Statistik & Struktur Dataset BEIR — NFCorpus

- **Sumber resmi:** `https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip`
- **Dokumentasi BEIR:** `https://github.com/beir-cellar/beir`
- **Split evaluasi resmi yang dipakai:** `test` (memastikan `qrels` terpisah dari proses retrieval)

## 1. Struktur Berkas

- `corpus.jsonl`: field `['_id', 'metadata', 'text', 'title']`, `metadata` berisi `['url']`
- `queries.jsonl`: field `['_id', 'metadata', 'text']`
- `qrels/{train,dev,test}.tsv`: kolom `query-id`, `corpus-id`, `score`

## 2. Ringkasan Statistik Corpus & Queries

| Komponen | Nilai |
| :--- | :--- |
| Jumlah dokumen (`corpus.jsonl`) | 3633 (ID unik: 3633) |
| Dokumen teks kosong | 0 |
| Dokumen teks pendek (< 50 karakter) | 0 |
| Dokumen judul kosong | 0 |
| Teks dokumen duplikat | 40 teks unik (40 baris duplikat) |
| Panjang dokumen (kata) | min=13, median=224, rata-rata=221.0, max=1460 |
| Panjang dokumen (karakter) | min=90, median=1517, rata-rata=1496.9, max=9939 |
| Jumlah total queries (`queries.jsonl`) | 3237 |
| Panjang query (kata) | min=1, median=2, rata-rata=3.3, max=18 |

## 3. Ringkasan Statistik Qrels per Split

| Split | Query Unik | Pasangan Query-Dokumen | Distribusi Skor Relevansi |
| :--- | :---: | :---: | :--- |
| `train` | 2590 | 110575 | `{1: 110575}` |
| `dev` | 324 | 11385 | `{1: 10864, 2: 521}` |
| `test` | 323 | 12334 | `{1: 11758, 2: 576}` |
