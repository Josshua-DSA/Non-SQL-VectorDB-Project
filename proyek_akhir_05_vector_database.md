# Proyek Akhir — Pencarian Semantik dan Evaluasi Retrieval Berbasis Vector Database

## 1. Ringkasan studi kasus

Pengguna ingin menemukan dokumen atau bagian dokumen yang relevan dengan pertanyaan berbahasa alami. Kelompok membangun prototipe pencarian semantik menggunakan vector database seperti ChromaDB, Qdrant, atau layanan setara. Proyek wajib menggunakan corpus, query, dan penilaian relevansi yang telah disediakan oleh dataset publik sehingga kualitas retrieval dapat dievaluasi secara terukur.

**Prinsip data:** dokumen, pertanyaan, dan label relevansi berasal dari dataset publik. Mahasiswa tidak boleh membuat corpus dan pertanyaan uji sendiri untuk menggantikan dataset. Pertanyaan tambahan boleh dibuat untuk eksplorasi, tetapi harus dipisahkan dari benchmark resmi.

## 2. Sumber dataset

**Dataset utama: BEIR — NFCorpus**

- Kumpulan dan dokumentasi BEIR: https://github.com/beir-cellar/beir
- Dataset NFCorpus di Hugging Face: https://huggingface.co/datasets/BeIR/beir
- Unduhan langsung NFCorpus: https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip
- Format BEIR: corpus, queries, dan qrels (relevance judgments).
- NFCorpus merupakan benchmark retrieval domain kesehatan/biomedis; periksa dokumentasi dataset untuk jumlah dokumen, query, dan struktur file yang tepat.

**Alternatif:** BEIR SciDocs  
https://huggingface.co/datasets/BeIR/scidocs  
Gunakan jika kelompok ingin domain dokumen ilmiah. Pastikan mengunduh/menggunakan komponen corpus, queries, dan qrels yang sesuai.

## 3. Pengguna dan kebutuhan

**Peran:** pengguna koleksi dokumen dan administrator indeks.

Fitur minimum:
1. Mengimpor corpus dari dataset BEIR.
2. Mengimpor queries dan qrels sebagai data evaluasi terpisah.
3. Memecah teks dokumen menjadi potongan dengan metadata sumber, judul, dan ID dokumen.
4. Membuat embedding dan menyimpannya di vector database.
5. Mencari potongan paling relevan berdasarkan query.
6. Menampilkan peringkat hasil, skor/ukuran jarak, dan identitas sumber.
7. Mengevaluasi hasil terhadap qrels menggunakan metrik retrieval.
8. Menyediakan mekanisme “tidak ditemukan” jika skor atau bukti tidak memadai.

**Catatan:** qrels adalah label relevansi benchmark. Jangan memasukkan qrels ke metadata yang dipakai model pencarian saat proses retrieval, karena hal tersebut menyebabkan kebocoran informasi evaluasi.

## 4. Ketentuan teknis

- Gunakan ChromaDB, Qdrant, atau vector database setara.
- Gunakan corpus dan queries dari satu dataset BEIR yang sama.
- Simpan ID dokumen asli (`_id`), judul jika tersedia, teks, serta metadata sumber.
- Catat model embedding, dimensi vektor, ukuran chunk, overlap, normalisasi, dan metrik jarak.
- Terapkan metadata filtering hanya pada metadata yang memang tersedia.
- Pisahkan data corpus, query, dan qrels.
- Evaluasi minimal dengan Recall@k, Precision@k, MRR@k atau nDCG@k. Jelaskan metrik yang dipilih dan cara menghitungnya.
- Bandingkan minimal dua konfigurasi chunking atau embedding dengan split/evaluasi yang konsisten.
- Jika menggunakan LLM untuk menghasilkan jawaban, tampilkan ID dokumen/rujukan yang digunakan dan jangan menganggap hasil model selalu benar.
- Jangan menyajikan hasil pencarian dokumen kesehatan sebagai nasihat medis.

## 5. Tahapan pengerjaan

1. Pilih NFCorpus atau SciDocs dan unduh dataset dari tautan resmi.
2. Baca dokumentasi serta periksa struktur corpus, queries, dan qrels.
3. Catat jumlah dokumen, query, penilaian relevansi, dan versi dataset.
4. Tentukan strategi parsing dan chunking; setiap chunk harus menyimpan ID dokumen asal.
5. Buat embedding dan indeks vektor.
6. Implementasikan pencarian top-k dan filter metadata.
7. Implementasikan evaluasi dengan qrels; pastikan qrels tidak bocor ke proses retrieval.
8. Bandingkan minimal dua konfigurasi embedding/chunking.
9. Uji query ambigu, query di luar cakupan, dokumen duplikat, dan dokumen tanpa teks yang memadai.
10. Jika menambahkan RAG, pisahkan retrieval dan generation serta tampilkan rujukan dokumen.
11. Dokumentasikan keterbatasan benchmark, bias domain, privasi, dan biaya komputasi.

## 6. Keluaran wajib
**Dalam bentuk laporan didalam berisi :**
- Source code, data/dataset loader, dan `README.md`.
- Tautan dataset, sitasi, lisensi, serta versi/berkas yang digunakan.
- Diagram pipeline corpus → chunking → embedding → vector store → retrieval → evaluation.
- Konfigurasi embedding dan chunking.
- Kumpulan query dan qrels resmi yang digunakan (atau skrip untuk mengunduhnya).
- Hasil metrik retrieval minimal untuk dua konfigurasi.
- Contoh hasil pencarian dengan ID dokumen sumber dan contoh kegagalan.
- Jika membuat RAG, contoh jawaban dengan sitasi dan contoh jawaban yang ditolak karena bukti tidak cukup.

