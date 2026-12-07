# Hasil Pengujian Kasus Tepi (`chunk_120_minilm`)

Pengujian ini dipisahkan dari benchmark resmi `qrels/test.tsv` untuk mengevaluasi perilaku sistem pada kondisi batas.

## 1. Query Ambigu

- **Query:** `"cancer"` (`best_dist = 0.4360`)
  - `[1]` `MED-5033` (dist=0.4360) — Cancer is a Preventable Disease that Requires Major Lifestyle Changes
  - `[2]` `MED-4464` (dist=0.5111) — The cancer stem cell: premises, promises and challenges.
  - `[3]` `MED-4070` (dist=0.5139) — Intake of fried meat and risk of cancer: a follow-up study in Finland.
- **Query:** `"diet"` (`best_dist = 0.4070`)
  - `[1]` `MED-4600` (dist=0.4070) — Essentials of Healthy Eating: A Guide
  - `[2]` `MED-4299` (dist=0.4152) — Evolution of the human diet: linking our ancestral diet to modern functional foods as a means of chronic disease prevention.
  - `[3]` `MED-2305` (dist=0.4233) — Healthy living is the best revenge: findings from the European Prospective Investigation Into Cancer and Nutrition-Potsdam study.
- **Query:** `"water"` (`best_dist = 0.6250`)
  - `[1]` `MED-3776` (dist=0.6250) — Does having a drink help you think? 6-7-Year-old children show improvements in cognitive performance from baseline to test after having a drink of ...
  - `[2]` `MED-3775` (dist=0.6350) — Effects of drinking supplementary water at school on cognitive performance in children.
  - `[3]` `MED-3774` (dist=0.6494) — Should children drink more water?: the effects of drinking water on cognition in children.

## 2. Query di Luar Cakupan (Out-of-Scope)

- **Query:** `"How to repair a motorcycle carburetor?"` → **Status:** `TIDAK DITEMUKAN` (`best_dist = 0.7850`, `threshold = 0.6500`)
- **Query:** `"Best recipe for crispy fried chicken"` → **Status:** `DITEMUKAN` (`best_dist = 0.5928`, `threshold = 0.6500`)
- **Query:** `"Cara mengurus perpanjangan STNK kendaraan bermotor"` → **Status:** `TIDAK DITEMUKAN` (`best_dist = 0.7268`, `threshold = 0.6500`)

## 3. Dokumen Duplikat dalam Corpus

- Ditemukan **40 pasang/kelompok teks duplikat** di `corpus.jsonl`.
- Contoh pasangan duplikat: `['MED-118', 'MED-2651']` dengan judul *"Alkylphenols in human milk and their relations to dietary habits in central Taiwan."*.
- Saat dicari menggunakan judulnya, hasil top-k mengembalikan kedua ID duplikat secara berturut-turut dengan skor identik:
  - `[1]` `MED-2651` (chunk 1, dist=0.2129) — Alkylphenols in human milk and their relations to dietary habits in central Taiwan.
  - `[2]` `MED-118` (chunk 1, dist=0.2129) — Alkylphenols in human milk and their relations to dietary habits in central Taiwan.
  - `[3]` `MED-2651` (chunk 0, dist=0.2892) — Alkylphenols in human milk and their relations to dietary habits in central Taiwan.
  - `[4]` `MED-118` (chunk 0, dist=0.2892) — Alkylphenols in human milk and their relations to dietary habits in central Taiwan.
- **Implikasi:** Tanpa deduplikasi saat pra-pemrosesan, dokumen duplikat dapat menghabiskan slot `top-k`.

## 4. Dokumen Tanpa Teks Memadai / Sangat Pendek

- Dokumen terpendek di NFCorpus memiliki **13 kata**: `MED-1016` (*"Linaclotide (Linzess) for Irritable Bowel syndrome With Constipation and For Chronic Idiopathic Constipation"* — isi: `"Linaclotide (Linzess) for irritable bowel syndrome with constipation and for chronic idiopathic constipation."`).
- Saat dicari dengan judulnya, `MED-1016` muncul pada peringkat `1` (dist=0.0469).
- Simulasi 2 dokumen teks kosong pada `chunk_corpus()` menghasilkan **0 chunks** (aman dilewati tanpa error).
