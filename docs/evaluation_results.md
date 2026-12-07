# Hasil Evaluasi Retrieval BEIR — NFCorpus (Split `test`)

Evaluasi dilakukan secara konsisten pada **323 query resmi** di `qrels/test.tsv` tanpa kebocoran label relevansi ke corpus.

## 1. Definisi Metrik

- **Precision@k:** proporsi dokumen relevan (`score > 0`) di antara `k` dokumen teratas.
- **Recall@k:** proporsi dokumen relevan yang berhasil ditemukan di `k` dokumen teratas dibanding total dokumen relevan pada `qrels`.
- **MRR@k (Mean Reciprocal Rank):** rata-rata dari `1 / rank` dokumen relevan pertama pada `k` teratas (`0` jika tidak ada yang relevan).
- **nDCG@k (Normalized Discounted Cumulative Gain):** mengukur kualitas peringkat dengan memperhitungkan tingkat relevansi bergradasi (`score` 1 dan 2 pada NFCorpus) melalui rumus `DCG@k = sum((2^rel - 1) / log2(i + 1))` dibagi `IDCG@k`.

## 2. Perbandingan Konfigurasi

| Konfigurasi | Model Embedding | Chunk / Overlap | Chunks | P@5 | R@5 | MRR@5 | nDCG@5 | P@10 | R@10 | MRR@10 | nDCG@10 | Waktu (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `chunk_120_minilm` | `all-MiniLM-L6-v2` | 120 / 20 | 9158 | 0.3071 | 0.1226 | 0.5246 | 0.3572 | 0.2399 | 0.1570 | 0.5314 | 0.3265 | 3.24 |
| `chunk_250_minilm` | `all-MiniLM-L6-v2` | 250 / 50 | 4808 | 0.3022 | 0.1151 | 0.4967 | 0.3389 | 0.2399 | 0.1539 | 0.5028 | 0.3136 | 2.51 |
| `chunk_250_multilingual` | `paraphrase-multilingual-MiniLM-L12-v2` | 250 / 50 | 4808 | 0.2297 | 0.0788 | 0.3983 | 0.2546 | 0.1848 | 0.1011 | 0.4073 | 0.2357 | 3.25 |

Konfigurasi terbaik berdasarkan **nDCG@10** adalah **`chunk_120_minilm`** (`nDCG@10 = 0.3265`, `Recall@10 = 0.1570`, `MRR@10 = 0.5314`).

## 3. Contoh Kasus Berhasil & Kegagalan (Konfigurasi Terbaik)

### Contoh Berhasil (nDCG@10 Tertinggi)
- **PLAIN-488** — *"adenovirus 36"* (nDCG@10=1.0000, P@5=1.0000) → Top-1: `MED-1798` (qrel=1, dist=0.2859) — Adenovirus 36 infection and obesity.
- **PLAIN-660** — *"beans"* (nDCG@10=1.0000, P@5=1.0000) → Top-1: `MED-4991` (qrel=1, dist=0.5348) — Bean consumption is associated with greater nutrient intake, reduced systolic blood pressure, lower body weight, and a smaller waist circumference ...
- **PLAIN-671** — *"benzene"* (nDCG@10=1.0000, P@5=0.2000) → Top-1: `MED-4857` (qrel=1, dist=0.5496) — Benzene in infant carrot juice: further insight into formation mechanism and risk assessment including consumption data from the DONALD study.

### Contoh Kegagalan (`Recall@10 = 0`)
- **PLAIN-227** — *"Increasing Muscle Strength with Fenugreek"* (total relevan di qrels=40, Recall@10=0.0000) → Top-1: `MED-3459` (qrel=0, dist=0.5928) — Whole-Body Vibration and the Prevention and Treatment of Delayed-Onset Muscle Soreness
- **PLAIN-238** — *"How Chemically Contaminated Are We?"* (total relevan di qrels=54, Recall@10=0.0000) → Top-1: `MED-3590` (qrel=0, dist=0.4124) — Male reproductive organs are at risk from environmental hazards
- **PLAIN-320** — *"Breast Cancer and Diet"* (total relevan di qrels=42, Recall@10=0.0000) → Top-1: `MED-2437` (qrel=0, dist=0.1734) — Diet and breast cancer: understanding risks and benefits.
