"""Unduh dan ekstrak dataset resmi BEIR - NFCorpus."""

from pathlib import Path
import urllib.request
import zipfile

NF_CORPUS_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip"
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
ZIP_PATH = DATA_DIR / "nfcorpus.zip"
EXTRACT_DIR = DATA_DIR / "nfcorpus"


def download_nfcorpus() -> Path:
    """Mengunduh dan mengekstrak dataset NFCorpus ke folder data/nfcorpus."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if EXTRACT_DIR.exists() and (EXTRACT_DIR / "corpus.jsonl").exists():
        print(f"Dataset NFCorpus sudah tersedia di: {EXTRACT_DIR}")
        return EXTRACT_DIR

    if not ZIP_PATH.exists():
        print(f"Mengunduh NFCorpus dari {NF_CORPUS_URL} ...")
        urllib.request.urlretrieve(NF_CORPUS_URL, ZIP_PATH)
        print(f"Selesai mengunduh: {ZIP_PATH} ({ZIP_PATH.stat().st_size / (1024 * 1024):.2f} MB)")

    print(f"Mengekstrak ke {DATA_DIR} ...")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(DATA_DIR)

    print(f"Ekstraksi selesai. Isi folder {EXTRACT_DIR}:")
    for item in sorted(EXTRACT_DIR.rglob("*")):
        if item.is_file():
            rel = item.relative_to(EXTRACT_DIR)
            print(f"  - {rel} ({item.stat().st_size / 1024:.1f} KB)")

    return EXTRACT_DIR


if __name__ == "__main__":
    download_nfcorpus()
