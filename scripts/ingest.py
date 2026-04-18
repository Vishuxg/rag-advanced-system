from __future__ import annotations

from pathlib import Path
from typing import List, Dict

import fitz  # PyMuPDF
from tqdm import tqdm

from app.core.config import settings
from app.processing.cleaner import clean_text
from app.processing.chunking import chunk_text
from app.utils.helpers import ChunkRecord, save_jsonl
from app.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------
# PDF Extraction (Robust)
# ---------------------------
def extract_text_from_pdf(pdf_path: Path) -> List[Dict]:
    records = []

    try:
        doc = fitz.open(pdf_path)
        logger.info(f"\nProcessing PDF: {pdf_path.name}")

        for page_num, page in enumerate(doc):
            # Better extraction mode
            text = page.get_text("text")

            print(f"Page {page_num}: length={len(text)}")

            # Skip only if truly empty
            if not text or len(text.strip()) == 0:
                continue

            text = clean_text(text)

            # chunking
            chunks = chunk_text(text, chunk_size=250, overlap=40)

            for chunk_idx, chunk in enumerate(chunks):
                if not chunk.strip():
                    continue

                rec = ChunkRecord(
                    id=f"{pdf_path.stem}_p{page_num}_c{chunk_idx}",
                    text=chunk,
                    source=pdf_path.name,
                    page=page_num + 1,
                )
                records.append(rec.to_dict())

        logger.info(f"{pdf_path.name}: extracted {len(records)} chunks")

    except Exception as e:
        logger.exception(f"❌ Failed to process {pdf_path}: {e}")

    return records


# ---------------------------
# TXT Extraction
# ---------------------------
def extract_text_from_txt(txt_path: Path) -> List[Dict]:
    records = []

    try:
        text = txt_path.read_text(encoding="utf-8", errors="ignore")
        text = clean_text(text)

        chunks = chunk_text(text, chunk_size=250, overlap=40)

        for i, chunk in enumerate(chunks):
            if not chunk.strip():
                continue

            rec = ChunkRecord(
                id=f"{txt_path.stem}_c{i}",
                text=chunk,
                source=txt_path.name,
                page=-1,
            )
            records.append(rec.to_dict())

        logger.info(f"{txt_path.name}: extracted {len(records)} chunks")

    except Exception as e:
        logger.exception(f"❌ Failed TXT file {txt_path}: {e}")

    return records


# ---------------------------
# MAIN INGEST FUNCTION
# ---------------------------
def ingest_raw_data(
    raw_dir: str | Path = settings.raw_data_dir,
    output_path: str | Path = settings.processed_data_dir / "chunks.jsonl",
) -> List[Dict]:

    raw_dir = Path(raw_dir)
    all_records: List[Dict] = []

    files = list(raw_dir.glob("**/*"))
    files = [f for f in files if f.is_file()]

    logger.info(f"\n📂 Found {len(files)} files in {raw_dir}")

    for file_path in tqdm(files, desc="Ingesting files"):
        suffix = file_path.suffix.lower()

        if suffix == ".pdf":
            records = extract_text_from_pdf(file_path)
            all_records.extend(records)

        elif suffix in {".txt", ".md"}:
            records = extract_text_from_txt(file_path)
            all_records.extend(records)

        else:
            logger.warning(f"⚠️ Skipping unsupported file: {file_path.name}")

    save_jsonl(output_path, all_records)

    logger.info(f"\n✅ Saved {len(all_records)} chunks to {output_path}")

    return all_records


# ---------------------------
# RUN
# ---------------------------
if __name__ == "__main__":
    ingest_raw_data()