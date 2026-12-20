#!/usr/bin/env python3
"""Assemble, clean, leakage-log, and parquet the Kron 1938/1939 POC corpus.

Reads page-level OCR text from PHYSICS_ROOT/Electro-dynamics and writes
gitignored local outputs. Does not copy source books into the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

CUTOFF_YEAR = 1939
CHUNK_CHARS = 4000
MIN_PAGE_CHARS = 20
VAL_HASH_MOD = 10  # ~10% of chunks, plus a floor so val is never empty

WORKS = (
    {
        "id": "kron-1938-rotating-machinery",
        "year": 1938,
        "title": "The application of tensors to the analysis of rotating electrical machinery",
        "source": "kron-physics-poc",
        "dir_needles": ("1938", "application of tensors"),
    },
    {
        "id": "kron-1939-tensor-networks",
        "year": 1939,
        "title": "Tensor analysis of networks",
        "source": "kron-physics-poc",
        "dir_needles": ("1939", "tensor analysis of networks"),
    },
)

YEAR_RE = re.compile(r"\b(19[4-9]\d|20\d{2})\b")
EDITORIAL_RE = re.compile(
    r"anna.?s archive|digitized by|accessed on|hathitrust|google books|"
    r"internet archive|copyright\s*©\s*20",
    re.IGNORECASE,
)
HYPHEN_BREAK_RE = re.compile(r"(\w)-\n(\w)")
PAGE_FILE_RE = re.compile(r"^(\d+)\.txt$", re.IGNORECASE)
LIBRARY_STAMP_RE = re.compile(
    r"^(library\s+of\s+the|this book is a part|of the library of)\b",
    re.IGNORECASE,
)


def find_work_dir(electro_dir: Path, needles: tuple[str, ...]) -> Path:
    matches = []
    for path in sorted(electro_dir.iterdir()):
        if not path.is_dir():
            continue
        name = path.name.lower()
        if all(needle.lower() in name for needle in needles):
            matches.append(path)
    if len(matches) != 1:
        names = ", ".join(p.name for p in matches) or "(none)"
        raise FileNotFoundError(
            f"Expected one directory matching {needles} under {electro_dir}, found: {names}"
        )
    return matches[0]


def list_page_files(work_dir: Path) -> list[Path]:
    pages = []
    for path in work_dir.iterdir():
        match = PAGE_FILE_RE.match(path.name)
        if match:
            pages.append((int(match.group(1)), path))
    pages.sort(key=lambda item: item[0])
    if not pages:
        raise FileNotFoundError(f"No numbered page .txt files in {work_dir}")
    return [path for _, path in pages]


def clean_page(text: str) -> str:
    text = text.replace("\u200b", "").replace("\ufeff", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = HYPHEN_BREAK_RE.sub(r"\1\2", text)
    lines = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            lines.append("")
            continue
        alnum = sum(1 for ch in stripped if ch.isalnum())
        if alnum == 0 and len(stripped) > 1:
            continue
        if len(stripped) > 10 and alnum / len(stripped) < 0.3:
            continue
        lines.append(line.rstrip())
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def is_catalog_stamp_page(text: str) -> bool:
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) > 240:
        return False
    return bool(LIBRARY_STAMP_RE.search(compact))


def chunk_text(text: str, chunk_size: int = CHUNK_CHARS) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    pieces: list[str] = []
    for para in paragraphs:
        if len(para) <= chunk_size:
            pieces.append(para)
            continue
        sentences = re.split(r"(?<=[.!?])\s+", para)
        buf = ""
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if buf and len(buf) + 1 + len(sent) > chunk_size:
                pieces.append(buf)
                buf = sent
            else:
                buf = f"{buf} {sent}".strip()
        if buf:
            pieces.append(buf)

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for piece in pieces:
        extra = len(piece) + (2 if current else 0)
        if current and current_len + extra > chunk_size:
            chunks.append("\n\n".join(current))
            current = [piece]
            current_len = len(piece)
        else:
            current.append(piece)
            current_len += extra
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def is_val_chunk(stable_id: str) -> bool:
    digest = hashlib.sha256(stable_id.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % VAL_HASH_MOD == 0


def write_parquet(path: Path, texts: list[str]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.table({"text": texts})
    pq.write_table(table, path, compression="zstd")


def prepare(physics_root: Path, output_dir: Path) -> dict:
    electro_dir = physics_root / "Electro-dynamics"
    if not electro_dir.is_dir():
        raise FileNotFoundError(f"Missing Electro-dynamics directory: {electro_dir}")

    cleaned_dir = output_dir / "cleaned"
    parquet_dir = output_dir / "parquet"
    nanochat_data = output_dir / "nanochat" / "base_data"
    for path in (cleaned_dir, parquet_dir, nanochat_data):
        path.mkdir(parents=True, exist_ok=True)

    leakage_rows = []
    metadata_rows = []
    work_stats = []
    train_texts: list[str] = []
    val_texts: list[str] = []

    for work in WORKS:
        work_dir = find_work_dir(electro_dir, work["dir_needles"])
        page_files = list_page_files(work_dir)
        kept_pages = []
        dropped_empty = 0
        dropped_stamp = 0
        raw_chars = 0

        for page_path in page_files:
            raw = page_path.read_text(encoding="utf-8", errors="replace")
            raw_chars += len(raw)
            years = sorted(set(YEAR_RE.findall(raw)))
            editorial = bool(EDITORIAL_RE.search(raw))
            if years or editorial:
                leakage_rows.append(
                    {
                        "work_id": work["id"],
                        "page_file": page_path.name,
                        "rule": "post_cutoff_year" if years else "editorial_banner",
                        "years_after_cutoff": years,
                        "editorial_banner": editorial,
                        "decision": "keep_and_review",
                    }
                )
            cleaned = clean_page(raw)
            if len(cleaned) < MIN_PAGE_CHARS:
                dropped_empty += 1
                continue
            if is_catalog_stamp_page(cleaned):
                dropped_stamp += 1
                leakage_rows.append(
                    {
                        "work_id": work["id"],
                        "page_file": page_path.name,
                        "rule": "catalog_stamp",
                        "years_after_cutoff": [],
                        "editorial_banner": False,
                        "decision": "drop_catalog_stamp",
                    }
                )
                continue
            kept_pages.append(cleaned)

        book_text = "\n\n".join(kept_pages).strip()
        cleaned_path = cleaned_dir / f"{work['id']}.txt"
        cleaned_path.write_text(book_text + "\n", encoding="utf-8")

        chunks = chunk_text(book_text)
        work_train = 0
        work_val = 0
        for index, chunk in enumerate(chunks, start=1):
            stable_id = f"{work['id']}-chunk-{index:04d}"
            split = "val" if is_val_chunk(stable_id) else "train"
            row = {
                "id": stable_id,
                "text": chunk,
                "year": work["year"],
                "source": work["source"],
                "htid": work["id"],
                "title": work["title"],
                "split": split,
                "n_chars": len(chunk),
            }
            metadata_rows.append(row)
            if split == "val":
                val_texts.append(chunk)
                work_val += 1
            else:
                train_texts.append(chunk)
                work_train += 1

        work_stats.append(
            {
                "id": work["id"],
                "title": work["title"],
                "year": work["year"],
                "page_files": len(page_files),
                "kept_pages": len(kept_pages),
                "dropped_empty_pages": dropped_empty,
                "dropped_stamp_pages": dropped_stamp,
                "raw_chars": raw_chars,
                "cleaned_chars": len(book_text),
                "train_chunks": work_train,
                "val_chunks": work_val,
            }
        )

    if not train_texts:
        raise RuntimeError("No training chunks produced")
    if not val_texts:
        # Guarantee a validation shard: move the last train chunk.
        moved = train_texts.pop()
        val_texts.append(moved)
        for row in reversed(metadata_rows):
            if row["split"] == "train":
                row["split"] = "val"
                break

    train_shard = parquet_dir / "shard_00000.parquet"
    val_shard = parquet_dir / "shard_00001.parquet"
    write_parquet(train_shard, train_texts)
    write_parquet(val_shard, val_texts)
    for shard in (train_shard, val_shard):
        target = nanochat_data / shard.name
        target.write_bytes(shard.read_bytes())

    metadata_path = output_dir / "corpus.jsonl"
    with metadata_path.open("w", encoding="utf-8") as handle:
        for row in metadata_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    leakage_path = output_dir / "leakage_log.jsonl"
    with leakage_path.open("w", encoding="utf-8") as handle:
        for row in leakage_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    cleaned_chars = sum(item["cleaned_chars"] for item in work_stats)
    manifest = {
        "cutoff": "1939-12-31",
        "scope": "kron-1938-and-1939-only",
        "use": "internal-pipeline-poc",
        "physics_root_name": physics_root.name,
        "works": work_stats,
        "train_chunks": len(train_texts),
        "val_chunks": len(val_texts),
        "cleaned_chars": cleaned_chars,
        "estimated_tokens_chars_div_4": cleaned_chars // 4,
        "leakage_events": len(leakage_rows),
        "parquet_train": str(train_shard.name),
        "parquet_val": str(val_shard.name),
        "notes": [
            "Tokenizer and weights must be trained from this corpus only.",
            "Do not commit cleaned text, parquet, or checkpoints.",
            "Token count is below the method floor for calling the result a full vintage language model.",
        ],
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physics-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = prepare(args.physics_root.resolve(), args.output_dir.resolve())
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
