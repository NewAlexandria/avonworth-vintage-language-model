#!/usr/bin/env python3
"""Prepare prose-filtered Continued Pretraining (CPT) JSONL for Stage 2 LoRA.

Works on any directory of .txt files and any target cutoff year (e.g., 1939 for
Kron, 1955 for mid-century texts, or an Avonworth collection). Filters out
equation-dense and broken OCR blocks, logs post-cutoff year leakage, and emits
mlx-lm train.jsonl / valid.jsonl plus clean prose paragraphs for Stage 2 SFT.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

HYPHEN_BREAK_RE = re.compile(r"([A-Za-z])-\n([A-Za-z])")
YEAR_RE = re.compile(r"\b(1[89]\d{2}|20\d{2})\b")
EDITORIAL_RE = re.compile(
    r"anna.?s archive|digitized by|accessed on|hathitrust|google books|"
    r"internet archive|copyright\s*©\s*20|isbn[\s:-]*97[89]",
    re.IGNORECASE,
)
ROMAN_OR_PAGE_RE = re.compile(r"^(?:[ivxlcdmIVXLCDM]{1,7}|\d{1,5})$")
ALL_CAPS_HEADER_RE = re.compile(r"^[A-Z0-9\s.,:;'\-\u2013\u2014]+$")
DOT_LEADER_RE = re.compile(r"\.{3,}|(\.\s*){4,}")
SENT_END_RE = re.compile(r"[.!?][\"'\)\]]*(?:\s+|$)")
ABBREV_END_RE = re.compile(
    r"\b(?:Mr|Mrs|Dr|Prof|Fig|Eq|Sec|Chap|Vol|No|Art|pp|p|vs|etc|cf|e\.g|i\.e)\.$",
    re.IGNORECASE,
)
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(\[])")
BAD_START_RE = re.compile(
    r"^(?:[a-z]|[\-\u2014\u2026\)\],;:]|\d+\s+[A-Z]{2,}|(?:CHAP(?:TER)?|PART|SEC(?:TION)?|FIG)\.?\s)",
)


def is_header_or_noise_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return True
    if ROMAN_OR_PAGE_RE.match(s):
        return True
    if DOT_LEADER_RE.search(s):
        return True
    if len(s) <= 45 and ALL_CAPS_HEADER_RE.match(s) and not s.endswith("."):
        return True
    # Pure symbol / equation line: low letter ratio on short line
    non_ws = [c for c in s if not c.isspace()]
    if not non_ws:
        return True
    alpha = sum(c.isalpha() for c in non_ws)
    if len(s) < 35 and (alpha / len(non_ws)) < 0.55:
        return True
    return False


def unwrap_ocr_paragraphs(raw_text: str) -> list[tuple[str | None, str]]:
    """Convert hard-wrapped OCR book text into (optional_heading, paragraph) pairs."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = HYPHEN_BREAK_RE.sub(r"\1\2", text)
    lines = text.split("\n")

    paragraphs: list[tuple[str | None, str]] = []
    current_heading: str | None = None
    buf: list[str] = []

    def flush() -> None:
        if not buf:
            return
        joined = " ".join(buf)
        joined = re.sub(r"\s+", " ", joined).strip()
        if joined:
            paragraphs.append((current_heading, joined))
        buf.clear()

    for raw_line in lines:
        s = raw_line.strip()
        if not s:
            flush()
            continue

        # Capture clean section headings for downstream SFT context without emitting them as prose.
        if (
            4 <= len(s) <= 75
            and ALL_CAPS_HEADER_RE.match(s)
            and any(c.isalpha() for c in s)
            and not ROMAN_OR_PAGE_RE.match(s)
            and not DOT_LEADER_RE.search(s)
        ):
            flush()
            words = [w for w in s.split() if any(c.isalpha() for c in w)]
            if 1 <= len(words) <= 10:
                current_heading = s.title()
            continue

        if is_header_or_noise_line(s):
            flush()
            continue

        # Start a new paragraph if previous line clearly ended a sentence and this line
        # looks like a new paragraph opener (or numbered subsection like "(a) ", "1. ").
        if buf:
            prev = buf[-1]
            prev_ended = prev.endswith((".", "!", "?", '."', '?"', '!"')) and not ABBREV_END_RE.search(prev)
            short_prev = len(prev) < 52
            subsec_start = bool(re.match(r"^(?:\([a-z0-9]{1,3}\)|[A-Z][a-z]+\s+[A-Z][a-z]+\.\s)", s))
            if (prev_ended and short_prev) or (prev_ended and subsec_start):
                flush()

        buf.append(s)

    flush()
    return paragraphs


def alpha_ratio(text: str) -> float:
    non_ws = [c for c in text if not c.isspace()]
    if not non_ws:
        return 0.0
    return sum(c.isalpha() for c in non_ws) / len(non_ws)


def digit_symbol_ratio(text: str) -> float:
    non_ws = [c for c in text if not c.isspace()]
    if not non_ws:
        return 1.0
    # Exclude normal prose punctuation so clean sentences with commas/periods score low.
    prose_punct = set(".,;:?!'\"()-—–")
    weird = sum(1 for c in non_ws if not c.isalpha() and c not in prose_punct)
    return weird / len(non_ws)


def split_into_sentences(paragraph: str) -> list[str]:
    parts = SENT_SPLIT_RE.split(paragraph.strip())
    sentences: list[str] = []
    for part in parts:
        p = part.strip()
        if not p:
            continue
        if sentences and ABBREV_END_RE.search(sentences[-1]):
            sentences[-1] = sentences[-1] + " " + p
        else:
            sentences.append(p)
    return sentences


def clean_sentence_bounded_chunks(
    paragraph: str,
    min_words: int,
    max_words: int,
    min_alpha: float,
) -> list[str]:
    """Return clean, complete-sentence prose chunks from a candidate paragraph."""
    if alpha_ratio(paragraph) < min_alpha:
        return []
    if digit_symbol_ratio(paragraph) > 0.14:
        return []

    sentences = split_into_sentences(paragraph)
    # Keep only well-formed sentences (capital/quote start, terminal punctuation, decent prose ratio).
    good_sents: list[str] = []
    for sent in sentences:
        words = sent.split()
        if len(words) < 5:
            continue
        if BAD_START_RE.match(sent):
            continue
        if not sent.endswith((".", "!", "?", '."', '?"', '!"')):
            continue
        if alpha_ratio(sent) < min_alpha:
            continue
        if digit_symbol_ratio(sent) > 0.14:
            continue
        good_sents.append(sent)

    if not good_sents:
        return []

    chunks: list[str] = []
    cur: list[str] = []
    cur_words = 0

    for sent in good_sents:
        sw = len(sent.split())
        if cur and cur_words + sw > max_words:
            if cur_words >= min_words:
                chunks.append(" ".join(cur))
            cur = [sent]
            cur_words = sw
        else:
            cur.append(sent)
            cur_words += sw

    if cur and cur_words >= min_words:
        chunks.append(" ".join(cur))

    return chunks


def stable_is_val(chunk_id: str, val_mod: int) -> bool:
    digest = hashlib.blake2b(chunk_id.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % val_mod == 0


def find_post_cutoff_years(text: str, cutoff_year: int) -> list[str]:
    hits = sorted({y for y in YEAR_RE.findall(text) if int(y) > cutoff_year})
    return hits


def prepare_cpt(
    input_dir: Path,
    output_dir: Path,
    cutoff_year: int,
    domain_name: str,
    min_alpha_ratio: float,
    min_words: int,
    max_words: int,
    val_mod: int,
) -> dict:
    files = sorted(p for p in input_dir.rglob("*.txt") if p.is_file())
    if not files:
        raise FileNotFoundError(f"No .txt files found under {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    leakage_events: list[dict] = []
    kept_records: list[dict] = []
    file_summaries: list[dict] = []

    raw_paragraphs_total = 0
    dropped_editorial = 0

    for path in files:
        raw_text = path.read_text(encoding="utf-8", errors="replace")
        source_id = path.stem
        paragraphs = unwrap_ocr_paragraphs(raw_text)
        raw_paragraphs_total += len(paragraphs)
        kept_for_file = 0

        for idx, (heading, para) in enumerate(paragraphs):
            if EDITORIAL_RE.search(para):
                dropped_editorial += 1
                leakage_events.append(
                    {
                        "source_id": source_id,
                        "paragraph_index": idx,
                        "rule": "editorial_banner",
                        "years_after_cutoff": find_post_cutoff_years(para, cutoff_year),
                        "decision": "drop",
                        "snippet": para[:160],
                    }
                )
                continue

            chunks = clean_sentence_bounded_chunks(
                para,
                min_words=min_words,
                max_words=max_words,
                min_alpha=min_alpha_ratio,
            )
            for sub_idx, chunk in enumerate(chunks):
                years_after = find_post_cutoff_years(chunk, cutoff_year)
                if years_after:
                    leakage_events.append(
                        {
                            "source_id": source_id,
                            "paragraph_index": idx,
                            "chunk_index": sub_idx,
                            "rule": "post_cutoff_year",
                            "years_after_cutoff": years_after,
                            "decision": "drop_post_cutoff",
                            "snippet": chunk[:160],
                        }
                    )
                    continue

                chunk_id = f"{domain_name}:{source_id}:p{idx:05d}:c{sub_idx:02d}"
                kept_records.append(
                    {
                        "id": chunk_id,
                        "domain": domain_name,
                        "source_id": source_id,
                        "heading": heading,
                        "cutoff_year": cutoff_year,
                        "word_count": len(chunk.split()),
                        "alpha_ratio": round(alpha_ratio(chunk), 3),
                        "text": chunk,
                    }
                )
                kept_for_file += 1

        file_summaries.append(
            {
                "source_id": source_id,
                "raw_chars": len(raw_text),
                "candidate_paragraphs": len(paragraphs),
                "kept_prose_chunks": kept_for_file,
            }
        )

    if len(kept_records) < 2:
        raise RuntimeError(
            f"Too few clean prose chunks ({len(kept_records)}) survived filtering. "
            "Check --min-alpha-ratio or input text formatting."
        )

    train_records = [r for r in kept_records if not stable_is_val(r["id"], val_mod)]
    valid_records = [r for r in kept_records if stable_is_val(r["id"], val_mod)]
    if not valid_records:
        valid_records.append(train_records.pop())

    def write_jsonl(dest: Path, rows: list[dict]) -> None:
        with dest.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    # mlx-lm CPT expects {"text": ...} in train.jsonl / valid.jsonl.
    write_jsonl(output_dir / "train.jsonl", [{"text": r["text"]} for r in train_records])
    write_jsonl(output_dir / "valid.jsonl", [{"text": r["text"]} for r in valid_records])
    write_jsonl(output_dir / "kept_prose.jsonl", kept_records)
    write_jsonl(output_dir / "leakage_log.jsonl", leakage_events)

    kept_chars = sum(len(r["text"]) for r in kept_records)
    kept_words = sum(r["word_count"] for r in kept_records)
    manifest = {
        "domain_name": domain_name,
        "cutoff_year": cutoff_year,
        "input_dir_name": input_dir.name,
        "files": file_summaries,
        "raw_paragraphs_scanned": raw_paragraphs_total,
        "kept_prose_chunks": len(kept_records),
        "train_chunks": len(train_records),
        "valid_chunks": len(valid_records),
        "kept_chars": kept_chars,
        "kept_words": kept_words,
        "estimated_tokens_chars_div_4": kept_chars // 4,
        "dropped_editorial_paragraphs": dropped_editorial,
        "leakage_events": len(leakage_events),
        "filters": {
            "min_alpha_ratio": min_alpha_ratio,
            "min_words": min_words,
            "max_words": max_words,
            "val_mod": val_mod,
        },
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cutoff-year", type=int, required=True)
    parser.add_argument("--domain-name", type=str, default="target-domain")
    parser.add_argument("--min-alpha-ratio", type=float, default=0.78)
    parser.add_argument("--min-words", type=int, default=40)
    parser.add_argument("--max-words", type=int, default=300)
    parser.add_argument("--val-mod", type=int, default=10)
    args = parser.parse_args()

    manifest = prepare_cpt(
        input_dir=args.input_dir.resolve(),
        output_dir=args.output_dir.resolve(),
        cutoff_year=args.cutoff_year,
        domain_name=args.domain_name,
        min_alpha_ratio=args.min_alpha_ratio,
        min_words=args.min_words,
        max_words=args.max_words,
        val_mod=args.val_mod,
    )
    print(
        f"CPT prepared ({manifest['domain_name']}, cutoff {manifest['cutoff_year']}): "
        f"{manifest['train_chunks']} train / {manifest['valid_chunks']} valid prose chunks | "
        f"{manifest['kept_words']:,} words (~{manifest['estimated_tokens_chars_div_4']:,} tokens) | "
        f"leakage_events={manifest['leakage_events']}"
    )


if __name__ == "__main__":
    main()
