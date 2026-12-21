#!/usr/bin/env python3
"""Audit tokenizer fertility and subword fragmentation on any target corpus.

Checks how a pre-cutoff ByteLevel BPE tokenizer (default: Mr. Chatterbox
victoriana-v2-65536) handles a target-era or specialized domain corpus
(e.g., Kron 1938-1939, a 1950s corpus, or an Avonworth collection).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

WORD_RE = re.compile(r"\b[A-Za-z][A-Za-z'-]{3,}\b")
DEFAULT_TOKENIZER = (
    Path(__file__).resolve().parent.parent
    / "vendor"
    / "mr.chatterbox"
    / "tokenizer"
    / "victoriana-v2-65536"
    / "tokenizer.json"
)


def collect_text_files(input_dir: Path) -> list[Path]:
    files = sorted(p for p in input_dir.rglob("*.txt") if p.is_file())
    if not files:
        raise FileNotFoundError(f"No .txt files found under {input_dir}")
    return files


def audit_corpus(
    input_dir: Path,
    tokenizer_path: Path,
    min_freq: int = 5,
    top_k: int = 40,
) -> dict:
    tok = Tokenizer.from_file(str(tokenizer_path))
    files = collect_text_files(input_dir)

    total_chars = 0
    total_tokens = 0
    unk_count = 0
    word_counts: Counter[str] = Counter()
    file_stats = []

    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        enc = tok.encode(text)
        n_chars = len(text)
        n_toks = len(enc.ids)
        n_unk = enc.tokens.count("<unk>")
        total_chars += n_chars
        total_tokens += n_toks
        unk_count += n_unk
        word_counts.update(w.lower() for w in WORD_RE.findall(text))
        file_stats.append(
            {
                "file": path.name,
                "chars": n_chars,
                "tokens": n_toks,
                "chars_per_token": round(n_chars / n_toks, 3) if n_toks else 0.0,
                "unk_count": n_unk,
            }
        )

    chars_per_token = round(total_chars / total_tokens, 3) if total_tokens else 0.0

    # Measure word-level fragmentation on frequent words (leading space mirrors in-sentence BPE).
    bucket_unique: Counter[str] = Counter()
    bucket_weighted: Counter[str] = Counter()
    fragmented: list[dict] = []

    for word, freq in word_counts.items():
        if freq < min_freq:
            continue
        enc = tok.encode(" " + word)
        n_pieces = len(enc.ids)
        bucket = str(n_pieces) if n_pieces < 4 else "4+"
        bucket_unique[bucket] += 1
        bucket_weighted[bucket] += freq
        if n_pieces >= 3:
            fragmented.append(
                {
                    "word": word,
                    "freq": freq,
                    "n_tokens": n_pieces,
                    "pieces": enc.tokens,
                    "impact_tokens": freq * (n_pieces - 1),
                }
            )

    fragmented.sort(key=lambda row: (-row["impact_tokens"], -row["freq"], row["word"]))

    if unk_count == 0 and chars_per_token >= 3.0:
        recommendation = "standard_lora_ok"
        rationale = (
            "Zero <unk> tokens and healthy fertility (>= 3.0 chars/token). "
            "Freeze tied embeddings and adapt attention + MLP projections with LoRA."
        )
    elif total_tokens >= 5_000_000:
        recommendation = "consider_high_rank_or_embed_unfreeze"
        rationale = (
            "Lower fertility on a >= 5M-token corpus; consider higher LoRA rank (r=32) "
            "or unfreezing embeddings after verifying validation loss."
        )
    else:
        recommendation = "high_rank_lora_keep_embeddings_frozen"
        rationale = (
            "Lower fertility on a small (< 5M-token) corpus. Keep tied embeddings frozen "
            "to preserve general English grammar and use attention + MLP LoRA (r=16..32)."
        )

    return {
        "input_dir_name": input_dir.name,
        "tokenizer_name": tokenizer_path.parent.name + "/" + tokenizer_path.name,
        "vocab_size": tok.get_vocab_size(),
        "files_scanned": len(files),
        "total_chars": total_chars,
        "total_tokens": total_tokens,
        "chars_per_token": chars_per_token,
        "unk_count": unk_count,
        "min_word_freq": min_freq,
        "word_split_buckets_unique": dict(sorted(bucket_unique.items())),
        "word_split_buckets_weighted": dict(sorted(bucket_weighted.items())),
        "top_fragmented_terms": fragmented[:top_k],
        "recommendation": recommendation,
        "rationale": rationale,
        "files": file_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-freq", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()

    report = audit_corpus(
        input_dir=args.input_dir.resolve(),
        tokenizer_path=args.tokenizer.resolve(),
        min_freq=args.min_freq,
        top_k=args.top_k,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"Vocab audit: {report['files_scanned']} files | {report['total_tokens']:,} tokens | "
        f"{report['chars_per_token']:.2f} chars/tok | unk={report['unk_count']} | "
        f"rec={report['recommendation']}"
    )
    if report["top_fragmented_terms"]:
        sample = ", ".join(
            f"{row['word']}({row['n_tokens']})" for row in report["top_fragmented_terms"][:10]
        )
        print(f"Top fragmented domain terms (>=3 toks): {sample}")


if __name__ == "__main__":
    main()
