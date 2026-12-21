#!/usr/bin/env python3
"""Prepare Stage 2 vintage conversational SFT datasets for mlx-lm LoRA.

Combines:
  1. A cutoff-filtered slice of tventurella/Mr.Chatterbox-SFT (100% verbatim
     corpus assistant replies, excluding adversarial/abusive subsets by default)
     for general full-sentence turn-taking, explanation, and abstention.
  2. Verbatim sentence-bounded prose Q&A pairs mined from the target corpus
     (kept_prose.jsonl from prepare_stage2_cpt.py), with deterministic neutral
     prompts derived from section headings and opening concepts.
  3. Optional steward-reviewed --custom-pairs JSONL ({"messages": [...]}).

Every assistant turn in train.jsonl and valid.jsonl is real period text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from huggingface_hub import hf_hub_download

CHATTERBOX_SFT_REPO = "tventurella/Mr.Chatterbox-SFT"
CHATTERBOX_SFT_FILE = "data/train.jsonl"

CROSS_REF_RE = re.compile(
    r"\b(?:as\s+(?:stated|mentioned|noted|shown|described|explained)\s+"
    r"(?:above|below|before|previously|in\s+the\s+preceding)|"
    r"(?:see|vide|cf\.?)\s+(?:above|below|chapter|chap\.|fig\.|eq\.|table|sec\.|p\.|pp\.)|"
    r"(?:fig\.|eq\.|equation|table|chapter|part)\s+[0-9IVXLCDM(]+)\b",
    re.IGNORECASE,
)

# Deterministic extraction of a clean topic phrase from a prose paragraph's opening sentence.
QUOTED_TERM_RE = re.compile(r'"([A-Za-z][A-Za-z0-9\-\s]{2,40})"')
DEFINED_SUBJECT_RE = re.compile(
    r"^(?:The\s+|A\s+|An\s+)?([A-Za-z][A-Za-z0-9\-]+(?:\s+[a-z][A-Za-z0-9\-]+){0,4})\s+"
    r"(?:is|are|consists\s+of|deals\s+with|represents|serves\s+as|may\s+be\s+defined|undertakes|constitutes)\b"
)
PREPOSITIONAL_TOPIC_RE = re.compile(
    r"\b(?:of|concerning|regarding|in\s+the\s+study\s+of|in\s+the\s+analysis\s+of)\s+"
    r"(?:the\s+)?([a-z][a-z\-]+(?:\s+[a-z][a-z\-]+){1,4})\b"
)

STOP_HEADINGS = {
    "",
    "contents",
    "index",
    "preface",
    "foreword",
    "introduction",
    "appendix",
    "bibliography",
}

GENERIC_OPENERS = {
    "it",
    "this",
    "that",
    "these",
    "those",
    "there",
    "here",
    "such",
    "one",
    "some",
    "many",
    "most",
    "all",
    "each",
    "every",
    "however",
    "moreover",
    "furthermore",
    "consequently",
    "hence",
    "thus",
    "now",
    "yet",
    "therefore",
    "similarly",
    "of course",
    "for instance",
    "for example",
    "in general",
}

TOPIC_TEMPLATES = [
    "Could you explain {topic}?",
    "What can you tell me about {topic}?",
    "How should one understand {topic}?",
    "What is the role of {topic} in this subject?",
    "Pray explain the idea of {topic}.",
    "How does {topic} enter into the analysis?",
]

HEADING_TEMPLATES = [
    "What are the main principles concerning {heading}?",
    "Could you discuss {heading} in general terms?",
    "How would you introduce the subject of {heading}?",
    "What is noteworthy about {heading}?",
]


def ensure_backbone_file(cache_path: Path) -> Path:
    if cache_path.exists() and cache_path.stat().st_size > 0:
        return cache_path
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=CHATTERBOX_SFT_REPO,
        filename=CHATTERBOX_SFT_FILE,
        repo_type="dataset",
        local_dir=str(cache_path.parent),
    )
    return Path(downloaded)


def message_is_cutoff_legal(msg: dict, cutoff_year: int) -> bool:
    if msg.get("role") != "assistant":
        return True
    if msg.get("reply_type") != "corpus":
        return False
    source = msg.get("source") or {}
    year = source.get("year")
    if year is not None:
        try:
            if int(year) > cutoff_year:
                return False
        except (TypeError, ValueError):
            pass
    # If year is missing and upstream flagged it out_of_period (post-1899), exclude unless
    # a known year proved it <= cutoff_year.
    if msg.get("out_of_period") is True and year is None:
        return False
    return True


def is_adversarial_row(row: dict) -> bool:
    cat = (row.get("category") or "").lower()
    sub = (row.get("subset") or "").lower()
    return any(
        needle in cat or needle in sub
        for needle in ("adversarial", "jailbreak", "abuse", "insult", "sexual", "de_escalation")
    )


def clean_messages(raw_messages: list[dict]) -> list[dict] | None:
    cleaned: list[dict] = []
    for m in raw_messages:
        role = m.get("role")
        content = (m.get("content") or "").strip()
        if role not in ("system", "user", "assistant") or not content:
            return None
        cleaned.append({"role": role, "content": content})
    # Ensure standard alternating user -> assistant ending with assistant.
    if len(cleaned) < 2 or cleaned[-1]["role"] != "assistant":
        return None
    if not any(m["role"] == "user" for m in cleaned):
        return None
    return cleaned


def load_filtered_backbone(
    backbone_path: Path,
    cutoff_year: int,
    max_backbone: int,
    include_adversarial: bool,
    rng: random.Random,
) -> tuple[list[dict], dict]:
    by_category: dict[str, list[dict]] = {}
    stats: Counter[str] = Counter()

    with backbone_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            stats["total_rows"] += 1
            row = json.loads(line)
            if not include_adversarial and is_adversarial_row(row):
                stats["dropped_adversarial"] += 1
                continue
            raw_msgs = row.get("messages") or []
            if not all(message_is_cutoff_legal(m, cutoff_year) for m in raw_msgs):
                stats["dropped_cutoff_or_non_corpus"] += 1
                continue
            msgs = clean_messages(raw_msgs)
            if not msgs:
                stats["dropped_malformed"] += 1
                continue
            # Skip ultra-short 1-2 word replies so the model learns full sentences.
            last_reply = msgs[-1]["content"]
            if len(last_reply.split()) < 6:
                stats["dropped_too_short"] += 1
                continue
            cat = row.get("category") or "other"
            by_category.setdefault(cat, []).append(
                {
                    "id": row.get("id") or f"backbone-{stats['total_rows']}",
                    "origin": "chatterbox_sft",
                    "category": cat,
                    "subset": row.get("subset") or "",
                    "messages": msgs,
                }
            )
            stats["eligible_rows"] += 1

    # Balanced sampling across surviving categories so explanations & multi-turn are well represented.
    selected: list[dict] = []
    cats = sorted(by_category.keys())
    for c in cats:
        rng.shuffle(by_category[c])

    if max_backbone <= 0 or stats["eligible_rows"] <= max_backbone:
        for c in cats:
            selected.extend(by_category[c])
    else:
        # Round-robin draw across categories until max_backbone is filled.
        pointers = {c: 0 for c in cats}
        while len(selected) < max_backbone:
            progressed = False
            for c in cats:
                idx = pointers[c]
                if idx < len(by_category[c]):
                    selected.append(by_category[c][idx])
                    pointers[c] = idx + 1
                    progressed = True
                    if len(selected) >= max_backbone:
                        break
            if not progressed:
                break

    cat_counts = Counter(r["category"] for r in selected)
    return selected, {
        **dict(stats),
        "selected_rows": len(selected),
        "selected_by_category": dict(sorted(cat_counts.items())),
    }


def extract_topic(paragraph: str, heading: str | None) -> tuple[str | None, str]:
    """Return (topic_phrase, kind) where kind is 'topic' or 'heading'."""
    first_sent = paragraph.split(". ")[0].strip()

    m_quote = QUOTED_TERM_RE.search(first_sent)
    if m_quote:
        cand = m_quote.group(1).strip()
        if cand.lower() not in GENERIC_OPENERS and len(cand.split()) <= 5:
            return cand, "topic"

    m_def = DEFINED_SUBJECT_RE.match(first_sent)
    if m_def:
        cand = m_def.group(1).strip()
        if cand.lower() not in GENERIC_OPENERS and len(cand) >= 5:
            return cand, "topic"

    m_prep = PREPOSITIONAL_TOPIC_RE.search(first_sent)
    if m_prep:
        cand = m_prep.group(1).strip()
        if cand.lower() not in GENERIC_OPENERS and len(cand) >= 6:
            return cand, "topic"

    if heading:
        clean_h = re.sub(r"^(?:Part|Chapter|Section)\s+[IVXLCDM\d]+[:.\s\-]*", "", heading, flags=re.IGNORECASE).strip()
        if clean_h and clean_h.lower() not in STOP_HEADINGS and 4 <= len(clean_h) <= 65:
            return clean_h, "heading"

    return None, "none"


def mine_domain_qa_pairs(
    kept_prose_path: Path,
    domain_name: str,
    max_pairs: int,
    rng: random.Random,
) -> tuple[list[dict], dict]:
    rows = [json.loads(line) for line in kept_prose_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    candidates: list[dict] = []
    stats: Counter[str] = Counter()

    for row in rows:
        stats["scanned_prose"] += 1
        text = (row.get("text") or "").strip()
        wc = row.get("word_count") or len(text.split())
        alpha = row.get("alpha_ratio") or 0.0
        if wc < 50 or wc > 220:
            stats["dropped_length"] += 1
            continue
        if alpha < 0.88:
            stats["dropped_low_alpha"] += 1
            continue
        if CROSS_REF_RE.search(text):
            stats["dropped_cross_ref"] += 1
            continue

        topic, kind = extract_topic(text, row.get("heading"))
        if not topic:
            stats["dropped_no_topic"] += 1
            continue

        # Deterministic template selection keyed by chunk id for reproducibility.
        h = int(hashlib.blake2b(row["id"].encode("utf-8"), digest_size=4).hexdigest(), 16)
        if kind == "topic":
            question = TOPIC_TEMPLATES[h % len(TOPIC_TEMPLATES)].format(topic=topic)
        else:
            question = HEADING_TEMPLATES[h % len(HEADING_TEMPLATES)].format(heading=topic)

        candidates.append(
            {
                "id": f"domain-qa:{row['id']}",
                "origin": "target_corpus_prose",
                "domain": domain_name,
                "topic": topic,
                "source_chunk_id": row["id"],
                "messages": [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": text},
                ],
            }
        )
        stats["eligible_pairs"] += 1

    rng.shuffle(candidates)
    selected = candidates[:max_pairs] if max_pairs > 0 else candidates
    return selected, {**dict(stats), "selected_pairs": len(selected)}


def load_custom_pairs(path: Path | None) -> list[dict]:
    if not path:
        return []
    pairs = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        msgs = clean_messages(row.get("messages") or [])
        if msgs:
            pairs.append(
                {
                    "id": row.get("id") or f"custom-{idx:04d}",
                    "origin": "custom_reviewed",
                    "messages": msgs,
                }
            )
    return pairs


def stable_is_val(row_id: str, val_mod: int) -> bool:
    digest = hashlib.blake2b(row_id.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % val_mod == 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kept-prose", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cutoff-year", type=int, required=True)
    parser.add_argument("--domain-name", type=str, default="target-domain")
    parser.add_argument("--backbone-cache", type=Path, required=True)
    parser.add_argument("--max-backbone", type=int, default=3000)
    parser.add_argument("--max-domain-pairs", type=int, default=400)
    parser.add_argument("--domain-repeat", type=int, default=2)
    parser.add_argument("--include-adversarial", action="store_true")
    parser.add_argument("--custom-pairs", type=Path, default=None)
    parser.add_argument("--val-mod", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1939)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    backbone_file = ensure_backbone_file(args.backbone_cache.resolve())
    backbone_rows, backbone_stats = load_filtered_backbone(
        backbone_path=backbone_file,
        cutoff_year=args.cutoff_year,
        max_backbone=args.max_backbone,
        include_adversarial=args.include_adversarial,
        rng=rng,
    )
    domain_rows, domain_stats = mine_domain_qa_pairs(
        kept_prose_path=args.kept_prose.resolve(),
        domain_name=args.domain_name,
        max_pairs=args.max_domain_pairs,
        rng=rng,
    )
    custom_rows = load_custom_pairs(args.custom_pairs.resolve() if args.custom_pairs else None)

    train_items: list[dict] = []
    valid_items: list[dict] = []

    for row in backbone_rows:
        (valid_items if stable_is_val(row["id"], args.val_mod) else train_items).append(row)

    for row in domain_rows + custom_rows:
        if stable_is_val(row["id"], args.val_mod):
            valid_items.append(row)
        else:
            for _ in range(max(1, args.domain_repeat)):
                train_items.append(row)

    if not valid_items and train_items:
        valid_items.append(train_items.pop())

    rng.shuffle(train_items)
    rng.shuffle(valid_items)

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    def write_chat_jsonl(dest: Path, items: list[dict]) -> None:
        with dest.open("w", encoding="utf-8") as handle:
            for item in items:
                handle.write(json.dumps({"messages": item["messages"]}, ensure_ascii=False) + "\n")

    write_chat_jsonl(out_dir / "train.jsonl", train_items)
    write_chat_jsonl(out_dir / "valid.jsonl", valid_items)

    # Save sample domain Q&A pairs for human steward review.
    with (out_dir / "domain_qa_review.jsonl").open("w", encoding="utf-8") as handle:
        for item in domain_rows:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    manifest = {
        "domain_name": args.domain_name,
        "cutoff_year": args.cutoff_year,
        "backbone_repo": CHATTERBOX_SFT_REPO,
        "include_adversarial": args.include_adversarial,
        "backbone_stats": backbone_stats,
        "domain_qa_stats": domain_stats,
        "custom_pairs_count": len(custom_rows),
        "domain_repeat": args.domain_repeat,
        "train_conversations": len(train_items),
        "valid_conversations": len(valid_items),
        "notes": [
            "Every assistant turn is verbatim historical text (reply_type=corpus or target corpus prose).",
            "Inspect domain_qa_review.jsonl before sharing any conversational checkpoint.",
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(
        f"SFT prepared ({args.domain_name}, cutoff {args.cutoff_year}): "
        f"{len(train_items)} train / {len(valid_items)} valid conversations "
        f"(backbone={len(backbone_rows)}, domain_qa={len(domain_rows)}, custom={len(custom_rows)})"
    )


if __name__ == "__main__":
    main()
