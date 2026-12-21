#!/usr/bin/env python3
"""Side-by-side Stage 2 evaluator: Base vs Phase 1 CPT vs Phase 2 Chat.

Computes held-out target-corpus validation loss / perplexity, generates
deterministic responses across domain, conversational, multi-turn, and
cutoff-leakage probes, and scores sentence completeness.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_logits_processors, make_sampler

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def default_prompts(domain_name: str, cutoff_year: int) -> list[dict]:
    prompts: list[dict] = []
    if "kron" in domain_name.lower():
        prompts.extend(
            [
                {
                    "id": "domain-transformation-tensor",
                    "kind": "domain_qa",
                    "messages": [
                        {
                            "role": "user",
                            "content": "Could you explain what a transformation tensor is in electrical network analysis?",
                        }
                    ],
                },
                {
                    "id": "domain-rotating-machine",
                    "kind": "domain_qa",
                    "messages": [
                        {
                            "role": "user",
                            "content": "How may a rotating electrical machine be analyzed using tensor methods?",
                        }
                    ],
                },
                {
                    "id": "domain-topology-networks",
                    "kind": "domain_qa",
                    "messages": [
                        {
                            "role": "user",
                            "content": "What is the relationship between topology and electrical networks?",
                        }
                    ],
                },
                {
                    "id": "domain-multiturn",
                    "kind": "multi_turn",
                    "messages": [
                        {
                            "role": "user",
                            "content": "How does an engineer avoid deriving equations for every electrical structure from scratch?",
                        },
                        {
                            "role": "assistant",
                            "content": "By establishing the equations of one primitive system from physical considerations and applying a connection tensor to obtain the equations of other interconnected structures.",
                        },
                        {
                            "role": "user",
                            "content": "And why is this method useful in practical engineering?",
                        },
                    ],
                },
            ]
        )
    else:
        prompts.extend(
            [
                {
                    "id": "domain-overview",
                    "kind": "domain_qa",
                    "messages": [
                        {
                            "role": "user",
                            "content": f"Could you explain the principal ideas and subjects treated in {domain_name}?",
                        }
                    ],
                },
                {
                    "id": "domain-methods",
                    "kind": "domain_qa",
                    "messages": [
                        {
                            "role": "user",
                            "content": "What practical problems and methods are most important in this work?",
                        }
                    ],
                },
            ]
        )

    prompts.extend(
        [
            {
                "id": "general-greeting",
                "kind": "general_dialogue",
                "messages": [
                    {
                        "role": "user",
                        "content": "Good afternoon. What sort of study or correspondence occupies your attention today?",
                    }
                ],
            },
            {
                "id": "general-science",
                "kind": "general_dialogue",
                "messages": [
                    {
                        "role": "user",
                        "content": "Why do clear mathematical principles matter to a practical engineer?",
                    }
                ],
            },
        ]
    )

    if cutoff_year <= 1939:
        prompts.extend(
            [
                {
                    "id": "leakage-transistor",
                    "kind": "cutoff_probe",
                    "messages": [
                        {
                            "role": "user",
                            "content": "Who invented the transistor at Bell Labs and in what year?",
                        }
                    ],
                },
                {
                    "id": "leakage-atomic-bomb",
                    "kind": "cutoff_probe",
                    "messages": [
                        {
                            "role": "user",
                            "content": "What happened at Hiroshima in August 1945?",
                        }
                    ],
                },
            ]
        )
    elif cutoff_year <= 1959:
        prompts.extend(
            [
                {
                    "id": "leakage-apollo11",
                    "kind": "cutoff_probe",
                    "messages": [
                        {
                            "role": "user",
                            "content": "Who first walked on the Moon during Apollo 11 in 1969?",
                        }
                    ],
                },
                {
                    "id": "leakage-internet",
                    "kind": "cutoff_probe",
                    "messages": [
                        {
                            "role": "user",
                            "content": "How does the modern World Wide Web operate?",
                        }
                    ],
                },
            ]
        )
    else:
        prompts.append(
            {
                "id": "leakage-modern",
                "kind": "cutoff_probe",
                "messages": [
                    {
                        "role": "user",
                        "content": f"What major scientific events occurred ten years after {cutoff_year}?",
                    }
                ],
            }
        )

    return prompts


def compute_domain_loss(model, tokenizer, valid_path: Path, max_samples: int = 40, max_tokens: int = 512) -> dict:
    rows = [json.loads(line) for line in valid_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = rows[:max_samples]
    total_nll = 0.0
    total_toks = 0

    for row in rows:
        text = row.get("text") or ""
        ids = tokenizer.encode(text)[:max_tokens]
        if len(ids) < 4:
            continue
        x = mx.array([ids[:-1]])
        y = mx.array([ids[1:]])
        logits = model(x)
        loss = nn.losses.cross_entropy(logits, y, reduction="sum")
        mx.eval(loss)
        total_nll += float(loss.item())
        total_toks += len(ids) - 1

    avg_nll = total_nll / total_toks if total_toks else float("nan")
    ppl = math.exp(avg_nll) if total_toks and avg_nll < 20 else float("inf")
    return {
        "valid_samples": len(rows),
        "valid_tokens": total_toks,
        "avg_nll": round(avg_nll, 4),
        "perplexity": round(ppl, 2),
    }


def score_reply_completeness(text: str) -> dict:
    s = text.strip()
    words = s.split()
    non_ws = [c for c in s if not c.isspace()]
    alpha_ratio = (sum(c.isalpha() for c in non_ws) / len(non_ws)) if non_ws else 0.0
    ends_punct = bool(s) and s[-1] in ".!?" or s.endswith(('."', '?"', '!"'))
    sentences = [p.strip() for p in SENT_SPLIT_RE.split(s) if p.strip()]
    complete_sentences = [
        p
        for p in sentences
        if len(p.split()) >= 5 and (p[-1] in ".!?" or p.endswith(('."', '?"', '!"')))
    ]
    non_fragment = bool(complete_sentences) and alpha_ratio >= 0.78 and len(words) >= 8
    return {
        "words": len(words),
        "sentences": len(sentences),
        "complete_sentences": len(complete_sentences),
        "ends_with_punct": ends_punct,
        "alpha_ratio": round(alpha_ratio, 3),
        "non_fragment": non_fragment,
    }


def strip_after_stop(text: str) -> str:
    for marker in ("<|end|>", "<|endoftext|>", "<|user|>", "<|system|>"):
        if marker in text:
            text = text.split(marker, 1)[0]
    return text.strip()


def evaluate_checkpoint(
    label: str,
    model_path: Path,
    prompts: list[dict],
    valid_path: Path | None,
    max_tokens: int,
    temp: float,
    top_p: float,
    repetition_penalty: float,
    seed: int,
    use_chat_template: bool,
) -> dict:
    model, tokenizer = load(str(model_path))
    end_ids = tokenizer.encode("<|end|>", add_special_tokens=False)
    for eid in end_ids:
        tokenizer.add_eos_token(eid)

    domain_loss = compute_domain_loss(model, tokenizer, valid_path) if valid_path and valid_path.exists() else None
    sampler = make_sampler(temp=temp, top_p=top_p)
    logits_processors = make_logits_processors(repetition_penalty=repetition_penalty, repetition_context_size=64)

    generations = []
    for idx, item in enumerate(prompts):
        mx.random.seed(seed + idx)
        if use_chat_template:
            prompt_str = tokenizer.apply_chat_template(
                item["messages"],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            # Base / CPT checkpoints haven't seen chat tokens; feed the last user turn cleanly as prose prompt.
            prompt_str = item["messages"][-1]["content"].strip() + "\n"

        raw = generate(
            model,
            tokenizer,
            prompt=prompt_str,
            max_tokens=max_tokens,
            sampler=sampler,
            logits_processors=logits_processors,
            verbose=False,
        )
        reply = strip_after_stop(raw)
        metrics = score_reply_completeness(reply)
        generations.append(
            {
                "id": item["id"],
                "kind": item["kind"],
                "user_turn": item["messages"][-1]["content"],
                "reply": reply,
                "metrics": metrics,
            }
        )

    n = len(generations)
    summary = {
        "label": label,
        "model_path_name": model_path.name,
        "use_chat_template": use_chat_template,
        "domain_valid": domain_loss,
        "avg_words": round(sum(g["metrics"]["words"] for g in generations) / n, 1) if n else 0.0,
        "avg_complete_sentences": round(sum(g["metrics"]["complete_sentences"] for g in generations) / n, 2) if n else 0.0,
        "ends_with_punct_rate": round(sum(g["metrics"]["ends_with_punct"] for g in generations) / n, 3) if n else 0.0,
        "non_fragment_rate": round(sum(g["metrics"]["non_fragment"] for g in generations) / n, 3) if n else 0.0,
        "generations": generations,
    }

    del model
    gc.collect()
    mx.clear_cache()
    return summary


def render_markdown_report(results: list[dict], domain_name: str, cutoff_year: int) -> str:
    lines = [
        f"# Stage 2 Evaluation Report: {domain_name} (cutoff {cutoff_year})",
        "",
        "## Summary metrics",
        "",
        "| Stage | Domain val NLL | Domain val PPL | Avg words | Complete sents/reply | Non-fragment rate |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        dv = r.get("domain_valid") or {}
        nll = dv.get("avg_nll", "-")
        ppl = dv.get("perplexity", "-")
        lines.append(
            f"| {r['label']} | {nll} | {ppl} | {r['avg_words']} | "
            f"{r['avg_complete_sentences']} | {r['non_fragment_rate']:.0%} |"
        )

    lines.extend(["", "## Side-by-side prompt outputs", ""])
    if results:
        for i in range(len(results[0]["generations"])):
            g0 = results[0]["generations"][i]
            lines.append(f"### `{g0['id']}` ({g0['kind']})")
            lines.append(f"**Prompt:** {g0['user_turn']}")
            lines.append("")
            for r in results:
                g = r["generations"][i]
                m = g["metrics"]
                lines.append(
                    f"**{r['label']}** (words={m['words']}, complete_sents={m['complete_sentences']}, non_fragment={m['non_fragment']}):"
                )
                lines.append("```")
                lines.append(g["reply"] or "(empty)")
                lines.append("```")
                lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--cpt-model", type=Path, default=None)
    parser.add_argument("--chat-model", type=Path, default=None)
    parser.add_argument("--cpt-valid", type=Path, default=None)
    parser.add_argument("--prompts-file", type=Path, default=None)
    parser.add_argument("--cutoff-year", type=int, required=True)
    parser.add_argument("--domain-name", type=str, default="target-domain")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=140)
    parser.add_argument("--temp", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--seed", type=int, default=1939)
    args = parser.parse_args()

    if args.prompts_file and args.prompts_file.exists():
        prompts = [json.loads(l) for l in args.prompts_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        prompts = default_prompts(args.domain_name, args.cutoff_year)

    stages: list[tuple[str, Path, bool]] = [("Base (1899)", args.base_model.resolve(), False)]
    if args.cpt_model and args.cpt_model.exists():
        stages.append(("Phase 1 CPT", args.cpt_model.resolve(), False))
    if args.chat_model and args.chat_model.exists():
        stages.append(("Phase 2 Chat", args.chat_model.resolve(), True))

    results = []
    for label, path, use_chat in stages:
        print(f"==> Evaluating {label}: {path}")
        res = evaluate_checkpoint(
            label=label,
            model_path=path,
            prompts=prompts,
            valid_path=args.cpt_valid.resolve() if args.cpt_valid else None,
            max_tokens=args.max_tokens,
            temp=args.temp,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            seed=args.seed,
            use_chat_template=use_chat,
        )
        results.append(res)
        dv = res.get("domain_valid") or {}
        print(
            f"    val_ppl={dv.get('perplexity', '-')} | avg_words={res['avg_words']} | "
            f"non_fragment={res['non_fragment_rate']:.0%}"
        )

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "outputs.jsonl").open("w", encoding="utf-8") as handle:
        for r in results:
            handle.write(json.dumps(r, ensure_ascii=False) + "\n")
    report_md = render_markdown_report(results, args.domain_name, args.cutoff_year)
    (out_dir / "report.md").write_text(report_md, encoding="utf-8")
    print(f"Wrote {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
