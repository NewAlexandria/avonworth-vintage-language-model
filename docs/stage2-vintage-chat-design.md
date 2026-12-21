# Stage 2 design & model card draft: Period-agnostic vintage LoRA chat

Stage 1 (`kron1939-d4`) proved end-to-end from-scratch training on a tiny (~463k-token) OCR corpus, producing domain vocabulary mixed with equation fragments. Stage 2 solves sentence fluency and conversational turn-taking while keeping the vintage cutoff claim intact and staying practical on a 24 GB Apple Silicon Mac.

## Vintage claim and era flexibility

- **Base checkpoint cutoff:** 31 December 1899 (`tventurella/Mr.Chatterbox-1.2B`, or `tventurella/Mr.Chatterbox-345M` for fast smoke runs).
- **Target cutoff:** Configurable per run via `--cutoff-year` (e.g., `1939` for Kron 1938–1939, `1955` for a mid-century corpus, or the Avonworth collection cutoff once intake completes).
- **Cutoff legality rule:** Per [`docs/avonworth-vintage-lm-method.md`](avonworth-vintage-lm-method.md), continued pretraining is valid whenever `base_cutoff <= target_cutoff`. Because 1899 precedes every 20th-century target period, the same base checkpoint can be adapted to any late-1800s through mid-1900s voice without introducing modern post-cutoff knowledge.
- **Assistant-reply invariant:** No modern LLM writes assistant replies or rewrites outputs at inference time. Conversational SFT uses verbatim period text from `tventurella/Mr.Chatterbox-SFT` (`reply_type == "corpus"`, filtered by cutoff) plus verbatim sentence-bounded prose paragraphs mined from the target corpus.

## Why `Mr.Chatterbox-1.2B` over `gpt1900-d26-22btok`

- **Architecture and Apple Silicon memory:** `Mr.Chatterbox-*` checkpoints are standard Hugging Face `LlamaForCausalLM` (`safetensors`, tied embeddings, SwiGLU, RoPE, 2048 context). They run natively with `mlx-lm` LoRA (~4–6 GB unified memory for `1.2B`, ~1.5 GB for `345M`). By contrast, `mhla/gpt1900-d26-22btok` is 1.68B parameters in a custom `nanochat.gpt.GPT` architecture (ResFormer value embeddings, `relu^2`, pickle tokenizer) without native `mlx-lm` or `peft` LoRA support, and full-parameter training exceeds 24 GB unified memory.
- **Built-in chat tokens:** The `Mr.Chatterbox` tokenizer (`victoriana-v2-65536`) already reserves `<|system|>`, `<|user|>`, `<|assistant|>`, `<|end|>`, and `<|endoftext|>` as atomic special tokens.
- **License posture:** `Mr.Chatterbox` weights and `Mr.Chatterbox-SFT` are licensed **CC BY-NC-SA 4.0** (noncommercial, share-alike). That fits internal research and Avonworth Historical Society work. If MIT weights are ever required for commercial redistribution, keep `gpt1900` as the fallback path.

## Handling late-period and specialized vocabulary

`Mr.Chatterbox` uses a 65,536-vocabulary **ByteLevel BPE** tokenizer (`vendor/mr.chatterbox/tokenizer/victoriana-v2-65536/tokenizer.json`).

- **Zero `<unk>` tokens:** Any word coined after 1899 or absent from the 19th-century pretraining corpus is decomposed losslessly into 1–4 subword morphemes or bytes (for example, `tensor` -> 2 tokens, `impedance` -> 2, `radar` -> 2, `transistor` -> 3, `diakoptics` -> 4, `semiconductor` -> 4).
- **Pre-training audit:** `scripts/audit_vocab_coverage.py` measures `chars/token`, `<unk>` count, and the most frequent domain words splitting into `>= 3` subwords before training begins.
- **Adapter policy:** On corpora under ~5M tokens, embeddings remain frozen (protecting general English grammar on tied embeddings) while LoRA adapts attention and MLP projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) so the model learns how to compose and contextualize new subword sequences. Vocabulary expansion / embedding unfreezing is reserved for much larger domain corpora (`>= 5M` tokens) if the audit flags severe fragmentation (`chars/token < 3.0`).

## Two-phase training pipeline

1. **Phase 1 — Domain Continued Pretraining (CPT) LoRA (`prepare_stage2_cpt.py` + `mlx_lm.lora` + `mlx_lm.fuse`):**
   - Applies a digit-robust prose-quality gate (letter ratio and complete-sentence density) to exclude equation tables and broken OCR fragments.
   - Logs any post-cutoff years or modern editorial banners to `leakage_log.jsonl`.
   - Trains a LoRA adapter on `{"text": ...}` JSONL with held-out validation tracking, then fuses it into a local Phase-1 domain-adapted checkpoint.
2. **Phase 2 — Vintage Conversational SFT LoRA (`prepare_stage2_sft.py` + `mlx_lm.lora`):**
   - Normalizes the local snapshot’s `tokenizer_config.json` to set `pad_token = "<|endoftext|>"` and the verified `<|user|>`/`<|assistant|>`/`<|end|>` chat template.
   - Combines a cutoff-filtered, non-adversarial slice of `tventurella/Mr.Chatterbox-SFT` with verbatim sentence-bounded prose Q&A pairs mined from the target corpus (plus optional steward-reviewed `--custom-pairs` JSONL).
   - Trains with `mask_prompt: true` so loss is computed only on assistant turns.
3. **Phase 3 — Side-by-side Evaluation (`run_stage2_eval.py`):**
   - Evaluates Base, Phase 1 CPT, and Phase 2 Chat checkpoints on held-out domain loss, conversational prompts, sentence-completeness metrics, and cutoff leakage probes keyed to `--cutoff-year`.

## Retargeting to another period (e.g., 1950s or Avonworth collection)

Point `--input-dir` at any directory of `.txt` files and update `--cutoff-year` and `--domain-name`:

```bash
bash scripts/setup_stage2_vintage_chat.sh \
  --input-dir /path/to/1950s-cleaned-texts \
  --cutoff-year 1955 \
  --domain-name example-1955 \
  --model-size 1.2B
```

Keep all downloaded weights, SFT caches, extracted texts, adapters, and evaluation logs under gitignored `data/stage2-vintage-chat/`.

## Rights and release posture

- Do not commit in-copyright source texts, `Mr.Chatterbox` weights, or trained adapters to this repository.
- Review `leakage_log.jsonl` and `eval/report.md` before sharing any interactive demo.
- Historical text reproduces period social and scientific attitudes; label any demo as a historical artifact rather than reliable modern advice.
