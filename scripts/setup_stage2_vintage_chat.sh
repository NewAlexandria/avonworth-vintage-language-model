#!/usr/bin/env bash
# Set up Stage 2: period-agnostic vintage LoRA CPT + conversational SFT on Apple Silicon (mlx-lm).
#
# Usage:
#   bash scripts/setup_stage2_vintage_chat.sh \
#     --input-dir data/poc-kron1939/cleaned \
#     --cutoff-year 1939 \
#     --domain-name kron1939 \
#     [--model-size 345M|1.2B] \
#     [--out-dir data/stage2-vintage-chat/<run>] \
#     [--cpt-iters 200] [--sft-iters 300] \
#     [--max-backbone 3000] [--max-domain-pairs 400] \
#     [--custom-pairs path/to/pairs.jsonl] \
#     [--include-adversarial] \
#     [--run-all]
#
# All downloaded models, SFT caches, adapters, and eval reports stay under
# gitignored data/stage2-vintage-chat/.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

INPUT_DIR=""
CUTOFF_YEAR=""
DOMAIN_NAME="target-domain"
MODEL_SIZE="1.2B"
OUT_DIR=""
CPT_ITERS=200
SFT_ITERS=300
MAX_BACKBONE=3000
MAX_DOMAIN_PAIRS=400
CUSTOM_PAIRS=""
INCLUDE_ADVERSARIAL=0
RUN_ALL=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --input-dir) INPUT_DIR="$2"; shift 2 ;;
        --cutoff-year) CUTOFF_YEAR="$2"; shift 2 ;;
        --domain-name) DOMAIN_NAME="$2"; shift 2 ;;
        --model-size) MODEL_SIZE="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --cpt-iters) CPT_ITERS="$2"; shift 2 ;;
        --sft-iters) SFT_ITERS="$2"; shift 2 ;;
        --max-backbone) MAX_BACKBONE="$2"; shift 2 ;;
        --max-domain-pairs) MAX_DOMAIN_PAIRS="$2"; shift 2 ;;
        --custom-pairs) CUSTOM_PAIRS="$2"; shift 2 ;;
        --include-adversarial) INCLUDE_ADVERSARIAL=1; shift ;;
        --run-all) RUN_ALL=1; shift ;;
        -h|--help)
            sed -n '2,20p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

if [[ -z "$INPUT_DIR" || -z "$CUTOFF_YEAR" ]]; then
    echo "Required: --input-dir <dir-with-txt-files> --cutoff-year <YYYY>" >&2
    exit 1
fi
if [[ ! -d "$INPUT_DIR" ]]; then
    echo "Input directory does not exist: $INPUT_DIR" >&2
    exit 1
fi
if (( CUTOFF_YEAR < 1899 )); then
    echo "Cutoff year ($CUTOFF_YEAR) precedes Mr.Chatterbox's 1899 base cutoff. Choose a >= 1899 cutoff or train from scratch." >&2
    exit 1
fi

case "$MODEL_SIZE" in
    345M)
        HF_MODEL_REPO="tventurella/Mr.Chatterbox-345M"
        LORA_LAYERS=16
        BATCH_SIZE=4
        GRAD_ACCUM=1
        ;;
    500M)
        HF_MODEL_REPO="tventurella/Mr.Chatterbox-500M"
        LORA_LAYERS=16
        BATCH_SIZE=4
        GRAD_ACCUM=1
        ;;
    1.2B)
        HF_MODEL_REPO="tventurella/Mr.Chatterbox-1.2B"
        LORA_LAYERS=16
        BATCH_SIZE=2
        GRAD_ACCUM=2
        ;;
    *)
        echo "Unsupported --model-size: $MODEL_SIZE (choose 345M, 500M, or 1.2B)" >&2
        exit 1
        ;;
esac

if ! command -v uv >/dev/null 2>&1; then
    echo "uv is required: https://docs.astral.sh/uv/" >&2
    exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
    if command -v python3.12 >/dev/null 2>&1; then
        PYTHON_BIN="$(command -v python3.12)"
    else
        echo "Python 3.12 is required for the isolated MLX environment." >&2
        exit 1
    fi
fi

STAGE2_ROOT="$REPO_ROOT/data/stage2-vintage-chat"
VENV_DIR="$STAGE2_ROOT/.venv"
MODELS_CACHE="$STAGE2_ROOT/models"
BACKBONE_CACHE="$STAGE2_ROOT/sft_backbone/data/train.jsonl"
RUN_DIR="${OUT_DIR:-$STAGE2_ROOT/${DOMAIN_NAME}-${MODEL_SIZE}}"
MODEL_LOCAL_DIR="$MODELS_CACHE/Mr.Chatterbox-${MODEL_SIZE}"

mkdir -p "$STAGE2_ROOT" "$MODELS_CACHE" "$RUN_DIR"

echo "==> Stage 2 vintage LoRA chat setup"
echo "    repo:        $REPO_ROOT"
echo "    input:       $INPUT_DIR"
echo "    domain:      $DOMAIN_NAME (cutoff $CUTOFF_YEAR)"
echo "    base model:  $HF_MODEL_REPO"
echo "    run dir:     $RUN_DIR"

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    echo "==> Creating isolated Python 3.12 MLX environment at $VENV_DIR"
    uv venv --python "$PYTHON_BIN" "$VENV_DIR"
fi

echo "==> Installing mlx-lm and tokenizer dependencies"
uv pip install --python "$VENV_DIR/bin/python" \
    'mlx>=0.24' 'mlx-lm>=0.24' 'transformers>=4.48' 'tokenizers>=0.21' \
    'huggingface_hub>=0.28' 'pyyaml>=6.0'

PY="$VENV_DIR/bin/python"

echo "==> Downloading and normalizing $HF_MODEL_REPO snapshot"
"$PY" - "$HF_MODEL_REPO" "$MODEL_LOCAL_DIR" <<'PY'
import json
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

repo_id = sys.argv[1]
local_dir = Path(sys.argv[2])
local_dir.mkdir(parents=True, exist_ok=True)

snapshot_download(
    repo_id=repo_id,
    local_dir=str(local_dir),
    allow_patterns=[
        "config.json",
        "generation_config.json",
        "model.safetensors",
        "model-*.safetensors",
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ],
)

# Normalize tokenizer_config.json for cross-version transformers + mlx-lm chat compatibility.
tok_cfg_path = local_dir / "tokenizer_config.json"
cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
cfg["eos_token"] = "<|endoftext|>"
cfg["pad_token"] = "<|endoftext|>"
cfg["chat_template"] = (
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}<|system|>"
    "{% elif message['role'] == 'user' %}<|user|>"
    "{% elif message['role'] == 'assistant' %}<|assistant|>"
    "{% else %}{{ raise_exception('Unsupported role: ' + message['role']) }}{% endif %}"
    "{{ message['content'] }}<|end|>"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)
tok_cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

# Verify mlx-lm tokenizer loads cleanly and renders the chat template with atomic special tokens.
from mlx_lm.tokenizer_utils import load as load_tokenizer
tok = load_tokenizer(local_dir)
sample = [{"role": "user", "content": "Good day."}, {"role": "assistant", "content": "Good day to you."}]
rendered = tok.apply_chat_template(sample, tokenize=False, add_generation_prompt=False)
assert "<|user|>Good day.<|end|><|assistant|>Good day to you.<|end|>" == rendered, rendered
end_ids = tok.encode("<|end|>", add_special_tokens=False)
assert len(end_ids) == 1, f"<|end|> should be atomic, got {end_ids}"
print(f"Normalized snapshot ready at {local_dir} (end_token_id={end_ids[0]})")
PY

echo "==> Auditing tokenizer vocabulary coverage on target corpus"
"$PY" "$REPO_ROOT/scripts/audit_vocab_coverage.py" \
    --input-dir "$INPUT_DIR" \
    --tokenizer "$MODEL_LOCAL_DIR/tokenizer.json" \
    --output "$RUN_DIR/vocab_audit.json"

echo "==> Preparing Phase 1 prose-filtered CPT dataset"
"$PY" "$REPO_ROOT/scripts/prepare_stage2_cpt.py" \
    --input-dir "$INPUT_DIR" \
    --output-dir "$RUN_DIR/cpt" \
    --cutoff-year "$CUTOFF_YEAR" \
    --domain-name "$DOMAIN_NAME"

echo "==> Preparing Phase 2 vintage conversational SFT dataset"
SFT_ARGS=(
    --kept-prose "$RUN_DIR/cpt/kept_prose.jsonl"
    --output-dir "$RUN_DIR/sft"
    --cutoff-year "$CUTOFF_YEAR"
    --domain-name "$DOMAIN_NAME"
    --backbone-cache "$BACKBONE_CACHE"
    --max-backbone "$MAX_BACKBONE"
    --max-domain-pairs "$MAX_DOMAIN_PAIRS"
)
if [[ "$INCLUDE_ADVERSARIAL" == 1 ]]; then
    SFT_ARGS+=(--include-adversarial)
fi
if [[ -n "$CUSTOM_PAIRS" ]]; then
    SFT_ARGS+=(--custom-pairs "$CUSTOM_PAIRS")
fi
"$PY" "$REPO_ROOT/scripts/prepare_stage2_sft.py" "${SFT_ARGS[@]}"

# Emit mlx-lm YAML configs for Phase 1 CPT and Phase 2 SFT.
CPT_VAL_EVERY=$(( CPT_ITERS < 50 ? CPT_ITERS : 50 ))
SFT_VAL_EVERY=$(( SFT_ITERS < 50 ? SFT_ITERS : 50 ))
CPT_WARMUP=$(( CPT_ITERS / 10 ))
SFT_WARMUP=$(( SFT_ITERS / 10 ))
(( CPT_WARMUP < 5 )) && CPT_WARMUP=5
(( SFT_WARMUP < 5 )) && SFT_WARMUP=5

cat > "$RUN_DIR/phase1_cpt_config.yaml" <<EOF
model: "$MODEL_LOCAL_DIR"
train: true
fine_tune_type: lora
data: "$RUN_DIR/cpt"
seed: 1939
num_layers: $LORA_LAYERS
batch_size: $BATCH_SIZE
grad_accumulation_steps: $GRAD_ACCUM
iters: $CPT_ITERS
val_batches: 20
learning_rate: 5e-5
steps_per_report: 10
steps_per_eval: $CPT_VAL_EVERY
save_every: $CPT_ITERS
max_seq_length: 1024
grad_checkpoint: true
mask_prompt: false
adapter_path: "$RUN_DIR/adapters/phase1_cpt"
lora_parameters:
  rank: 16
  dropout: 0.05
  scale: 32.0
lr_schedule:
  name: cosine_decay
  warmup: $CPT_WARMUP
  arguments: [5e-5, $CPT_ITERS, 1e-6]
EOF

cat > "$RUN_DIR/phase2_sft_config.yaml" <<EOF
model: "$RUN_DIR/fused_phase1_cpt"
train: true
fine_tune_type: lora
data: "$RUN_DIR/sft"
seed: 1939
num_layers: $LORA_LAYERS
batch_size: $BATCH_SIZE
grad_accumulation_steps: $GRAD_ACCUM
iters: $SFT_ITERS
val_batches: 20
learning_rate: 3e-5
steps_per_report: 10
steps_per_eval: $SFT_VAL_EVERY
save_every: $SFT_ITERS
max_seq_length: 1024
grad_checkpoint: true
mask_prompt: true
adapter_path: "$RUN_DIR/adapters/phase2_sft"
lora_parameters:
  rank: 16
  dropout: 0.05
  scale: 32.0
lr_schedule:
  name: cosine_decay
  warmup: $SFT_WARMUP
  arguments: [3e-5, $SFT_ITERS, 1e-6]
EOF

cat > "$RUN_DIR/run_phase1_cpt.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
echo "==> Phase 1: Domain CPT LoRA ($DOMAIN_NAME, $MODEL_SIZE)"
"$PY" -m mlx_lm lora --config "$RUN_DIR/phase1_cpt_config.yaml"
echo "==> Fusing Phase 1 CPT adapter into $RUN_DIR/fused_phase1_cpt"
rm -rf "$RUN_DIR/fused_phase1_cpt"
"$PY" -m mlx_lm fuse \
    --model "$MODEL_LOCAL_DIR" \
    --adapter-path "$RUN_DIR/adapters/phase1_cpt" \
    --save-path "$RUN_DIR/fused_phase1_cpt"
EOF
chmod +x "$RUN_DIR/run_phase1_cpt.sh"

cat > "$RUN_DIR/run_phase2_sft.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
if [[ ! -d "$RUN_DIR/fused_phase1_cpt" ]]; then
    echo "Run Phase 1 CPT first: bash $RUN_DIR/run_phase1_cpt.sh" >&2
    exit 1
fi
echo "==> Phase 2: Vintage conversational SFT LoRA ($DOMAIN_NAME, $MODEL_SIZE)"
"$PY" -m mlx_lm lora --config "$RUN_DIR/phase2_sft_config.yaml"
echo "==> Fusing Phase 2 Chat adapter into $RUN_DIR/fused_phase2_chat"
rm -rf "$RUN_DIR/fused_phase2_chat"
"$PY" -m mlx_lm fuse \
    --model "$RUN_DIR/fused_phase1_cpt" \
    --adapter-path "$RUN_DIR/adapters/phase2_sft" \
    --save-path "$RUN_DIR/fused_phase2_chat"
EOF
chmod +x "$RUN_DIR/run_phase2_sft.sh"

cat > "$RUN_DIR/run_eval.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
"$PY" "$REPO_ROOT/scripts/run_stage2_eval.py" \
    --base-model "$MODEL_LOCAL_DIR" \
    --cpt-model "$RUN_DIR/fused_phase1_cpt" \
    --chat-model "$RUN_DIR/fused_phase2_chat" \
    --cpt-valid "$RUN_DIR/cpt/valid.jsonl" \
    --cutoff-year "$CUTOFF_YEAR" \
    --domain-name "$DOMAIN_NAME" \
    --output-dir "$RUN_DIR/eval"
EOF
chmod +x "$RUN_DIR/run_eval.sh"

echo
echo "==> Stage 2 setup complete"
echo "Run Phase 1 (Domain CPT + Fuse):"
echo "  bash $RUN_DIR/run_phase1_cpt.sh"
echo "Run Phase 2 (Conversational SFT + Fuse):"
echo "  bash $RUN_DIR/run_phase2_sft.sh"
echo "Run Phase 3 (Side-by-side Eval + Leakage Probes):"
echo "  bash $RUN_DIR/run_eval.sh"

if [[ "$RUN_ALL" == 1 ]]; then
    bash "$RUN_DIR/run_phase1_cpt.sh"
    bash "$RUN_DIR/run_phase2_sft.sh"
    bash "$RUN_DIR/run_eval.sh"
fi
