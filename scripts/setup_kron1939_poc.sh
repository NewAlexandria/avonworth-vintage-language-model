#!/usr/bin/env bash
# Prepare the Kron 1939 vintage-LM proof of concept so training can start.
#
# Required:
#   PHYSICS_ROOT  path to the local physics folder that contains Electro-dynamics/
#
# Optional:
#   POC_OUT       output directory (default: <repo>/data/poc-kron1939)
#   --train       after setup, run the Mac-sized from-scratch training command
#
# This script does not download Inkling, Talkie, GPT-1900, or Chatterbox weights.

set -euo pipefail

TRAIN=0
for arg in "$@"; do
    case "$arg" in
        --train) TRAIN=1 ;;
        -h|--help)
            sed -n '2,14p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown argument: $arg" >&2
            exit 1
            ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
GPT1900_DIR="$REPO_ROOT/vendor/gpt1900"
POC_OUT="${POC_OUT:-$REPO_ROOT/data/poc-kron1939}"
VOCAB_SIZE=4096

if [[ -z "${PHYSICS_ROOT:-}" ]]; then
    echo "Set PHYSICS_ROOT to the local physics folder that contains Electro-dynamics/." >&2
    exit 1
fi
if [[ ! -d "$PHYSICS_ROOT/Electro-dynamics" ]]; then
    echo "PHYSICS_ROOT does not contain Electro-dynamics/: $PHYSICS_ROOT" >&2
    exit 1
fi
if [[ ! -f "$GPT1900_DIR/pyproject.toml" ]]; then
    echo "GPT-1900 submodule is missing. Run: git submodule update --init --recursive" >&2
    exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
    echo "uv is required: https://docs.astral.sh/uv/" >&2
    exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
    if command -v python3.12 >/dev/null 2>&1; then
        PYTHON_BIN="$(command -v python3.12)"
    else
        echo "Python 3.12 is required because GPT-1900 pins torch 2.9.1." >&2
        exit 1
    fi
fi

echo "==> Kron 1939 POC setup"
echo "    repo:        $REPO_ROOT"
echo "    physics:     $PHYSICS_ROOT"
echo "    output:      $POC_OUT"
echo "    python:      $PYTHON_BIN"

mkdir -p "$POC_OUT"

echo "==> Creating GPT-1900 Python 3.12 environment"
cd "$GPT1900_DIR"
if [[ ! -x .venv/bin/python ]]; then
    uv venv --python "$PYTHON_BIN" .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
if [[ "$(uname -s)" == Darwin ]]; then
    # GPT-1900's lockfile pulls CUDA-only wheels such as nvidia-cudnn-frontend.
    # Install the packages needed for tokenizer training and from-scratch MPS/CPU runs.
    echo "==> Installing GPT-1900 Mac training subset"
    uv pip install --python .venv/bin/python 'torch==2.9.1' --index-url https://download.pytorch.org/whl/cpu
    uv pip install --python .venv/bin/python \
        numpy pyarrow rustbpe tiktoken 'tokenizers>=0.22.0,<1' regex requests wandb psutil filelock pyyaml jinja2 tqdm
else
    uv sync --extra cpu --python "$PYTHON_BIN"
fi

echo "==> Assembling and cleaning the 1938/1939 Kron corpus"
python "$REPO_ROOT/scripts/prepare_kron1939_corpus.py" \
    --physics-root "$PHYSICS_ROOT" \
    --output-dir "$POC_OUT"

export NANOCHAT_BASE_DIR="$POC_OUT/nanochat"
mkdir -p "$NANOCHAT_BASE_DIR/base_data"

echo "==> Training a POC BPE tokenizer on the Kron corpus"
python -m scripts.tok_train \
    --max-chars=5000000 \
    --doc-cap=10000 \
    --vocab-size="$VOCAB_SIZE"
python - <<'PY'
from nanochat.tokenizer import get_tokenizer
tok = get_tokenizer()
sample = "The transformation tensor of the interconnection."
ids = tok.encode(sample)
decoded = tok.decode(ids)
assert decoded == sample, (decoded, sample)
print(f"Tokenizer vocab size: {tok.get_vocab_size()}")
print(f"Round-trip sample tokens: {len(ids)}")
PY

TRAIN_CMD=$(cat <<EOF
cd "$GPT1900_DIR" && source .venv/bin/activate && \\
NANOCHAT_BASE_DIR="$NANOCHAT_BASE_DIR" WANDB_RUN=dummy \\
python -m scripts.base_train \\
    --depth=4 \\
    --head-dim=64 \\
    --window-pattern=L \\
    --max-seq-len=512 \\
    --device-batch-size=8 \\
    --total-batch-size=4096 \\
    --eval-every=50 \\
    --eval-tokens=16384 \\
    --core-metric-every=-1 \\
    --sample-every=50 \\
    --num-iterations=200 \\
    --device-type=mps \\
    --run=dummy \\
    --model-tag=kron1939-d4
EOF
)

GENERATE_CMD=$(cat <<EOF
cd "$GPT1900_DIR" && source .venv/bin/activate && \\
NANOCHAT_BASE_DIR="$NANOCHAT_BASE_DIR" \\
python -m scripts.generate --model-tag kron1939-d4 -p "The transformation tensor" --max-tokens 80 --device-type mps
EOF
)

cat > "$POC_OUT/train_command.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
$TRAIN_CMD
EOF
chmod +x "$POC_OUT/train_command.sh"

cat > "$POC_OUT/NEXT_STEPS.txt" <<EOF
Kron 1939 POC setup is complete.

Train:
$TRAIN_CMD

After a checkpoint exists, generate:
$GENERATE_CMD

Local outputs (gitignored):
  $POC_OUT/manifest.json
  $POC_OUT/leakage_log.jsonl
  $POC_OUT/nanochat/tokenizer
  $POC_OUT/nanochat/base_data
EOF

echo
echo "==> Setup complete"
echo "Measured corpus:"
python - <<PY
import json
from pathlib import Path
manifest = json.loads(Path("$POC_OUT/manifest.json").read_text())
print(f"  cleaned_chars: {manifest['cleaned_chars']:,}")
print(f"  estimated_tokens: {manifest['estimated_tokens_chars_div_4']:,}")
print(f"  train_chunks: {manifest['train_chunks']}")
print(f"  val_chunks: {manifest['val_chunks']}")
print(f"  leakage_events: {manifest['leakage_events']}")
PY
echo
echo "Start training with:"
echo "  bash $POC_OUT/train_command.sh"
echo
echo "Or re-run setup with --train to launch the Mac-sized training job now."

if [[ "$TRAIN" == 1 ]]; then
    echo "==> --train set; starting from-scratch POC training"
    bash "$POC_OUT/train_command.sh"
fi
