# Avonworth Vintage Language Model

Research archive and method notes for building a vintage language model from the Avonworth Historical Society special collection.

A vintage language model is trained only on text from before a chosen knowledge cutoff. This repository collects the public papers and Git repositories behind [talkie](https://talkie-lm.com/introducing-talkie), a 13B model trained on pre-1931 English text, and documents how the same constraints can be applied to a private historical-society library.

The special collection itself is not in this repository yet. The method for that later work is in [`docs/avonworth-vintage-lm-method.md`](docs/avonworth-vintage-lm-method.md).

## What is here

| Path | Contents |
| --- | --- |
| [`papers/`](papers/) | Downloaded reports, papers, and HTML snapshots, with a bibliography |
| [`docs/avonworth-vintage-lm-method.md`](docs/avonworth-vintage-lm-method.md) | Method for producing a vintage model from the society collection |
| [`docs/poc-kron1939-model-card.md`](docs/poc-kron1939-model-card.md) | Claim, sources, and limits for the Kron 1939 physics POC |
| [`scripts/setup_kron1939_poc.sh`](scripts/setup_kron1939_poc.sh) | Setup script for the first from-scratch physics POC |
| [`vendor/`](vendor/) | Git submodules for Talkie, data pipelines, evaluation, and sibling vintage-LM projects |

Model weights and multi-terabyte corpora are not vendored. Hugging Face and dataset URLs are listed in [`papers/README.md`](papers/README.md).

## Talkie release status

[`vendor/talkie`](vendor/talkie) is an inference library. Talkie has not published training code or the 260-billion-token pre-1931 corpus. Sibling projects under `vendor/` — especially `mr.chatterbox` and `gpt1900` — are the practical templates for a smaller historical-society model.

## Submodules

Pinned to the default-branch commit at clone time on 2026-12-20:

| Path | Upstream | Commit |
| --- | --- | --- |
| [`vendor/talkie`](vendor/talkie) | https://github.com/talkie-lm/talkie | `35317ba3a84861a84c84065bd73faf88ad19329c` |
| [`vendor/common-pile`](vendor/common-pile) | https://github.com/r-three/common-pile | `9457f04a14cb2355ab00023420369d46ffd4a395` |
| [`vendor/institutional-books-pipeline`](vendor/institutional-books-pipeline) | https://github.com/institutional/institutional-books-pipeline | `2e832edc18a8e74dae239a3042955a9e2432de6a` |
| [`vendor/institutional-newspapers-pipeline`](vendor/institutional-newspapers-pipeline) | https://github.com/institutional/institutional-newspapers-pipeline | `ec0124cd7200966d46888e001140b55585a51ca1` |
| [`vendor/human-eval`](vendor/human-eval) | https://github.com/openai/human-eval | `b9453e8f1865df0a0057a1383767caa400acfbcf` |
| [`vendor/datatrove`](vendor/datatrove) | https://github.com/huggingface/datatrove | `441859a817523971db38ced2612b08f80b194d76` |
| [`vendor/history-llms`](vendor/history-llms) | https://github.com/DGoettlich/history-llms | `fe9a2723929b8a199c6b58e65fb0327a19033404` |
| [`vendor/mr.chatterbox`](vendor/mr.chatterbox) | https://github.com/tripv/mr.chatterbox | `54d4312d01cfd3cdd1d4262a84b67f37c6a82531` |
| [`vendor/gpt1900`](vendor/gpt1900) | https://github.com/michaelhla/gpt1900 | `bb624a0980061c0384d96adac2930c64d4b9aff6` |

`history-llms` is an information hub for Ranke-4B. Its training repositories were still marked forthcoming at clone time.

## Clone

```bash
git clone --recurse-submodules <this-repo-url>
# or, after a plain clone:
git submodule update --init --recursive
```

## Kron 1939 physics POC

The first local proof of concept trains a small model from scratch on two Gabriel Kron books dated 1938 and 1939. It does not start from a modern pretrained checkpoint. Setup writes gitignored outputs under `data/poc-kron1939/` and prints the Mac training command.

```bash
export PHYSICS_ROOT="/path/to/physics"
bash scripts/setup_kron1939_poc.sh
bash data/poc-kron1939/train_command.sh
```

See [`docs/poc-kron1939-model-card.md`](docs/poc-kron1939-model-card.md) for the cutoff, corpus limits, and rights notes.

## License notes

Third-party papers and submodules keep their original licenses. See [`papers/README.md`](papers/README.md) and each submodule's license file.
