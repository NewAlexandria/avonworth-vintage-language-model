# Avonworth Vintage Language Model

Research archive and method notes for building a vintage language model from the Avonworth Historical Society special collection.

A vintage language model is trained only on text from before a chosen knowledge cutoff. This repository collects the public papers and Git repositories behind [talkie](https://talkie-lm.com/introducing-talkie), a 13B model trained on pre-1931 English text, and documents how the same constraints can be applied to a private historical-society library.

The special collection itself is not in this repository yet.

## What is here

| Path | Contents |
| --- | --- |
| [`papers/`](papers/) | Downloaded reports, papers, and HTML snapshots, with a bibliography |
| [`docs/avonworth-vintage-lm-method.md`](docs/avonworth-vintage-lm-method.md) | Method for producing a vintage model from the society collection |
| [`vendor/`](vendor/) | Git submodules for Talkie, data pipelines, evaluation, and sibling vintage-LM projects |

Model weights and multi-terabyte corpora are **not** vendored. Hugging Face and dataset URLs are listed in [`papers/README.md`](papers/README.md).

## Talkie release status

[talkie-lm/talkie](https://github.com/talkie-lm/talkie) is an inference library. Talkie has not published training code or the 260-billion-token pre-1931 corpus. Sibling projects under `vendor/` — especially `mr.chatterbox` and `gpt1900` — are the practical templates for a smaller historical-society model.

## Clone

```bash
git clone --recurse-submodules <this-repo-url>
# or, after a plain clone:
git submodule update --init --recursive
```

## License notes

Third-party papers and submodules keep their original licenses. See [`papers/README.md`](papers/README.md) and each submodule's license file.
