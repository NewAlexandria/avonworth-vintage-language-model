# Model card draft: Kron 1939 physics POC

This is a pipeline proof for a vintage language model. It is not a capable general model, and it is not a substitute for the source books.

## Vintage claim

- **Cutoff.** 31 December 1939. Training text is limited to works dated 1938 and 1939.
- **Scope.** Two Gabriel Kron electrodynamics books, taken from page-level OCR already present in a local physics research folder.
- **Use.** Internal research: prove corpus assembly, tokenizer training, and from-scratch pretraining on this machine.
- **Training regime.** Small causal transformer trained from random initialization with a tokenizer trained on the same POC corpus. No modern pretrained checkpoint is used.

A true vintage model learns its tokenizer, weights, and later post-training data from material at or before the cutoff. This POC follows that constraint. The corpus is far below the method’s 10-million-token floor, so the trained artifact should be read as a local Kron voice with a working pipeline, not as a historical-society or GPT-1900-scale model.

## Sources

| Stable id | Title | Year | Role |
| --- | --- | --- | --- |
| `kron-1938-rotating-machinery` | *The application of tensors to the analysis of rotating electrical machinery* | 1938 | Pretraining |
| `kron-1939-tensor-networks` | *Tensor analysis of networks* | 1939 | Pretraining |

The page OCR files are concatenated in page order, cleaned with deterministic layout fixes, and split into chunks. Period wording is kept. Later reprints, Kron 1951 page texts, and modern PDFs from the same folder are excluded.

Estimated size after cleaning is on the order of 1.8 million characters, or about 465,000 tokens at four characters per token. The setup script writes the measured counts to the local `manifest.json`.

## Rights

The source scans are in-copyright Kron books. Extracted text, parquet shards, tokenizer files, and checkpoints stay in gitignored local directories. Do not publish the corpus or the POC weights without a separate rights review.

## Leakage

The corpus preparer logs pages whose OCR contains year strings after 1939, plus phrases typical of modern catalog or download banners. Those pages stay in the leakage log for review. Isolated later-looking years in this OCR are often equation noise; they are recorded rather than silently rewritten.

After a checkpoint exists, probe it with questions whose answers begin after 1939. Confident later facts would be evidence of leakage.

## Tokenizer and training

- Tokenizer: byte-level BPE trained on the POC corpus only, vocabulary 4,096.
- Trainer: GPT-1900 / nanochat from-scratch path on Apple MPS or CPU.
- Holdout: document chunks reserved by stable id hash, written as the last parquet shard.

## Release posture

Keep this POC internal. Historical technical prose can still carry period assumptions. Do not present generations as engineering advice or as a complete reading of Kron.
