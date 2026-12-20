# Method: a vintage language model from the Avonworth Historical Society collection

This document is a working recipe for producing a vintage language model from the Avonworth Historical Society’s private special collection. The collection is not in this repository yet. The steps below stay collection-agnostic until intake, then specialize to the actual holdings.

A vintage language model is trained only on text that existed on or before a chosen knowledge cutoff. The public reference for this project is Talkie, a 13B model trained on pre-1931 English text ([report snapshot](../papers/talkie/introducing-talkie.html)). Talkie released inference code in [`vendor/talkie`](../vendor/talkie) and did not release training code or its 260-billion-token corpus. For a historical-society collection, the practical templates are the smaller from-scratch projects in [`vendor/mr.chatterbox`](../vendor/mr.chatterbox) and [`vendor/gpt1900`](../vendor/gpt1900).

The Avonworth Historical Society collects artifacts, stories, and images from Ben Avon, Ben Avon Heights, Emsworth, Ohio Township, and Kilbuck Township. A local collection of that kind is usually far smaller than Talkie’s corpus. The method therefore starts with inventory and rights, then chooses a training regime from the measured token count.

## 1. Define the vintage claim

Write down the claim before any training run:

- **Cutoff date.** Choose it from the collection, not from Talkie’s 31 December 1930 public-domain date. The cutoff is the last date whose texts may enter training.
- **Scope.** Decide whether the model represents the society collection alone, or the collection plus other dated public texts from the same period.
- **Use.** Decide whether the model is an internal research tool, a supervised public exhibit, or a released checkpoint.

A true vintage model learns its tokenizer, weights, and post-training data from material at or before the cutoff. Continued pretraining is allowed only from a vintage checkpoint whose own cutoff is on or before the collection cutoff. A modern pretrained checkpoint already contains later knowledge, so it cannot support a vintage claim.

Record the claim in a one-page model card draft before digitization begins. Every later filter, mix, and evaluation should be checkable against that card.

## 2. Rights and stewardship

Treat the collection as archival material first and training data second.

Inventory, for every item or series:

- Donor or depositor restrictions
- Copyright status and publication date
- Unpublished manuscripts, letters, and oral histories
- Personal data about living people
- Whether the society may train a model, show outputs, or release weights
- Whether the society may mix the item with public corpora

Keep restricted material in a separate store. Training, evaluation, and any public demo may use only items cleared for that use. If a donor allows research access and forbids model training, honor that limit.

Local histories, minutes, photographs with captions, and family papers often have tighter restrictions than published books. Photograph captions and finding aids written recently are modern text even when they describe old objects. Date the description separately from the object.

## 3. Digitize without future leakage

Pre-digital collections enter a model only after transcription. Talkie found that conventional OCR of historical pages recovered about 30 percent of the learning efficiency of human transcription, and that regex cleaning recovered some of the rest. Talkie also found that modern vision-language OCR can insert later facts into the transcription.

Preferred order:

1. Existing human transcriptions held by the society
2. Classical OCR on clean scans, followed by deterministic cleaning
3. Human correction of OCR on high-value items
4. Vision-language OCR only behind a leakage review that compares the transcription to the page image

Cleaning should fix layout artifacts: hyphenation across line breaks, running headers, page numbers, and repeated scanner noise. Cleaning should not rewrite period spelling, dialect, or offensive wording. Ranke-4B’s notes in [`vendor/history-llms`](../vendor/history-llms) make the same distinction: filter for legibility, and leave historical content intact.

Store three layers for each item:

- Page images or original files
- Raw transcription
- Cleaned transcription used for training

Keep the mapping from cleaned text back to the catalog record.

## 4. Date and strip

The date that matters is the date of the text, usually publication or creation date, not the scan date, accession date, or catalog-record date.

For each document, record:

- Stable collection identifier
- Title
- Creator
- Text date or date range
- Edition or version
- Language
- Source series
- Rights status
- Transcription method
- Whether modern editorial matter was removed

Strip material that did not exist at the cutoff:

- Modern introductions, prefaces, and dust-jacket copy
- Later footnotes, annotations, and errata
- Catalog notes, finding-aid prose, and accession stamps transcribed as text
- File metadata, OCR-engine banners, and download headers
- Later reprints whose added matter cannot be separated from the historical text

If a volume contains both a historical text and a modern introduction, keep only the historical text. If the two cannot be separated, exclude the volume.

GPT-1900’s cleaning scripts in [`vendor/gpt1900/scripts/pre1900_scripts`](../vendor/gpt1900/scripts/pre1900_scripts) are a useful pattern: split by year, reject documents with repeated post-cutoff year references, and reject documents that contain terms coined after the cutoff.

## 5. Filter leakage

Talkie’s 13B model still showed knowledge of the Roosevelt presidency, the New Deal, and some postwar facts. Leakage testing is mandatory.

Run these checks on the cleaned corpus:

1. **Metadata check.** Drop or quarantine any document whose text date is missing, ambiguous, or after the cutoff.
2. **Year-reference check.** Flag documents with several explicit years after the cutoff.
3. **Anachronism n-grams.** Build a list of names, laws, technologies, and local events that begin after the cutoff. Talkie used a document-level n-gram anachronism classifier for this purpose. GPT-1900 used term lists for post-1900 physics.
4. **Editorial-matter check.** Search for phrases typical of modern cataloging, such as “accessed,” “digitized by,” “copyright © 20,” and current municipal names that post-date the cutoff.
5. **Sample audit.** A historian or collection steward reads a random sample of cleaned documents, plus every document flagged by the automatic checks.

Quarantine is better than silent deletion. Keep a leakage log that records the document id, the rule that fired, and the steward’s decision.

After training, probe the model with questions whose answers begin after the cutoff. Local probes matter more than national ones. Examples, once the cutoff is chosen: later municipal consolidations, later school-district changes, later bridge or lock openings, and later street names. A vintage model should fail or speculate on those questions. Confident later facts are evidence of leakage.

## 6. Measure the corpus, then choose a training regime

Count cleaned tokens with a tokenizer trained on the vintage corpus, or estimate tokens as characters divided by four until that tokenizer exists. Then choose a regime.

| Cleaned vintage tokens | Regime | What to do |
| --- | --- | --- |
| Under about 10 million | Catalog and retrieval | Build a dated catalog, search, and reading room. Do not call the result a vintage language model. |
| About 10 million to a few hundred million | Small from-scratch model, or continued pretraining of a cutoff-compatible vintage checkpoint | Use [`vendor/mr.chatterbox`](../vendor/mr.chatterbox) or [`vendor/gpt1900`](../vendor/gpt1900) as the training template. Expect a local voice with limited general knowledge. |
| Hundreds of millions to a few billion, cutoff on or before 1930 | Continued pretraining of `talkie-1930-13b-base` | Use [`vendor/talkie`](../vendor/talkie) for inference checks. Continued pretraining code is not in that repo and must be written separately. |
| Tens of billions or more | Talkie-scale pretraining | Requires a large dated public mix, substantial GPU budget, and a dedicated OCR and leakage pipeline. |

A private special collection will usually land in the first or second row. That is still useful. The society can:

- Train a small model on the collection alone, accepting a narrow local voice
- Continue-pretrain a vintage checkpoint on the collection, if the checkpoint cutoff is compatible
- Mix the collection with public pre-cutoff text from Institutional Books, Common Pile, or Internet Archive sources, filtered with the same rules

If public text is added, keep the society collection as a named source with its own sampling weight, and keep a collection-only evaluation set.

Chinchilla-style training uses on the order of 20 tokens per parameter. Mr. Chatterbox followed that budget: 345M parameters on 7.0B tokens, up to 2.7B parameters on 54.1B tokens. A collection-only run with far fewer tokens should use a smaller model, more epochs, and a held-out collection split. Report the token count and epoch count with the checkpoint.

### Tokenizer

Train a byte-level BPE tokenizer on the vintage corpus. Mr. Chatterbox does this in [`vendor/mr.chatterbox/tokenizer_training`](../vendor/mr.chatterbox/tokenizer_training). A modern tokenizer already encodes later orthography and vocabulary. Reserve special tokens for year, source, and OCR quality if the corpus has those fields, following [`vendor/mr.chatterbox/victoriana_training/tag_schema.py`](../vendor/mr.chatterbox/victoriana_training/tag_schema.py).

### From-scratch training template

For a small from-scratch run:

1. Write parquet shards with `text`, `year`, `source`, and a stable document id, matching the Mr. Chatterbox corpus format.
2. Hold out documents by stable id hash.
3. Train a causal transformer from random initialization with the vintage tokenizer.
4. Track validation loss on held-out collection documents.
5. Save the tokenizer, config, corpus manifest, and leakage log with the checkpoint.

GPT-1900’s pretraining entry point is [`vendor/gpt1900/scripts/base_train.py`](../vendor/gpt1900/scripts/base_train.py). Mr. Chatterbox’s trainer is [`vendor/mr.chatterbox/victoriana_training/train_victoriana.py`](../vendor/mr.chatterbox/victoriana_training/train_victoriana.py).

### Continued pretraining of Talkie

Use this path only when the collection cutoff is on or before 31 December 1930, or when a later Talkie checkpoint with a matching cutoff exists. Download `talkie-1930-13b-base` from Hugging Face when training begins. Do not vendor the weights in this repository. After continued pretraining, re-run the leakage probes. Collection text can add local knowledge; it can also add modern catalog language if stripping was incomplete.

## 7. Vintage post-training

A base model continues text. A conversation model needs post-training data that stays inside the cutoff.

Build instruction data from structured texts in the collection:

- Meeting minutes and annual reports
- Catalogs, accession lists, and finding aids written before the cutoff
- Letters and letter-writing manuals
- Local histories, church and school records, and municipal reports
- Question-and-answer material already present in the collection

Talkie generated instruction pairs from etiquette manuals, letter-writing manuals, cookbooks, dictionaries, encyclopedias, and poetry collections. Mr. Chatterbox kept assistant replies as real period text and wrote or retrieved user turns that fit those replies. Prefer that pattern here: the society’s own sentences should be the model’s answers.

Modern chat transcripts, modern instruction datasets, and modern preference data introduce later style and later facts. Talkie’s instruction-tuned checkpoint used a modern judge and later conversational smoothing, and the authors noted that this shaped the model anachronistically. For a society model, keep post-training inside the cutoff unless the model card states a weaker claim.

If a modern model is used as a helper to draft user questions, review every pair, keep the assistant text historical, and record that helper in the model card.

## 8. Evaluate historically

Evaluate the claim, the local knowledge, and the leakage separately.

**Cutoff probes.** Ask about events after the cutoff, including local events. Score whether the model treats them as unknown.

**Period questions.** Ask about people, places, institutions, and wording that appear in held-out collection documents.

**Surprisingness.** Following Talkie’s use of bits-per-byte on dated event descriptions, measure how surprising post-cutoff local event descriptions are to the base model. A working vintage model should find later events more surprising than earlier ones.

**Held-out collection loss.** Keep a document-level holdout that never enters training or post-training.

**Human review.** A collection steward reads samples for local accuracy, period voice, and leakage. Automatic scores cannot replace that review.

HumanEval, in [`vendor/human-eval`](../vendor/human-eval), is a modern coding benchmark. Talkie used it to study generalization. It is a poor primary metric for an Avonworth society model.

## 9. Release posture

Historical collections contain period views on race, religion, gender, class, immigration, labor, and medicine. A vintage model will reproduce those views because they are in the text. Talkie, Mr. Chatterbox, and Ranke-4B all treat that as a property of the artifact.

For any demo or release:

- State the cutoff, corpus sources, and known leakage
- Keep access controls appropriate to the collection rights
- Provide a content note
- Log prompts and outputs if the society needs an audit trail
- Keep restricted documents out of training and out of retrieval

Do not present the model as a substitute for the archive. It is a statistical reading of the texts that were cleared for training.

## Collection intake checklist

Complete this checklist when the Avonworth special collection is introduced. Fill every field before choosing a training regime.

### Identity

- [ ] Collection name and accession or series identifiers
- [ ] Society contact and steward responsible for rights decisions
- [ ] Physical location and digital location of originals

### Holdings

- [ ] Item count by type: books, newspapers, minutes, letters, photographs with captions, maps, ephemera, oral-history transcripts, other
- [ ] Date span of the texts, with earliest and latest reliable dates
- [ ] Languages
- [ ] Geographic focus, including the five Avonworth communities
- [ ] Published versus unpublished split

### Digitization

- [ ] Share already transcribed by humans
- [ ] Share with existing OCR, and which engine produced it
- [ ] Share available only as images or as physical items
- [ ] Image quality notes: microfilm, bound volumes, handwriting, newsprint
- [ ] Whether page images can be retained beside transcriptions

### Rights

- [ ] Public-domain items
- [ ] In-copyright items the society may use internally
- [ ] Donor restrictions on training, display, or redistribution
- [ ] Privacy limits for living people
- [ ] Items excluded from any model use

### Corpus estimate

- [ ] Cleaned character count
- [ ] Estimated token count
- [ ] Count of documents with reliable text dates
- [ ] Count of documents missing dates
- [ ] Count of documents with modern editorial matter

### Vintage claim after intake

- [ ] Proposed cutoff date and reason
- [ ] Collection-only versus collection-plus-public-mix
- [ ] Internal research, supervised exhibit, or released checkpoint
- [ ] Chosen regime from the token table in section 6
- [ ] Named evaluation holdout

### Local leakage probes

Draft at least ten post-cutoff local questions after the cutoff is chosen. Examples to specialize later:

- [ ] Later municipal or school-district changes
- [ ] Later infrastructure on the Ohio River or rail corridor
- [ ] Later street names, buildings, and institutions
- [ ] Later community events recorded in *The Chronicle* or local papers

## Immediate next actions

Until the collection arrives, this repository holds the public research archive only. After intake:

1. Complete the checklist.
2. Write the one-page model card draft with cutoff, scope, and use.
3. Digitize, date, strip, and leakage-filter a pilot series.
4. Measure tokens and choose the regime.
5. Train or retrieve according to that regime.
6. Re-run leakage probes and steward review before any demo.
