# Papers and source snapshots

Retrieved 2026-12-20 for the Avonworth vintage language model archive.

This bibliography covers research artifacts linked from the [Talkie report](https://talkie-lm.com/introducing-talkie) and [Owain Evans vintage LLM talk](https://owainevans.github.io/talk-transcript.html), plus the canonical papers for datasets Talkie names as creation sources.

Third-party documents keep their original copyright and license. Local copies are for research use in this repository.

## Linked reports and papers

| Local file | Title | Source | Notes |
| --- | --- | --- | --- |
| [`talkie/introducing-talkie.html`](talkie/introducing-talkie.html) | Introducing talkie: a 13B vintage language model from 1930 | https://talkie-lm.com/introducing-talkie | HTML snapshot of the Talkie technical report. Authors: Nick Levine, David Duvenaud, Alec Radford. April 2026. |
| [`evans/talk-transcript.html`](evans/talk-transcript.html) | Vintage Large Language Models | https://owainevans.github.io/talk-transcript.html | HTML snapshot of the talk transcript. Author: Owain Evans, 2024. |
| [`evans/vintage_LLMs.pdf`](evans/vintage_LLMs.pdf) | Vintage LLMs (slides) | https://owainevans.github.io/pdfs/vintage_LLMs.pdf | Slide deck for the Evans talk. Video: https://www.youtube.com/watch?v=AA4ophKBK58 |
| [`tlm/A_Model_of_the_Language_Process.calcifer.pdf`](tlm/A_Model_of_the_Language_Process.calcifer.pdf) | A Model of the Language Process | https://www.calcifercomputing.com/tlm/A_Model_of_the_Language_Process.pdf | Calcifer Computing TLM-1 report. Authors: Brandon Duderstadt, Hayden Helm. Talkie cites the HTML report at https://www.calcifercomputing.com/reports/tlm |
| [`tlm/A_Model_of_the_Language_Process.acl2026.pdf`](tlm/A_Model_of_the_Language_Process.acl2026.pdf) | A Model of the Language Process | https://aclanthology.org/2026.acl-long.590.pdf | ACL 2026 published version of the TLM-1 paper. |
| [`contamination/soft-contamination-2602.12413.pdf`](contamination/soft-contamination-2602.12413.pdf) | Soft Contamination Means Benchmarks Test Shallow Generalization | https://arxiv.org/pdf/2602.12413 | arXiv:2602.12413v2. Linked from the Talkie report as “Contamination”. |
| [`humaneval/evaluating-llms-trained-on-code-2107.03374.pdf`](humaneval/evaluating-llms-trained-on-code-2107.03374.pdf) | Evaluating Large Language Models Trained on Code | https://arxiv.org/pdf/2107.03374 | HumanEval / Codex paper. Talkie links the benchmark code at https://github.com/openai/human-eval |

## Canonical papers for named creation sources

| Local file | Title | Source | Notes |
| --- | --- | --- | --- |
| [`institutional-books/institutional-books-1.0-2506.08300.pdf`](institutional-books/institutional-books-1.0-2506.08300.pdf) | Institutional Books 1.0: A 242B token dataset from Harvard Library's collections, refined for accuracy and usability | https://arxiv.org/pdf/2506.08300 | Institutional Data Initiative / Harvard Library. Dataset: https://huggingface.co/datasets/institutional/institutional-books-1.0 |
| [`common-pile/common-pile-v0.1-2506.05209.pdf`](common-pile/common-pile-v0.1-2506.05209.pdf) | The Common Pile v0.1: An 8TB Dataset of Public Domain and Openly Licensed Text | https://arxiv.org/pdf/2506.05209 | CC BY 4.0. Hugging Face org: https://huggingface.co/common-pile |
| [`fineweb/fineweb-2406.17557.pdf`](fineweb/fineweb-2406.17557.pdf) | The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale | https://arxiv.org/pdf/2406.17557 | CC BY 4.0. Used for Talkie’s modern twin, `talkie-web-13b-base`. Dataset: https://huggingface.co/datasets/HuggingFaceFW/fineweb |

## Related URLs not vendored

These are recorded rather than downloaded because they are model weights, large corpora, or live services.

- Talkie models: https://huggingface.co/talkie-lm
  - https://huggingface.co/talkie-lm/talkie-1930-13b-base
  - https://huggingface.co/talkie-lm/talkie-1930-13b-it
  - https://huggingface.co/talkie-lm/talkie-web-13b-base
- Internet Archive: https://archive.org/about/
- NYT “On This Day”: https://archive.nytimes.com/learning.blogs.nytimes.com/on-this-day/
- Ranke-4B / History LLMs: https://github.com/DGoettlich/history-llms
- Mr. Chatterbox: https://www.estragon.news/mr-chatterbox-or-the-modern-prometheus/ and https://github.com/tripv/mr.chatterbox
- Machina Mirabilis / GPT-1900: https://michaelhla.com/blog/machina-mirabilis.html and https://github.com/michaelhla/gpt1900
- TLM-1 code: https://github.com/bstadt/tlm-1-release
- Talkie inference code: https://github.com/talkie-lm/talkie

Talkie has not released its training corpus or training code. See GitHub issue https://github.com/talkie-lm/talkie/issues/10.
