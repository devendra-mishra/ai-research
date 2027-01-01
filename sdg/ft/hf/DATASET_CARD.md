---
license: apache-2.0
language:
- en
task_categories:
- question-answering
- text-generation
tags:
- synthetic
- e2e-cloud
- e2e-networks
- documentation
- sft
size_categories:
- 1K<n<10K
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.jsonl
  - split: test
    path: data/test.jsonl
---

# E2E Cloud Docs Q&A (synthetic)

7,227 synthetic single-turn question–answer pairs about [E2E Cloud](https://docs.e2enetworks.com) (MyAccount, TIR
and their APIs), for supervised fine-tuning of documentation assistants. Used to train
[{{MODEL_REPO}}](https://huggingface.co/{{MODEL_REPO}}).

## Format

Chat format, one JSON object per line:

```json
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}],
 "source": "https://docs.e2enetworks.com/...", "platform": "TIR", "product": "...", "id": "..."}
```

| Split | Rows |
|---|---|
| train | 6,927 |
| test | 300 (the held-out set used in the model's evaluation) |

## How it was made

1. **Source:** the Markdown copies of all 1,510 content pages on docs.e2enetworks.com (Dec 2026), found through the
   sitemap. API category index pages, which only list links, were skipped.
2. **Chunking:** pages split on `##` headings into sections of up to ~1,100 words, giving 1,759 sections.
3. **Generation:** Qwen3-235B-A22B-Instruct-2507-FP8 (vLLM, temperature 0.7) wrote 2–8 pairs per section (at most 4 for
   API reference pages). It was instructed to phrase questions as real customers would, use only facts from the
   section, and format answers with numbered steps, **bold** UI labels and `backticks` for parameters.
4. **Filtering:** removed malformed outputs (6 sections), phrasing such as "the passage" or "mentioned above" (7 pairs)
   and duplicate questions (35 pairs). Site-relative links were rewritten to absolute docs URLs.

By source section: TIR 2,724 · MyAccount 2,465 · API reference 2,038.

## Limitations

- Answers are model-generated and were not reviewed by people; a small share may be wrong or incomplete.
- Single-turn only, and every question is answerable from the docs. There are no examples of declining to answer.
- Reflects the documentation as of December 2026.
