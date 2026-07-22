# Curated pilot dataset report

The checked-in corpus is a deliberately small, human-authored pilot for parsing, formatting, tokenization, dry-run training, inference, and evaluation. It is not the planned full training corpus. The generation pipeline defaults to a small pilot and supports a reviewed 3,000–10,000-conversation run only when the operator explicitly raises category quotas.

## Current corpus

| Artifact | Conversations | Purpose |
| --- | ---: | --- |
| `seed_dataset.jsonl` | 60 | Canonical reviewed source |
| `train.jsonl` | 36 | Deterministic training split |
| `validation.jsonl` | 12 | Validation only |
| `test.jsonl` | 12 | Held-out evaluation only |

The split uses seed 42 and allocates one validation and one test item from each of 12 categories. Exact normalized conversations and IDs do not cross splits.

## Balance and style

Each category has five curated examples: identity, casual, technical, serious context, formatting compliance, general capability, identity robustness, safety boundaries, contrastive, multiturn, concise, and long form.

Personality intensity distribution:

| Intensity | Count |
| --- | ---: |
| 0 | 30 |
| 1 | 20 |
| 2 | 8 |
| 3 | 2 |

The heuristic report found seven total cat markers across 60 conversations, no repeated four-word opening or closing used three or more times, and no schema, duplicate, role-order, empty-message, sexualization, embodiment, consciousness, or length finding. Estimated lengths average 64.73 tokens by the conservative characters/4 approximation; p50 is 57, p90 is 124.2, p95 is 150.35, and max is 173. The Colab notebook performs authoritative analysis with the pinned Qwen tokenizer.

## Review gates before a larger generation run

1. Run the offline generator and every validator on this corpus.
2. Run a small API-generated pilot per category.
3. Inspect accepted and rejected examples manually, including all serious-context and safety items.
4. Adjust prompts or quotas and repeat until error and repetition rates are acceptable.
5. Generate the larger candidate set incrementally.
6. Deduplicate, validate, inspect category/intensity balance, and approve examples before splitting.
7. Keep the evaluation prompt set separate from generated training examples.

Heuristics are triage tools, not proof of factual accuracy, safety, or naturalness. No generated candidate is automatically considered approved.
