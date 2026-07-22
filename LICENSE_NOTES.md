# License and redistribution notes

Verified against the pinned artifacts on 2026-07-22. Licenses and model cards can change; recheck the exact revision before publishing an artifact. This is a factual project record and practical guidance, not legal advice.

## Verified facts

| Component | Verified source | Declared license | Relevant facts |
| --- | --- | --- | --- |
| Repository code | [`gnustella-lab/ocelowo` `LICENSE`](LICENSE), inherited from [`brave/ocelot`](https://github.com/brave/ocelot) | Mozilla Public License 2.0 | MPL-2.0 is file-level copyleft. Modified covered source files must remain available under MPL terms; retain notices. |
| Qwen base weights/config/tokenizer | [`Qwen/Qwen3-VL-4B-Instruct` at `ebb281e`](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/tree/ebb281ec70b05090aa6165b016eac8ec08e71b17) | Apache License 2.0 (model-card metadata) | The repository contains base weights, processor/tokenizer assets, and model configuration. The card describes native Transformers support and 256K context. |
| Brave Ocelot adapter | [`bravesoftware/Ocelot-1-VL` at `fbc4734`](https://huggingface.co/bravesoftware/Ocelot-1-VL/tree/fbc473443eec370c3b551363556ab75d2b485db6) | Apache License 2.0 (model-card metadata) | PEFT LoRA adapter over `Qwen/Qwen3-VL-4B-Instruct`; the adapter config identifies the base and target modules. The card restricts intended use to webpage summarization as a safety/quality statement. |
| Brave quantized serving artifact | [`bravesoftware/Qwen3-VL-4B-Instruct-W4A16`](https://huggingface.co/bravesoftware/Qwen3-VL-4B-Instruct-W4A16) | Apache License 2.0 (model-card metadata) | Optional inference artifact, not the training base selected by this project. |

The pinned Ocelot model repository exposes adapter files and declares `apache-2.0` in its model card, but it does not include a separate `LICENSE` file among the adapter repository files at the pinned revision. The project relies on that official declaration and records the exact revision so downstream users can audit it.

The adapter config identifies `Qwen/Qwen3-VL-4B-Instruct` but stores `revision: null`. The precise Qwen commit used for Brave's original training is therefore not recoverable from the released adapter metadata. Ocelowo pins the compatible Qwen revision resolved during this audit; that improves repeatability for this project but does not retroactively prove Brave's original base revision.

No separate acceptable-use license was found in the pinned Qwen or Ocelot artifact metadata. Brave's model card nevertheless says the released adapter is summarization-only and that other use is out of scope. Treat that as a material safety and quality limitation even though it is not presented as a separate license text.

## What may be redistributed

Based on the declared Apache-2.0 licenses, redistributing an Ocelowo adapter is generally permitted if the applicable license terms are followed, including preserving license and attribution notices and identifying modifications where required. Commercial use is generally permitted by Apache-2.0; this is not a warranty that a particular deployment complies with every law, trademark rule, contract, dataset right, or platform policy.

A merged Ocelowo checkpoint contains derivatives of the Qwen base plus adapter changes. The two weight artifacts are both declared Apache-2.0, so redistribution is generally possible under those terms. It is riskier and more expensive than distributing the adapter: recheck both pinned sources, retain notices, document the source/revisions and modifications, and obtain legal review for a public or commercial release. The notebook defaults to adapter-only export.

The MPL-2.0 repository license applies to covered project source files; it does not automatically relicense third-party model weights. Keep code and weight licensing notices distinct.

## Attribution and notices

For an adapter or merged release:

1. identify `Qwen/Qwen3-VL-4B-Instruct` and revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`;
2. identify `bravesoftware/Ocelot-1-VL` and revision `fbc473443eec370c3b551363556ab75d2b485db6`;
3. include or link the applicable Apache-2.0 text and preserve any upstream notices;
4. state that Ocelowo modifies/continues the Ocelot adapter and is not an official Brave or Qwen release;
5. include the new model card, limitations, evaluation evidence, and training configuration;
6. do not imply endorsement or use upstream trademarks as the name of a downstream product without permission.

## Tokenizer and dataset considerations

The selected tokenizer/processor files come from the pinned Qwen model repository and are covered by that repository's declared license; no separate tokenizer license was identified in the pinned file list. The checked-in Ocelowo conversations are original project examples and do not copy a third-party assistant dataset. Synthetic generator operators remain responsible for provider terms, generated-content rights, personal data, and manual review. Do not add private conversations, confidential prompts, credentials, or scraped personal data.

## Recommendations, not legal facts

- Prefer publishing scripts, prompts, configs, reports, and an evaluated adapter rather than a merged model.
- Repeat the license audit immediately before release and save the exact upstream model cards/configs used.
- Seek qualified legal advice before commercial distribution, trademark use, or deployment in regulated/high-risk contexts.
- Preserve raw evaluation results and disclose that Brave's original adapter was intended only for summarization.
