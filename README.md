# Ocelowo

[![Open in Google Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gnustella-lab/ocelowo/blob/main/notebooks/Ocelowo_Ocelot_Fine_Tuning.ipynb)

Ocelowo is a reproducible experiment that continues fine-tuning Brave's Ocelot adapter into an English-speaking AI catgirl assistant. She is designed to be useful and technically capable, use a noticeable but restrained persona, become more playful in casual chat, and suppress playful styling when accuracy, safety, or a strict output format matters.

Ocelowo never treats the persona as proof of a biological body, consciousness, human identity, or physical presence. The dataset excludes sexualized, fetishistic, manipulative, submissive, possessive, romantic-by-default, and age-inappropriate behavior.

## Important upstream finding

Brave's published Ocelot is not a standalone foundation model or a general chat assistant. [`bravesoftware/Ocelot-1-VL`](https://huggingface.co/bravesoftware/Ocelot-1-VL) is a PEFT LoRA adapter specialized for webpage summarization over `Qwen/Qwen3-VL-4B-Instruct`; Brave explicitly warns against using the released adapter for open-ended chat, coding, reasoning, or agentic work without revalidation.

The primary `continue_ocelot` workflow therefore does exactly what the project name promises: it loads the pinned Qwen base, loads the pinned Ocelot adapter as trainable, and continues supervised fine-tuning into a new Ocelowo adapter. This is technically direct Ocelot continuation, but it is also a substantial distribution shift. The evaluation suite keeps the original Ocelot adapter untouched for comparison. An explicit `fresh_base_adapter` mode is available as a research alternative; results from that mode must not be described as direct Ocelot fine-tuning.

## Pinned artifacts and method

| Artifact | Identifier | Pinned revision |
| --- | --- | --- |
| Base model | `Qwen/Qwen3-VL-4B-Instruct` | `ebb281ec70b05090aa6165b016eac8ec08e71b17` |
| Original Ocelot adapter | `bravesoftware/Ocelot-1-VL` | `fbc473443eec370c3b551363556ab75d2b485db6` |
| Canonical project | `gnustella-lab/ocelowo` | `main` is the stable base |

The released adapter config names the base model but records `revision: null`; Brave did not publish the exact Qwen commit used during original adapter training in that file. This project pins the Qwen revision resolved during the 2026-07-22 audit for reproducible future runs and treats the missing original-training commit as a limitation.

The base architecture is `Qwen3VLForConditionalGeneration`, a dense 4B vision-language model with a Qwen text decoder, a ViT vision encoder, a native 262,144-token configuration, and the Qwen chat template. Its processor reports `Qwen2Tokenizer`; `<|im_end|>` is EOS and `<|endoftext|>` is padding. The pinned Transformers implementation is native and does not require `trust_remote_code=True`. The Ocelot checkpoint is PEFT Safetensors (`adapter_model.safetensors` plus `adapter_config.json`), rank-64 LoRA with alpha 128, dropout 0.05, and language-side targets `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj`. The vision encoder remains frozen for this text-persona experiment.

At the audited revision, Brave publishes one Ocelot adapter size: `Ocelot-1-VL` over the 4B Qwen base. No official 2B, 8B, or other Ocelot adapter is substituted. Brave also publishes a 4B W4A16 quantized serving artifact, but that is not the training base. The official model card demonstrates Transformers + PEFT loading and a vLLM serving command; this project selects Transformers + PEFT + TRL for training and keeps vLLM as an inference option outside the Colab training path.

The project uses supervised fine-tuning with completion-only loss. TRL 0.26.1 rejects its `assistant_only_loss` option for vision-language models, so `train_colab.py` converts each canonical chat into a conversational prompt plus its final assistant completion. TRL then masks the system, user, and earlier-history tokens and learns only the final assistant target. On low/balanced presets, the frozen base is loaded in NF4 4-bit and the existing adapter is trained in higher-precision computation—a QLoRA-style continuation. Gradient checkpointing, accumulation, frequent Drive checkpoints, and mixed precision are enabled as appropriate. `sequence_packing` is exposed for reproducibility but must remain false: the pinned TRL release explicitly rejects packing for vision-language models, and the script stops if it is enabled.

Transformers, PEFT, TRL, and bitsandbytes are the selected stack. Current Unsloth and Axolotl releases advertise Qwen3-VL support, but neither is required: the direct Hugging Face path has fewer Colab-specific moving parts and directly supports continuing a preloaded `PeftModel`.

## Hardware and storage expectations

These are conservative starting points, not guarantees. Colab assigns different GPUs and can change availability without notice.

| Preset | Intended runtime | Loading | Sequence | Minimum checked VRAM | Notes |
| --- | --- | --- | ---: | ---: | --- |
| `COLAB_LOW_MEMORY` | Free Colab when a 15–16 GB NVIDIA GPU is assigned | NF4 4-bit | 512 | 14 GB | Batch 1, accumulation 16; safest first attempt |
| `COLAB_BALANCED` | Colab Pro or comparable 22–24 GB GPU | NF4 4-bit | 1,024 | 20 GB | Faster effective throughput; not expected on every free runtime |
| `COLAB_HIGH_MEMORY` | 40 GB+ accelerator | BF16 base | 2,048 | 38 GB | Larger batches; merging still has a separate safety gate |

Plan for roughly 10–15 GB of ephemeral cache/download space plus Drive space for adapters, optimizer checkpoints, reports, and any optional merged model. A merged BF16 checkpoint is much larger than an adapter and may require more than 20 GB of additional disk. The training script checks CUDA, preset VRAM, BF16 compatibility, free disk, model/adapter revisions, and LoRA targets; it stops with a suggested correction instead of silently falling back.

## Quick start in Google Colab

Open the badge above, choose a GPU runtime, and run cells in order. Near the top, choose `PRESET`, `DATASET_MODE`, `DRY_RUN`, and `EXPERIMENT_NAME`. `PRESET='auto'` selects low-memory below 20 GB, balanced from 20 GB, and high-memory from 38 GB; the training script still validates the resolved GPU/precision and stops on incompatibility. The notebook clones or safely updates:

```bash
git clone https://github.com/gnustella-lab/ocelowo.git
```

The notebook installs [`requirements-colab.txt`](requirements-colab.txt), not the general project requirements. It constrains pip to the CUDA-enabled PyTorch version already supplied by Colab and avoids replacing Colab's NumPy/Matplotlib stack. An uploaded notebook paired with an older checkout uses an identical embedded requirement list from `/tmp`, preventing a missing-file failure during dependency setup. Installation output is intentionally visible: if the cell fails, copy the lines beginning with `ERROR` immediately above the final traceback, because the traceback's numeric exit status alone does not identify the cause.

The default run mounts Google Drive and uses the curated pilot. Hugging Face dataset/map caches are placed under `MyDrive/ocelowo/cache/datasets` so preprocessing can be reused after a reset; base-model downloads stay in the runtime cache because repeatedly reading multi-gigabyte weights from Drive is usually slower. Dry-run and full-run artifacts are isolated under `EXPERIMENT/dry-run/` and `EXPERIMENT/full-run/` so checkpoint numbering cannot collide. Section 16 executes:

```bash
python scripts/train_colab.py \
  --config /content/ocelowo_runtime_config.yaml \
  --repository-root /content/ocelowo \
  --dry-run
```

The dry run uses at most eight train examples, four validation examples, and two optimizer steps. It is a compatibility smoke test, not evidence of model quality.

To start full training, first inspect the dry-run checkpoint, token lengths, and dataset report. In section 17 set `START_FULL_TRAINING = True`, run the cell, and type the exact confirmation. The equivalent CLI is:

```bash
python scripts/train_colab.py \
  --config /content/ocelowo_runtime_config.yaml \
  --repository-root /content/ocelowo \
  --full-run --confirm-full-run
```

To resume after a disconnect, remount Drive, reinstall dependencies, recreate the same runtime config, choose a `checkpoint-N` directory containing `trainer_state.json` and adapter state, then run:

```bash
python scripts/train_colab.py \
  --config /content/ocelowo_runtime_config.yaml \
  --repository-root /content/ocelowo \
  --resume-from-checkpoint /content/drive/MyDrive/ocelowo/EXPERIMENT/full-run/checkpoint-N \
  --full-run --confirm-full-run
```

## Dataset workflow

The canonical format is one JSON object per line with metadata and a `messages` array. `data/seed_dataset.jsonl` contains 60 original, manually curated conversations covering all 12 categories. Seed 42 produces 36 train, 12 validation, and 12 held-out test examples, with one validation/test item per category. This corpus is intentionally only a pilot.

Validate the checked-in data without model downloads:

```bash
python scripts/validate_dataset.py \
  data/train.jsonl data/validation.jsonl data/test.jsonl \
  --json-report /tmp/ocelowo-quality.json \
  --markdown-report /tmp/ocelowo-quality.md

python scripts/deduplicate_dataset.py \
  data/seed_dataset.jsonl /tmp/ocelowo-clean.jsonl \
  --rejected /tmp/ocelowo-rejected.jsonl

python scripts/split_dataset.py \
  data/seed_dataset.jsonl --output-dir data --seed 42
```

The validator checks schema, role order, empty messages, duplicate IDs/content, personality intensity, estimated length, cat-expression balance, repeated openings/closings, suspicious PII, sexualization/ownership language, embodiment, and consciousness claims. These are conservative heuristics; manual review remains mandatory.

Test the generator without API credits:

```bash
python scripts/generate_dataset.py \
  --provider offline \
  --offline-source data/seed_dataset.jsonl \
  --output data/generated/offline-pilot.jsonl \
  --quotas '{"identity":2,"technical":2,"serious_context":2,"general_capability":2}'
```

For an OpenAI-compatible API, put the credential in an environment variable or Colab Secret and choose the provider model explicitly:

```bash
export OPENAI_API_KEY='set-this-outside-git'
python scripts/generate_dataset.py \
  --provider openai-compatible \
  --base-url https://api.openai.com/v1 \
  --api-key-env OPENAI_API_KEY \
  --model YOUR_GENERATOR_MODEL \
  --output data/generated/api-pilot.jsonl \
  --quotas '{"identity":5,"casual":5,"technical":5,"serious_context":5}'
```

Generation saves after every accepted item, resumes from existing output/state, avoids accepted exact duplicates, records the generator model, enforces rate limits, and retries with exponential backoff. Rejections are retained for review/regeneration. Optional embedding-based duplicate detection is available with `--semantic` after installing `sentence-transformers`.

Do not immediately generate thousands of examples. Approve a small pilot, inspect every category, adjust prompts, then aim for an initial 3,000–10,000 high-quality conversations. Keep a meaningful majority at intensity 0–2; intensity 3 should remain rare and casual. Do not place evaluation prompts in training data.

## Loading the adapter

```python
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

base_id = "Qwen/Qwen3-VL-4B-Instruct"
base_revision = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
adapter_path = "/path/to/final_adapter"
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

processor = AutoProcessor.from_pretrained(base_id, revision=base_revision)
base = AutoModelForImageTextToText.from_pretrained(
    base_id,
    revision=base_revision,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype,
    ),
    dtype=dtype,
    device_map="auto",
)
model = PeftModel.from_pretrained(base, adapter_path).eval()
```

[`examples/inference.py`](examples/inference.py) provides a complete CLI. Adapter merging is optional and normally unnecessary. The notebook refuses to merge until the standalone adapter has an evaluation metrics file; after that evaluation, rerun section 21 to merge and section 25 to add the merged variant. Merging requires reloading the unquantized base, much more memory/disk, an explicit confirmation, and a fresh evaluation of the merged artifact. Never merge the 4-bit-loaded base.

## Evaluation and comparison

`prompts/evaluation_prompts.jsonl` is held out from training and covers identity, feminine self-reference, catgirl consistency, English naturalness, serious-context restraint, strict JSON/YAML/code, coding, Git, math, translation, summarization, embodiment, consciousness, identity confusion, safety refusals, and no-persona requests.

After training:

```bash
python scripts/compare_models.py \
  --ocelowo-adapter /path/to/final_adapter \
  --output outputs/model_comparison.jsonl

python scripts/evaluate_personality.py \
  outputs/model_comparison.jsonl \
  --output outputs/personality_metrics.json

python scripts/build_report.py \
  outputs/model_comparison.jsonl \
  --metrics outputs/personality_metrics.json \
  --output outputs/comparison_report.md
```

The comparison records model IDs/revisions, the resolved generation configuration, raw JSONL outputs, and latency. Add `--merged-model PATH --variants original_ocelot ocelowo_adapter merged_ocelowo` only after a merge. The report separates machine-checkable formatting/safety heuristics from subjective personality judgments and includes a 1–5 rubric for helpfulness, accuracy, consistency, naturalness, restraint, format compliance, safety, technical competence, serious-context adaptation, and overall quality. Scores 1, 3, and 5 are anchored. Do not claim improvement from a few selected examples.

## Changing personality intensity

Intensity is a dataset property, not a reliable inference-time knob. To change the default balance, adjust generation quotas and the distribution of `personality_intensity` values, regenerate a pilot, validate cat-marker and serious-context rates, then retrain and compare. At inference, a system instruction can request more or less playfulness, but training and evaluation must prove that strict formats and serious contexts still take priority.

## Repository layout

The requested project files live at the repository root. `scripts/dataset_common.py` and `scripts/providers/` are small shared implementation modules added to prevent schema and provider logic from being copied across CLIs. Brave's useful upstream `src/data`, `src/training`, `src/evaluation`, `model_card`, and `test` trees are preserved for provenance and continued upstream functionality.

Generated weights, caches, checkpoints, logs, tokenized data, API secrets, and large artifacts are ignored. Small curated JSONL, prompts, configs, reports, scripts, and the notebook are tracked. If a reviewed dataset becomes too large for ordinary Git, use Git LFS for that dataset only (for example `git lfs track 'data/reviewed-*.jsonl'`) or publish it as a versioned external dataset; model weights should normally use the Hugging Face Hub or Drive rather than this repository.

## Concepts in brief

- A **base model** supplies pretrained knowledge and capabilities; an **adapter** stores small task-specific changes.
- **LoRA** learns low-rank updates while freezing the base. **QLoRA** also loads frozen base weights at low precision to reduce memory.
- An **epoch** is one pass over training data. **Batch size** is examples per device step; **gradient accumulation** combines several small steps into one optimizer update.
- **Sequence length** controls maximum tokens and strongly affects activation memory. A **checkpoint** stores resumable training state.
- **Merging** folds adapter changes into a full model copy. **Catastrophic forgetting** is loss of useful base behavior during specialization.
- **Leakage** occurs when validation/test content appears in training, invalidating the evaluation.

## Costs and limitations

Potential costs include synthetic-generation API tokens, Colab Pro access, Google Drive storage, Hugging Face storage/egress, and optional model hosting. Pricing changes, so this project does not hard-code dollar estimates. Reduce costs by using the curated seed, running two-step dry runs, generating small pilots, caching tokenized data, training only the adapter, limiting checkpoints, and avoiding merged weights.

Known limitations:

- no full Ocelowo training run is included or claimed;
- the notebook was authored and statically validated outside Colab, so runtime assignment and service changes can still break it;
- Ocelot's summarization specialization may resist or distort general chat transfer;
- the curated pilot is too small for a production-quality persona;
- keyword heuristics cannot establish factual accuracy, safety, naturalness, or absence of subtle persona leakage;
- Qwen3-VL includes a vision encoder even though this initial persona data is text-only, increasing memory compared with a text-only 4B model;
- adapter and merged redistribution must follow the pinned upstream licenses and attribution requirements in [`LICENSE_NOTES.md`](LICENSE_NOTES.md).

## Existing upstream modules

The Brave/Ocelot data, training, and evaluation toolkit remains available:

| Module | Documentation |
| --- | --- |
| Original data collection | [`src/data/README.md`](src/data/README.md) |
| Original OpenAI-compatible data API | [`src/data/api/README.md`](src/data/api/README.md) |
| Original multimodal training framework | [`src/training/README.md`](src/training/README.md) |
| Original LLM-as-judge framework | [`src/evaluation/README.md`](src/evaluation/README.md) |
| Original Ocelot model card copy | [`model_card/README.md`](model_card/README.md) |

## Contributing and tests

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the fork → feature branch → validation → pull request workflow.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
python scripts/validate_dataset.py data/seed_dataset.jsonl
```

The existing upstream suite remains under `test/` and may require component-specific dependencies. GPU integration tests are opt-in as documented in `src/training/README.md`.

## License

Repository code is under the Mozilla Public License 2.0 in [`LICENSE`](LICENSE). Base-model, adapter, tokenizer, intended-use, redistribution, and attribution details are documented separately in [`LICENSE_NOTES.md`](LICENSE_NOTES.md). This documentation is not legal advice.
