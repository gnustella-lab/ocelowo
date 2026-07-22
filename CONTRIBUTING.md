# Contributing to Ocelowo

Contributions should be written in English and preserve the separation between reviewed source data, generated candidates, evaluation prompts, and large training artifacts.

## Fork and clone

1. Authenticate the GitHub CLI, then fork and clone [`gnustella-lab/ocelowo`](https://github.com/gnustella-lab/ocelowo).
2. Add the canonical repository as upstream:

```bash
gh repo fork gnustella-lab/ocelowo --clone
cd ocelowo
git remote add upstream https://github.com/gnustella-lab/ocelowo.git
git fetch upstream
git switch main
git merge --ff-only upstream/main
```

## Create a feature branch

```bash
git switch -c feature/describe-the-change
```

Do not commit directly to `main`. Keep commits focused and use clear English messages such as `Add serious-context dataset checks` or `Fix checkpoint resume validation`.

## Install and validate

The lightweight test suite does not download the model:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
python scripts/validate_dataset.py data/seed_dataset.jsonl
python scripts/deduplicate_dataset.py data/seed_dataset.jsonl /tmp/ocelowo-clean.jsonl --rejected /tmp/ocelowo-rejected.jsonl
```

For Colab/training dependencies, install `requirements.txt` only in a compatible CUDA environment. Run every required CLI with `--help` after changing arguments. Parse and statically inspect the notebook before submitting it.

## Dataset contributions

- Write original English examples; do not paste copyrighted datasets, private conversations, credentials, or personal data.
- Add metadata and a unique ID, keep roles alternating, and end with an assistant target.
- Keep serious, safety, strict-format, and most general-capability examples at intensity 0 or 1.
- Put rejected behavior only in the explicit `rejected_response` field of a contrastive record, never as the assistant target.
- Run validation and deduplication. Manually inspect all warnings.
- Do not change held-out prompts to match a trained response or copy evaluation prompts into training.
- Generated candidates belong under ignored `data/generated/` until reviewed and intentionally promoted.

## Dry run

Open [`notebooks/Ocelowo_Ocelot_Fine_Tuning.ipynb`](notebooks/Ocelowo_Ocelot_Fine_Tuning.ipynb) in Colab, select `low_memory`, and complete section 16. Do not start full training or upload artifacts as part of an ordinary code review. If you ran a dry run, report the GPU, resolved revisions/config, steps, result, and any warnings without committing checkpoints.

## Large files and secrets

Never commit API keys, Hugging Face tokens, `.env` files, caches, model weights, adapters, checkpoints, merged models, experiment logs, or tokenized datasets. Use Colab Secrets/environment variables and Drive or the Hugging Face Hub. If a reviewed dataset genuinely belongs in Git but is too large for ordinary history, propose Git LFS in the pull request and document storage/clone impact first.

## Submit a pull request

Before pushing:

```bash
git status --short
git diff --check
python -m pytest tests -q
python scripts/validate_dataset.py data/seed_dataset.jsonl
python scripts/validate_dataset.py data/train.jsonl data/validation.jsonl data/test.jsonl
```

Push the feature branch and open a pull request against `gnustella-lab/ocelowo:main`. Explain the motivation, files changed, validation performed, dataset/model/license implications, and limitations. Link the relevant issue when one exists. Do not claim a Colab or full-training result that was not actually run.
