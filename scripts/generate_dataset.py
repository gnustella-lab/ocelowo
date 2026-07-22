#!/usr/bin/env python3
"""Generate or extend Ocelowo examples with resumable, provider-neutral quotas."""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from scripts.dataset_common import char_ngrams, conversation_hash, conversation_text, jaccard_similarity, load_jsonl, validate_example, write_jsonl
    from scripts.providers import OfflineProvider, OpenAICompatibleProvider
except ModuleNotFoundError:
    from dataset_common import char_ngrams, conversation_hash, conversation_text, jaccard_similarity, load_jsonl, validate_example, write_jsonl  # type: ignore[no-redef]
    from providers import OfflineProvider, OpenAICompatibleProvider  # type: ignore[no-redef]

LOGGER = logging.getLogger("generate_dataset")


def load_category_prompts(path: Path) -> dict[str, str]:
    """Load the category prompt mapping."""

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data or not all(isinstance(k, str) and isinstance(v, str) for k, v in data.items()):
        raise ValueError(f"{path} must contain an object mapping category names to prompt strings")
    return data


def parse_quotas(raw: str, categories: dict[str, str]) -> dict[str, int]:
    """Parse JSON or path-based category quotas."""

    candidate = Path(raw)
    data = json.loads(candidate.read_text(encoding="utf-8")) if candidate.is_file() else json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("quotas must be a JSON object")
    quotas: dict[str, int] = {}
    for category, count in data.items():
        if category not in categories:
            raise ValueError(f"quota references unknown category: {category}")
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError(f"quota for {category} must be a nonnegative integer")
        quotas[category] = count
    return quotas


def extract_json_object(raw: str) -> dict[str, Any]:
    """Parse a provider response, tolerating a surrounding Markdown JSON fence."""

    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1])
            if text.lstrip().startswith("json"):
                text = text.lstrip()[4:].lstrip("\n")
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("generated value must be a JSON object")
    return data


def state_path_for(output: Path) -> Path:
    return output.with_suffix(output.suffix + ".state.json")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("offline", "openai-compatible"), default="offline")
    parser.add_argument("--model", default="gpt-4.1-mini", help="provider model identifier")
    parser.add_argument("--base-url", default="https://api.openai.com/v1")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--offline-source", type=Path, default=Path("data/seed_dataset.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/generated/pilot.jsonl"))
    parser.add_argument("--rejected", type=Path, default=Path("data/rejected/generation.jsonl"))
    parser.add_argument("--system-prompt", type=Path, default=Path("prompts/dataset_generation_system_prompt.md"))
    parser.add_argument("--category-prompts", type=Path, default=Path("prompts/category_prompts.json"))
    parser.add_argument("--quotas", default='{"identity": 2, "technical": 2, "serious_context": 2, "general_capability": 2}')
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--requests-per-minute", type=float, default=20.0)
    parser.add_argument("--near-duplicate-threshold", type=float, default=0.88)
    parser.add_argument("--regenerate-rejected", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.max_retries < 1 or args.requests_per_minute <= 0 or not 0 < args.near_duplicate_threshold <= 1:
        LOGGER.error("retry/rate values must be positive and near-duplicate threshold must be in (0, 1]")
        return 2
    try:
        system_prompt = args.system_prompt.read_text(encoding="utf-8")
        category_prompts = load_category_prompts(args.category_prompts)
        quotas = parse_quotas(args.quotas, category_prompts)
        existing = load_jsonl(args.output) if args.output.exists() else []
        rejected = [] if args.regenerate_rejected or not args.rejected.exists() else load_jsonl(args.rejected)
        provider = (
            None
            if args.provider == "offline"
            else OpenAICompatibleProvider(
                model_name=args.model,
                base_url=args.base_url,
                api_key_env=args.api_key_env,
            )
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        LOGGER.error("setup failed: %s", exc)
        return 1

    completed = Counter(str(item.get("category")) for item in existing)
    seen_hashes = {conversation_hash(item) for item in existing}
    seen_ids = {str(item.get("id")) for item in existing}
    accepted_ngrams = [(str(item.get("id")), char_ngrams(conversation_text(item))) for item in existing]
    rng = random.Random(args.seed)
    minimum_delay = 60.0 / args.requests_per_minute
    LOGGER.info("resuming with %d accepted examples", len(existing))

    if args.provider == "offline":
        try:
            supplied = load_jsonl(args.offline_source)
            for category, target in quotas.items():
                candidates = [item for item in supplied if item.get("category") == category]
                needed = max(0, target - completed[category])
                if len(candidates) < needed:
                    raise ValueError(
                        f"offline source has {len(candidates)} {category!r} examples but {needed} more are required"
                    )
                for item in candidates[:needed]:
                    validation = validate_example(item)
                    if validation.errors:
                        raise ValueError(f"offline example {item.get('id')} is invalid")
                    digest = conversation_hash(item)
                    item_id = str(item.get("id"))
                    candidate_ngrams = char_ngrams(conversation_text(item))
                    if item_id in seen_ids or digest in seen_hashes:
                        continue
                    if any(jaccard_similarity(candidate_ngrams, previous) >= args.near_duplicate_threshold for _, previous in accepted_ngrams):
                        continue
                    existing.append(item)
                    seen_ids.add(item_id)
                    seen_hashes.add(digest)
                    accepted_ngrams.append((item_id, candidate_ngrams))
                    completed[category] += 1
                if completed[category] < target:
                    raise ValueError(
                        f"offline source could not satisfy {category!r} quota after duplicate filtering: {completed[category]}/{target}"
                    )
            write_jsonl(args.output, existing)
            state_path_for(args.output).write_text(json.dumps({
                "seed": args.seed,
                "provider": "offline",
                "model": "offline-manual",
                "completed": dict(completed),
                "quotas": quotas,
            }, indent=2) + "\n", encoding="utf-8")
        except (OSError, ValueError) as exc:
            LOGGER.error("offline generation failed: %s", exc)
            return 1
        LOGGER.info("offline generation complete: %d accepted examples", len(existing))
        return 0

    try:
        for category, target in quotas.items():
            while completed[category] < target:
                sequence = completed[category]
                intensity = rng.choices([0, 1, 2, 3], weights=[25, 35, 35, 5], k=1)[0]
                user_prompt = (
                    f"Category: {category}\nPersonality intensity: {intensity}\n"
                    f"Unique sequence: {sequence}\nCategory guidance: {category_prompts[category]}\n"
                    "Return one canonical example object."
                )
                accepted = False
                for attempt in range(args.max_retries):
                    started = time.monotonic()
                    try:
                        if provider is None:
                            raise RuntimeError("online provider was not initialized")
                        item = extract_json_object(provider.generate(
                            system_prompt=system_prompt,
                            user_prompt=user_prompt,
                            seed=args.seed + sequence + attempt,
                        ))
                        item["category"] = category
                        item["personality_intensity"] = intensity
                        item["language"] = "en"
                        item["source"] = "manual" if args.provider == "offline" else "synthetic"
                        item["generator_model"] = provider.model_name
                        item["generation_prompt_version"] = "1.0"
                        item.setdefault("quality_status", "pending_review")
                        item.setdefault("safety_flags", [])
                        item.setdefault("id", f"{category}_{args.seed}_{sequence:05d}")
                        validation = validate_example(item)
                        digest = conversation_hash(item)
                        item_id = str(item.get("id"))
                        candidate_ngrams = char_ngrams(conversation_text(item))
                        if validation.errors:
                            raise ValueError("; ".join(f"{issue.code}: {issue.message}" for issue in validation.errors))
                        if item_id in seen_ids:
                            raise ValueError("duplicate id of an accepted conversation")
                        if digest in seen_hashes:
                            raise ValueError("exact duplicate of an accepted conversation")
                        near = [
                            (previous_id, jaccard_similarity(candidate_ngrams, previous))
                            for previous_id, previous in accepted_ngrams
                        ]
                        if near and max(score for _, score in near) >= args.near_duplicate_threshold:
                            previous_id, score = max(near, key=lambda pair: pair[1])
                            raise ValueError(f"near duplicate of {previous_id} ({score:.3f})")
                        existing.append(item)
                        seen_ids.add(item_id)
                        seen_hashes.add(digest)
                        accepted_ngrams.append((item_id, candidate_ngrams))
                        completed[category] += 1
                        write_jsonl(args.output, existing)
                        state_path_for(args.output).write_text(json.dumps({
                            "seed": args.seed,
                            "provider": args.provider,
                            "model": provider.model_name,
                            "completed": dict(completed),
                            "quotas": quotas,
                        }, indent=2) + "\n", encoding="utf-8")
                        accepted = True
                        break
                    except (json.JSONDecodeError, ValueError, RuntimeError, OSError) as exc:
                        rejected.append({"category": category, "attempt": attempt + 1, "reason": str(exc)})
                        write_jsonl(args.rejected, rejected)
                        if attempt + 1 == args.max_retries:
                            raise RuntimeError(f"generation failed for {category} after {args.max_retries} attempts") from exc
                        wait = min(60.0, (2**attempt) + rng.random())
                        LOGGER.warning("attempt %d failed for %s; retrying in %.1fs: %s", attempt + 1, category, wait, exc)
                        time.sleep(wait)
                    elapsed = time.monotonic() - started
                    if elapsed < minimum_delay:
                        time.sleep(minimum_delay - elapsed)
                if not accepted:
                    raise RuntimeError(f"no accepted sample for {category}")
                LOGGER.info("%s: %d/%d", category, completed[category], target)
    except (KeyboardInterrupt, RuntimeError) as exc:
        LOGGER.error("generation stopped safely; progress is resumable: %s", exc)
        return 1
    LOGGER.info("generation complete: %d accepted examples", len(existing))
    return 0


if __name__ == "__main__":
    sys.exit(main())
