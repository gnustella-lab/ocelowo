#!/usr/bin/env python3
"""Create deterministic category-stratified train/validation/test JSONL splits."""

from __future__ import annotations

import argparse
import logging
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    from scripts.dataset_common import conversation_hash, load_jsonl, validate_example, write_jsonl
except ModuleNotFoundError:
    from dataset_common import conversation_hash, load_jsonl, validate_example, write_jsonl  # type: ignore[no-redef]

LOGGER = logging.getLogger("split_dataset")


def deterministic_split(
    items: list[dict[str, Any]],
    *,
    seed: int = 42,
    validation_ratio: float = 0.1,
    test_ratio: float = 0.1,
) -> dict[str, list[dict[str, Any]]]:
    """Split by category while preventing exact content leakage."""

    if validation_ratio < 0 or test_ratio < 0 or validation_ratio + test_ratio >= 1:
        raise ValueError("validation_ratio and test_ratio must be nonnegative and sum to less than 1")
    seen: set[str] = set()
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        digest = conversation_hash(item)
        if digest in seen:
            raise ValueError(f"duplicate conversation would leak across splits: {item.get('id')}")
        seen.add(digest)
        by_category[str(item.get("category"))].append(item)
    output = {"train": [], "validation": [], "test": []}
    for category in sorted(by_category):
        group = sorted(by_category[category], key=lambda item: str(item.get("id")))
        random.Random(f"{seed}:{category}").shuffle(group)
        count = len(group)
        validation_count = int(count * validation_ratio)
        test_count = int(count * test_ratio)
        if count >= 5 and validation_ratio > 0:
            validation_count = max(1, validation_count)
        if count >= 5 and test_ratio > 0:
            test_count = max(1, test_count)
        if validation_count + test_count >= count:
            overflow = validation_count + test_count - count + 1
            test_count = max(0, test_count - overflow)
        output["validation"].extend(group[:validation_count])
        output["test"].extend(group[validation_count : validation_count + test_count])
        output["train"].extend(group[validation_count + test_count :])
    for split_name, rows in output.items():
        random.Random(f"{seed}:{split_name}").shuffle(rows)
    return output


def assert_no_leakage(splits: dict[str, list[dict[str, Any]]]) -> None:
    """Raise when IDs or normalized conversations overlap across splits."""

    for key in ("id", "conversation"):
        seen: dict[str, str] = {}
        for split_name, rows in splits.items():
            for row in rows:
                value = str(row.get("id")) if key == "id" else conversation_hash(row)
                if value in seen:
                    raise ValueError(f"{key} leakage between {seen[value]} and {split_name}: {value}")
                seen[value] = split_name


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        items = load_jsonl(args.input)
        invalid = [item.get("id") for item in items if validate_example(item).errors]
        if invalid:
            raise ValueError(f"refusing to split invalid examples: {invalid[:10]}")
        splits = deterministic_split(items, seed=args.seed, validation_ratio=args.validation_ratio, test_ratio=args.test_ratio)
        assert_no_leakage(splits)
        for name, rows in splits.items():
            write_jsonl(args.output_dir / f"{name}.jsonl", rows)
            LOGGER.info("%s: %d", name, len(rows))
    except (OSError, ValueError) as exc:
        LOGGER.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
