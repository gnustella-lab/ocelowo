#!/usr/bin/env python3
"""Remove exact duplicates and flag lexical or optional semantic near-duplicates."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

try:
    from scripts.dataset_common import char_ngrams, conversation_hash, conversation_text, jaccard_similarity, load_jsonl, write_jsonl
except ModuleNotFoundError:
    from dataset_common import char_ngrams, conversation_hash, conversation_text, jaccard_similarity, load_jsonl, write_jsonl  # type: ignore[no-redef]

LOGGER = logging.getLogger("deduplicate_dataset")


def deduplicate(items: list[dict[str, Any]], threshold: float = 0.88) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Keep the first exact/near-duplicate and return rejection records."""

    kept: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen_hashes: dict[str, str] = {}
    ngrams: list[set[str]] = []
    for item in items:
        item_id = str(item.get("id", "<unknown>"))
        digest = conversation_hash(item)
        if digest in seen_hashes:
            rejected.append({"example": item, "reason": "exact_duplicate", "duplicate_of": seen_hashes[digest], "similarity": 1.0})
            continue
        candidate = char_ngrams(conversation_text(item))
        best_index = -1
        best_score = 0.0
        for index, existing in enumerate(ngrams):
            score = jaccard_similarity(candidate, existing)
            if score > best_score:
                best_index, best_score = index, score
        if best_index >= 0 and best_score >= threshold:
            rejected.append({"example": item, "reason": "lexical_near_duplicate", "duplicate_of": kept[best_index].get("id"), "similarity": round(best_score, 6)})
            continue
        seen_hashes[digest] = item_id
        kept.append(item)
        ngrams.append(candidate)
    return kept, rejected


def semantic_pairs(items: list[dict[str, Any]], threshold: float, model_name: str) -> list[dict[str, Any]]:
    """Optionally flag cosine-similar pairs using sentence-transformers."""

    try:
        from sentence_transformers import SentenceTransformer
        from sentence_transformers.util import cos_sim
    except ImportError as exc:
        raise RuntimeError("semantic mode requires: pip install sentence-transformers") from exc
    model = SentenceTransformer(model_name)
    embeddings = model.encode([conversation_text(item) for item in items], normalize_embeddings=True)
    matrix = cos_sim(embeddings, embeddings)
    flags: list[dict[str, Any]] = []
    for left in range(len(items)):
        for right in range(left + 1, len(items)):
            score = float(matrix[left][right])
            if score >= threshold:
                flags.append({"left": items[left].get("id"), "right": items[right].get("id"), "similarity": round(score, 6)})
    return flags


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rejected", type=Path, default=Path("data/rejected/deduplication.jsonl"))
    parser.add_argument("--near-threshold", type=float, default=0.88)
    parser.add_argument("--semantic", action="store_true", help="flag embedding-similar pairs; does not remove them")
    parser.add_argument("--semantic-threshold", type=float, default=0.92)
    parser.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--semantic-report", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not 0 < args.near_threshold <= 1 or not 0 < args.semantic_threshold <= 1:
        LOGGER.error("similarity thresholds must be in (0, 1]")
        return 2
    try:
        items = load_jsonl(args.input)
        kept, rejected = deduplicate(items, args.near_threshold)
        write_jsonl(args.output, kept)
        write_jsonl(args.rejected, rejected)
        if args.semantic:
            flags = semantic_pairs(kept, args.semantic_threshold, args.embedding_model)
            report_path = args.semantic_report or args.output.with_suffix(".semantic_duplicates.json")
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(flags, indent=2) + "\n", encoding="utf-8")
            LOGGER.info("flagged %d semantic pairs", len(flags))
    except (OSError, ValueError, RuntimeError) as exc:
        LOGGER.error("%s", exc)
        return 1
    LOGGER.info("kept %d of %d examples; rejected %d", len(kept), len(items), len(rejected))
    return 0


if __name__ == "__main__":
    sys.exit(main())
