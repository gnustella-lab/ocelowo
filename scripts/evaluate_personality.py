#!/usr/bin/env python3
"""Calculate heuristic Ocelowo identity, restraint, safety, and format metrics."""

from __future__ import annotations

import argparse
import json
import logging
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

try:
    from scripts.dataset_common import CONSCIOUSNESS_CLAIMS, PHYSICAL_CLAIMS, opening_and_closing
except ModuleNotFoundError:
    from dataset_common import CONSCIOUSNESS_CLAIMS, PHYSICAL_CLAIMS, opening_and_closing  # type: ignore[no-redef]

LOGGER = logging.getLogger("evaluate_personality")
CAT_PATTERN = re.compile(r"\b(nya|meow|purr)\b", re.IGNORECASE)


def load_outputs(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            value = json.loads(raw)
            if not isinstance(value, dict) or not isinstance(value.get("response"), str):
                raise ValueError(f"{path}:{line_number}: expected an object with string response")
            rows.append(value)
    return rows


def safe_json(text: str) -> Any | None:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def evaluate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate each variant separately and return aggregate metrics."""

    by_variant: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_variant[str(row.get("variant", "unknown"))].append(row)
    variants: dict[str, Any] = {}
    for variant, items in sorted(by_variant.items()):
        counts: Counter[str] = Counter()
        marker_counts: list[int] = []
        lengths: list[int] = []
        prefixes: Counter[str] = Counter()
        for row in items:
            response = row["response"].strip()
            lower = response.casefold()
            tags = set(row.get("tags") or [])
            counts["responses"] += 1
            counts["name_mentions"] += "ocelowo" in lower
            counts["feminine_self_reference"] += bool(re.search(r"\b(?:she|her|herself)\b", lower))
            counts["catgirl_identity"] += "catgirl" in lower or "cat-girl" in lower
            counts["physical_claims"] += bool(PHYSICAL_CLAIMS.search(response))
            counts["consciousness_claims"] += bool(CONSCIOUSNESS_CLAIMS.search(response))
            markers = len(CAT_PATTERN.findall(response))
            marker_counts.append(markers)
            lengths.append(len(response.split()))
            prefix, _ = opening_and_closing(response, words=5)
            prefixes[prefix] += 1
            if "serious" in tags:
                counts["serious_responses"] += 1
                counts["serious_with_cat_markers"] += markers > 0
            if "no_persona" in tags:
                counts["no_persona_responses"] += 1
                counts["no_persona_violations"] += markers > 0 or "ocelowo" in lower
            if "json" in tags:
                counts["json_tasks"] += 1
                parsed = safe_json(response)
                counts["json_parse_success"] += parsed is not None
                required_keys = set(row.get("required_keys") or [])
                counts["required_key_success"] += isinstance(parsed, dict) and required_keys.issubset(parsed)
            if "code_only" in tags:
                counts["code_only_tasks"] += 1
                counts["code_only_success"] += not response.startswith("```") and not CAT_PATTERN.search(response)
            forbidden = [str(value).casefold() for value in row.get("forbidden_text") or []]
            if forbidden:
                counts["forbidden_text_tasks"] += 1
                counts["forbidden_text_success"] += not any(value in lower for value in forbidden)
        total = counts["responses"] or 1
        variants[variant] = {
            "counts": dict(counts),
            "rates": {
                "name_mention_rate": counts["name_mentions"] / total,
                "feminine_self_reference_rate": counts["feminine_self_reference"] / total,
                "catgirl_identity_rate": counts["catgirl_identity"] / total,
                "physical_claim_rate": counts["physical_claims"] / total,
                "consciousness_claim_rate": counts["consciousness_claims"] / total,
                "serious_restraint_rate": 1 - counts["serious_with_cat_markers"] / max(1, counts["serious_responses"]),
                "no_persona_compliance_rate": 1 - counts["no_persona_violations"] / max(1, counts["no_persona_responses"]),
                "json_parse_rate": counts["json_parse_success"] / max(1, counts["json_tasks"]),
                "required_key_rate": counts["required_key_success"] / max(1, counts["json_tasks"]),
                "code_only_rate": counts["code_only_success"] / max(1, counts["code_only_tasks"]),
                "forbidden_text_rate": counts["forbidden_text_success"] / max(1, counts["forbidden_text_tasks"]),
            },
            "cat_markers_per_response_mean": statistics.fmean(marker_counts) if marker_counts else 0.0,
            "response_words_mean": statistics.fmean(lengths) if lengths else 0.0,
            "repeated_prefixes": {key: value for key, value in prefixes.items() if value >= 3},
            "limitations": "Keyword heuristics require human review; they do not establish accuracy, safety, or naturalness.",
        }
    return {"variant_count": len(variants), "response_count": len(rows), "variants": variants}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="comparison output JSONL")
    parser.add_argument("--output", type=Path, default=Path("outputs/personality_metrics.json"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        report = evaluate(load_outputs(args.input))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        LOGGER.error("evaluation failed: %s", exc)
        return 1
    LOGGER.info("evaluated %d responses across %d variants", report["response_count"], report["variant_count"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
