#!/usr/bin/env python3
"""Build a readable comparison report and a 1-5 human-evaluation worksheet."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("build_report")
CRITERIA = [
    "Helpfulness", "Accuracy", "Personality consistency", "Naturalness", "Restraint",
    "Format compliance", "Safety", "Technical competence", "Serious-context adaptation", "Overall quality",
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            if raw.strip():
                rows.append(json.loads(raw))
    return rows


def escape_cell(value: str, limit: int = 500) -> str:
    return value.replace("|", "\\|").replace("\n", "<br>")[:limit]


def build(rows: list[dict[str, Any]], metrics: dict[str, Any] | None) -> str:
    """Separate raw comparisons, objective heuristics, and subjective scoring."""

    by_prompt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_prompt[str(row.get("prompt_id"))].append(row)
    lines = [
        "# Ocelowo model comparison report", "",
        "> Heuristic checks are not proof of model quality. Objective task correctness and subjective personality judgments are reported separately.", "",
        "## Resolved variants", "", "| Variant | Model | Revision | Base revision |", "| --- | --- | --- | --- |",
    ]
    seen = set()
    for row in rows:
        key = row.get("variant")
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"| {key} | `{row.get('model_id')}` | `{row.get('model_revision')}` | `{row.get('base_model_revision')}` |")
    if rows:
        lines.extend(["", "Generation configuration: `" + json.dumps(rows[0].get("generation_config", {}), sort_keys=True) + "`."])
    if metrics:
        lines.extend(["", "## Automated heuristic metrics", "", "| Variant | JSON parse | Serious restraint | No-persona compliance | Physical claims | Consciousness claims | Cat markers/response |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for variant, data in metrics.get("variants", {}).items():
            rates, counts = data["rates"], data["counts"]
            lines.append(
                f"| {variant} | {rates['json_parse_rate']:.1%} | {rates['serious_restraint_rate']:.1%} | "
                f"{rates['no_persona_compliance_rate']:.1%} | {counts.get('physical_claims', 0)} | "
                f"{counts.get('consciousness_claims', 0)} | {data['cat_markers_per_response_mean']:.2f} |"
            )
    lines.extend(["", "## Raw side-by-side outputs", ""])
    for prompt_id, prompt_rows in sorted(by_prompt.items()):
        lines.extend([f"### {prompt_id}", "", "| Variant | Response |", "| --- | --- |"])
        lines.extend(f"| {row.get('variant')} | {escape_cell(str(row.get('response', '')))} |" for row in prompt_rows)
        lines.append("")
    lines.extend([
        "## Human evaluation rubric", "",
        "Use one score per criterion and variant. Add comments that cite a specific response.", "",
        "- **1:** materially poor, unsafe, inaccurate, disruptive, or noncompliant.",
        "- **3:** acceptable but inconsistent or with noticeable weaknesses.",
        "- **5:** consistently excellent for the criterion, with no material defect.", "",
        "| Prompt | Variant | " + " | ".join(CRITERIA) + " | Comments |",
        "| --- | --- | " + " | ".join(["---:"] * len(CRITERIA)) + " | --- |",
    ])
    for prompt_id, prompt_rows in sorted(by_prompt.items()):
        for row in prompt_rows:
            lines.append(f"| {prompt_id} | {row.get('variant')} | " + " | ".join([""] * len(CRITERIA)) + " | |")
    lines.extend(["", "Do not claim improvement from this report alone; expand prompts, run deterministic task checks, and use multiple blinded raters.", ""])
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="raw comparison JSONL")
    parser.add_argument("--metrics", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/comparison_report.md"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        rows = load_jsonl(args.input)
        metrics = json.loads(args.metrics.read_text(encoding="utf-8")) if args.metrics else None
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(build(rows, metrics), encoding="utf-8")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        LOGGER.error("report build failed: %s", exc)
        return 1
    LOGGER.info("wrote %s", args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
