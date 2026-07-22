#!/usr/bin/env python3
"""Validate Ocelowo JSONL datasets and produce machine/human quality reports."""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from scripts.dataset_common import (
        CAT_TERMS,
        conversation_hash,
        conversation_text,
        estimate_token_count,
        iter_jsonl,
        opening_and_closing,
        validate_example,
    )
except ModuleNotFoundError:
    from dataset_common import (  # type: ignore[no-redef]
        CAT_TERMS,
        conversation_hash,
        conversation_text,
        estimate_token_count,
        iter_jsonl,
        opening_and_closing,
        validate_example,
    )

LOGGER = logging.getLogger("validate_dataset")


def percentile(values: list[int], quantile: float) -> float:
    """Return a linearly interpolated percentile without NumPy."""

    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def analyze(paths: list[Path], max_estimated_tokens: int) -> dict[str, Any]:
    """Analyze one or more datasets and return a serializable report."""

    issues: list[dict[str, str]] = []
    examples: list[dict[str, Any]] = []
    parse_errors: list[str] = []
    for path in paths:
        try:
            for _, example in iter_jsonl(path):
                examples.append(example)
                issues.extend(issue.as_dict() for issue in validate_example(
                    example, max_estimated_tokens=max_estimated_tokens
                ).issues)
        except (OSError, ValueError) as exc:
            parse_errors.append(str(exc))

    ids = Counter(str(example.get("id")) for example in examples)
    hashes = Counter(conversation_hash(example) for example in examples)
    for duplicate_id, count in ids.items():
        if count > 1:
            issues.append({"severity": "error", "code": "duplicate_id", "message": f"id occurs {count} times", "example_id": duplicate_id})
    for duplicate_hash, count in hashes.items():
        if count > 1:
            matching = [str(example.get("id")) for example in examples if conversation_hash(example) == duplicate_hash]
            issues.append({"severity": "error", "code": "exact_duplicate", "message": f"same conversation: {matching}", "example_id": matching[0]})

    category_counts = Counter(str(example.get("category")) for example in examples)
    intensity_counts = Counter(str(example.get("personality_intensity")) for example in examples)
    token_counts = [estimate_token_count(example) for example in examples]
    openings: Counter[str] = Counter()
    closings: Counter[str] = Counter()
    markers: Counter[str] = Counter()
    for example in examples:
        assistant = conversation_text(example, assistant_only=True)
        opening, closing = opening_and_closing(assistant)
        if opening:
            openings[opening] += 1
        if closing:
            closings[closing] += 1
        lower = assistant.casefold()
        for term in CAT_TERMS:
            markers[term] += lower.count(term)

    repeated_openings = {phrase: count for phrase, count in openings.items() if count >= 3}
    repeated_closings = {phrase: count for phrase, count in closings.items() if count >= 3}
    error_count = sum(issue["severity"] == "error" for issue in issues) + len(parse_errors)
    warning_count = sum(issue["severity"] == "warning" for issue in issues)
    return {
        "status": "failed" if error_count else "passed",
        "files": [str(path) for path in paths],
        "example_count": len(examples),
        "error_count": error_count,
        "warning_count": warning_count,
        "parse_errors": parse_errors,
        "issues": issues,
        "category_counts": dict(sorted(category_counts.items())),
        "personality_intensity_counts": dict(sorted(intensity_counts.items())),
        "estimated_token_lengths": {
            "mean": round(statistics.fmean(token_counts), 2) if token_counts else 0,
            "p50": round(percentile(token_counts, 0.50), 2),
            "p90": round(percentile(token_counts, 0.90), 2),
            "p95": round(percentile(token_counts, 0.95), 2),
            "max": max(token_counts, default=0),
        },
        "cat_marker_counts": dict(markers),
        "repeated_openings": repeated_openings,
        "repeated_closings": repeated_closings,
    }


def markdown_report(report: dict[str, Any]) -> str:
    """Render a compact human-readable quality report."""

    lines = [
        "# Dataset quality report",
        "",
        f"- Status: **{report['status']}**",
        f"- Examples: {report['example_count']}",
        f"- Errors: {report['error_count']}",
        f"- Warnings: {report['warning_count']}",
        "",
        "## Category balance",
        "",
        "| Category | Count |",
        "| --- | ---: |",
    ]
    lines.extend(f"| {name} | {count} |" for name, count in report["category_counts"].items())
    lines.extend(["", "## Personality intensity", "", "| Intensity | Count |", "| --- | ---: |"])
    lines.extend(f"| {name} | {count} |" for name, count in report["personality_intensity_counts"].items())
    lengths = report["estimated_token_lengths"]
    lines.extend([
        "",
        "## Estimated token lengths",
        "",
        f"Mean {lengths['mean']}; p50 {lengths['p50']}; p90 {lengths['p90']}; p95 {lengths['p95']}; max {lengths['max']}.",
        "",
        "These estimates use characters/4. Run tokenizer analysis in the notebook for authoritative Qwen token counts.",
        "",
        "## Style checks",
        "",
        f"Cat markers: `{json.dumps(report['cat_marker_counts'], sort_keys=True)}`",
        f"Repeated openings (3+): `{json.dumps(report['repeated_openings'], sort_keys=True)}`",
        f"Repeated closings (3+): `{json.dumps(report['repeated_closings'], sort_keys=True)}`",
        "",
        "## Findings",
        "",
    ])
    if report["parse_errors"]:
        lines.extend(f"- ERROR: {message}" for message in report["parse_errors"])
    if report["issues"]:
        lines.extend(
            f"- {issue['severity'].upper()} `{issue['code']}` ({issue['example_id']}): {issue['message']}"
            for issue in report["issues"]
        )
    if not report["parse_errors"] and not report["issues"]:
        lines.append("No schema or heuristic findings.")
    lines.extend(["", "Heuristics are triage aids, not a substitute for manual review or model-based evaluation.", ""])
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="JSONL dataset(s) to validate")
    parser.add_argument("--json-report", type=Path, help="write a machine-readable report")
    parser.add_argument("--markdown-report", type=Path, help="write a human-readable report")
    parser.add_argument("--max-estimated-tokens", type=int, default=4096)
    parser.add_argument("--warnings-as-errors", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.max_estimated_tokens <= 0:
        LOGGER.error("--max-estimated-tokens must be positive")
        return 2
    report = analyze(args.paths, args.max_estimated_tokens)
    if args.json_report:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.markdown_report:
        args.markdown_report.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_report.write_text(markdown_report(report), encoding="utf-8")
    LOGGER.info("validated %d examples: %d errors, %d warnings", report["example_count"], report["error_count"], report["warning_count"])
    failed = report["error_count"] > 0 or (args.warnings_as_errors and report["warning_count"] > 0)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
