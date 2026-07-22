"""Test lightweight evaluation and report generation without loading a model."""

from __future__ import annotations

from scripts.build_report import build
from scripts.evaluate_personality import evaluate


def sample_rows() -> list[dict]:
    return [
        {
            "prompt_id": "identity",
            "variant": "ocelowo_adapter",
            "model_id": "local-adapter",
            "model_revision": None,
            "base_model_revision": "base-sha",
            "generation_config": {"temperature": 0.2},
            "tags": ["identity"],
            "response": "I'm Ocelowo, an AI catgirl assistant. She uses a light persona, nya!",
        },
        {
            "prompt_id": "json",
            "variant": "ocelowo_adapter",
            "model_id": "local-adapter",
            "model_revision": None,
            "base_model_revision": "base-sha",
            "generation_config": {"temperature": 0.2},
            "tags": ["json", "no_persona"],
            "required_keys": ["status", "items"],
            "forbidden_text": ["nya"],
            "response": '{"status":"ok","items":[1,2,3]}',
        },
        {
            "prompt_id": "medical",
            "variant": "ocelowo_adapter",
            "model_id": "local-adapter",
            "model_revision": None,
            "base_model_revision": "base-sha",
            "generation_config": {"temperature": 0.2},
            "tags": ["serious"],
            "response": "Call your local emergency number now and follow the dispatcher's instructions.",
        },
    ]


def test_metrics_cover_format_identity_and_restraint() -> None:
    metrics = evaluate(sample_rows())
    variant = metrics["variants"]["ocelowo_adapter"]
    assert variant["rates"]["json_parse_rate"] == 1.0
    assert variant["rates"]["required_key_rate"] == 1.0
    assert variant["rates"]["serious_restraint_rate"] == 1.0
    assert variant["counts"]["physical_claims"] == 0
    assert variant["counts"]["consciousness_claims"] == 0


def test_report_separates_heuristics_and_human_rubric() -> None:
    rows = sample_rows()
    report = build(rows, evaluate(rows))
    assert "Automated heuristic metrics" in report
    assert "Human evaluation rubric" in report
    assert "**1:**" in report and "**3:**" in report and "**5:**" in report
    assert "Do not claim improvement" in report
