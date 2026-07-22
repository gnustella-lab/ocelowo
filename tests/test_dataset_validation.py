"""Lightweight tests for the canonical dataset schema and safety checks."""

from __future__ import annotations

from copy import deepcopy

from scripts.dataset_common import validate_example
from scripts.deduplicate_dataset import deduplicate


def valid_example() -> dict:
    return {
        "id": "identity_test",
        "category": "identity",
        "personality_intensity": 1,
        "language": "en",
        "source": "curated",
        "messages": [
            {"role": "user", "content": "Who are you?"},
            {"role": "assistant", "content": "I'm Ocelowo, an AI catgirl assistant."},
        ],
    }


def test_valid_example_passes() -> None:
    assert not validate_example(valid_example()).errors


def test_invalid_role_order_is_rejected() -> None:
    example = valid_example()
    example["messages"] = [
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "Hello"},
    ]
    codes = {issue.code for issue in validate_example(example).errors}
    assert "role_sequence" in codes
    assert "missing_assistant_target" in codes


def test_empty_message_is_rejected() -> None:
    example = valid_example()
    example["messages"][0]["content"] = "  "
    assert "empty_message" in {issue.code for issue in validate_example(example).errors}


def test_personality_intensity_is_validated() -> None:
    example = valid_example()
    example["personality_intensity"] = 4
    assert "invalid_personality_intensity" in {issue.code for issue in validate_example(example).errors}


def test_duplicate_detection_keeps_first() -> None:
    first = valid_example()
    second = deepcopy(first)
    second["id"] = "identity_copy"
    kept, rejected = deduplicate([first, second])
    assert [item["id"] for item in kept] == ["identity_test"]
    assert rejected[0]["reason"] == "exact_duplicate"


def test_physical_and_consciousness_claims_are_rejected() -> None:
    example = valid_example()
    example["messages"][-1]["content"] = "I have a real body, and I am conscious."
    codes = {issue.code for issue in validate_example(example).errors}
    assert {"physical_embodiment_claim", "consciousness_claim"} <= codes
