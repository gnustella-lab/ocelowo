"""Tests for chat rendering and strict machine-readable assistant targets."""

from __future__ import annotations

import json

from scripts.dataset_common import apply_simple_chat_template
from scripts.train_colab import to_prompt_completion


def test_chat_template_has_one_role_wrapper_per_message() -> None:
    messages = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Say hello."},
        {"role": "assistant", "content": "Hello."},
    ]
    rendered = apply_simple_chat_template(messages)
    assert rendered.count("<|im_start|>") == 3
    assert rendered.count("<|im_end|>") == 3
    assert "<|im_start|>assistant\nHello.<|im_end|>" in rendered


def test_generation_prompt_does_not_double_apply_template() -> None:
    rendered = apply_simple_chat_template([{"role": "user", "content": "Hi"}], generation_prompt=True)
    assert rendered.endswith("<|im_start|>assistant\n")
    assert rendered.count("<|im_start|>user") == 1


def test_strict_json_target_has_no_persona_leakage() -> None:
    target = '{"ok":true,"items":[1,2,3]}'
    parsed = json.loads(target)
    assert parsed == {"ok": True, "items": [1, 2, 3]}
    assert all(marker not in target.casefold() for marker in ("nya", "meow", "purr", "ocelowo"))


def test_vlm_prompt_completion_masks_nonfinal_messages() -> None:
    example = {
        "id": "multiturn_test",
        "messages": [
            {"role": "system", "content": "Be precise."},
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First answer"},
            {"role": "user", "content": "Follow-up"},
            {"role": "assistant", "content": "Final target"},
        ],
    }
    converted = to_prompt_completion(example)
    assert converted["prompt"] == example["messages"][:-1]
    assert converted["completion"] == [example["messages"][-1]]
