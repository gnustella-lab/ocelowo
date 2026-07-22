"""Validate all Colab presets without loading model weights."""

from __future__ import annotations

from pathlib import Path

from scripts.train_colab import load_config


def test_all_presets_load_and_pin_the_same_artifacts() -> None:
    configs = [load_config(path) for path in sorted(Path("configs").glob("*.yaml"))]
    assert len(configs) == 3
    assert {config["base_model_revision"] for config in configs} == {
        "ebb281ec70b05090aa6165b016eac8ec08e71b17"
    }
    assert {config["ocelot_adapter_revision"] for config in configs} == {
        "fbc473443eec370c3b551363556ab75d2b485db6"
    }
    expected_targets = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    for config in configs:
        assert config["training_mode"] == "continue_ocelot"
        assert config["dataset_format"] == "messages_to_prompt_completion"
        assert config["lora_rank"] == 64
        assert config["lora_alpha"] == 128
        assert set(config["lora_target_modules"]) == expected_targets
        assert config["dry_run"] is True
