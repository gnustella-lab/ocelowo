#!/usr/bin/env python3
"""Inspect pinned Ocelot/Qwen metadata, tokenizer limits, modules, and compatibility."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("inspect_model")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default="Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument("--base-revision", default="ebb281ec70b05090aa6165b016eac8ec08e71b17")
    parser.add_argument("--adapter", default="bravesoftware/Ocelot-1-VL")
    parser.add_argument("--adapter-revision", default="fbc473443eec370c3b551363556ab75d2b485db6")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--enumerate-modules", action="store_true", help="construct an empty model to verify target modules")
    return parser


def inspect(args: argparse.Namespace) -> dict[str, Any]:
    """Fetch small configuration files only; never download model weights."""

    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as exc:
        raise RuntimeError("install huggingface-hub to inspect model metadata") from exc
    api = HfApi()
    base_info = api.model_info(args.base_model, revision=args.base_revision)
    adapter_info = api.model_info(args.adapter, revision=args.adapter_revision)
    base_config_path = hf_hub_download(args.base_model, "config.json", revision=args.base_revision)
    tokenizer_path = hf_hub_download(args.base_model, "tokenizer_config.json", revision=args.base_revision)
    adapter_config_path = hf_hub_download(args.adapter, "adapter_config.json", revision=args.adapter_revision)
    base_config = json.loads(Path(base_config_path).read_text(encoding="utf-8"))
    tokenizer_config = json.loads(Path(tokenizer_path).read_text(encoding="utf-8"))
    adapter_config = json.loads(Path(adapter_config_path).read_text(encoding="utf-8"))
    report: dict[str, Any] = {
        "base_model": {
            "id": args.base_model,
            "requested_revision": args.base_revision,
            "resolved_sha": base_info.sha,
            "license": (base_info.card_data or {}).get("license") if isinstance(base_info.card_data, dict) else getattr(base_info.card_data, "license", None),
            "architecture": base_config.get("architectures"),
            "model_type": base_config.get("model_type"),
            "context_length": tokenizer_config.get("model_max_length") or base_config.get("text_config", {}).get("max_position_embeddings"),
            "tokenizer_class": tokenizer_config.get("tokenizer_class"),
            "chat_template_present": bool(tokenizer_config.get("chat_template")),
            "trust_remote_code_required": False,
        },
        "ocelot_adapter": {
            "id": args.adapter,
            "requested_revision": args.adapter_revision,
            "resolved_sha": adapter_info.sha,
            "license": (adapter_info.card_data or {}).get("license") if isinstance(adapter_info.card_data, dict) else getattr(adapter_info.card_data, "license", None),
            "base_model_name_or_path": adapter_config.get("base_model_name_or_path"),
            "peft_type": adapter_config.get("peft_type"),
            "rank": adapter_config.get("r"),
            "alpha": adapter_config.get("lora_alpha"),
            "dropout": adapter_config.get("lora_dropout"),
            "target_modules": sorted(adapter_config.get("target_modules") or []),
            "task_type": adapter_config.get("task_type"),
        },
        "compatibility": {
            "transformers": "native Qwen3VLForConditionalGeneration support",
            "peft": "released artifact is a PEFT LoRA adapter; continuation is supported",
            "trl": "SFTTrainer accepts a preloaded trainable PeftModel",
            "bitsandbytes": "supported for 4-bit base loading with PEFT preparation on NVIDIA CUDA",
            "unsloth": "Qwen3-VL support exists, but this project does not rely on its patch layer",
            "axolotl": "Qwen3-VL support exists in current releases; not selected to keep the Colab path smaller",
        },
    }
    if adapter_config.get("base_model_name_or_path") != args.base_model:
        report["fatal_mismatch"] = "adapter base model does not match requested base model"
    if args.enumerate_modules:
        try:
            from accelerate import init_empty_weights
            from transformers import AutoConfig, AutoModelForImageTextToText
        except ImportError as exc:
            raise RuntimeError("--enumerate-modules requires accelerate and transformers") from exc
        config = AutoConfig.from_pretrained(args.base_model, revision=args.base_revision, trust_remote_code=False)
        with init_empty_weights():
            model = AutoModelForImageTextToText.from_config(config, trust_remote_code=False)
        names = [name for name, _ in model.named_modules()]
        targets = adapter_config.get("target_modules") or []
        report["target_module_matches"] = {
            target: sum(name == target or name.endswith("." + target) for name in names) for target in targets
        }
        missing = [target for target, count in report["target_module_matches"].items() if count == 0]
        if missing:
            report["fatal_mismatch"] = f"adapter target modules missing from architecture: {missing}"
    return report


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        report = inspect(args)
    except (OSError, ValueError, RuntimeError) as exc:
        LOGGER.error("inspection failed: %s", exc)
        return 1
    rendered = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 1 if report.get("fatal_mismatch") else 0


if __name__ == "__main__":
    sys.exit(main())
