#!/usr/bin/env python3
"""Run resumable Ocelowo SFT from a YAML preset on a CUDA Colab runtime."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("train_colab")

REQUIRED_KEYS = {
    "base_model_id", "base_model_revision", "ocelot_adapter_id", "ocelot_adapter_revision",
    "training_mode", "dataset_path", "validation_path", "dataset_format", "output_dir", "max_sequence_length",
    "lora_rank", "lora_alpha", "lora_dropout", "lora_target_modules", "learning_rate",
    "num_train_epochs", "max_steps", "per_device_train_batch_size", "gradient_accumulation_steps",
    "warmup_ratio", "weight_decay", "logging_steps", "save_steps", "eval_steps",
    "save_total_limit", "seed", "quantization_mode", "precision_mode", "gradient_checkpointing",
    "sequence_packing", "assistant_only_loss", "dry_run", "experiment_name",
}


def load_config(path: Path) -> dict[str, Any]:
    """Load and minimally validate a training preset."""

    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("install PyYAML before loading a preset") from exc
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML object")
    missing = sorted(REQUIRED_KEYS - data.keys())
    if missing:
        raise ValueError(f"preset is missing required keys: {missing}")
    if data["training_mode"] not in {"continue_ocelot", "fresh_base_adapter"}:
        raise ValueError("training_mode must be continue_ocelot or fresh_base_adapter")
    if data["quantization_mode"] not in {"nf4_4bit", "none"}:
        raise ValueError("quantization_mode must be nf4_4bit or none")
    if data["dataset_format"] != "messages_to_prompt_completion":
        raise ValueError("dataset_format must be messages_to_prompt_completion")
    if data["sequence_packing"]:
        raise ValueError("TRL 0.26.1 does not support sequence packing for vision-language models; set sequence_packing: false")
    return data


def resolve_path(value: str, repository_root: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else repository_root / path


def validate_checkpoint(path: Path) -> None:
    """Require both Trainer state and adapter data before resuming."""

    if not path.is_dir():
        raise ValueError(f"resume checkpoint is not a directory: {path}")
    if not (path / "trainer_state.json").is_file():
        raise ValueError(f"resume checkpoint lacks trainer_state.json: {path}")
    if not any(path.rglob("adapter_config.json")):
        raise ValueError(f"resume checkpoint contains no adapter_config.json: {path}")


def to_prompt_completion(example: dict[str, Any]) -> dict[str, Any]:
    """Convert canonical chat data to TRL's VLM-safe completion-loss schema."""

    messages = example.get("messages")
    if not isinstance(messages, list) or not messages or messages[-1].get("role") != "assistant":
        raise ValueError(f"example {example.get('id')} must end with an assistant message")
    return {"prompt": messages[:-1], "completion": [messages[-1]]}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/low_memory.yaml"))
    parser.add_argument("--repository-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, help="override preset output_dir")
    parser.add_argument("--resume-from-checkpoint", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="force two-step tiny training")
    mode.add_argument("--full-run", action="store_true", help="use the complete configured split")
    parser.add_argument("--confirm-full-run", action="store_true", help="required safety latch with --full-run")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        config = load_config(args.config)
        repository_root = args.repository_root.resolve()
        dry_run = True if args.dry_run else False if args.full_run else bool(config["dry_run"])
        if not dry_run and not args.confirm_full_run:
            raise ValueError("full training requires both --full-run and --confirm-full-run")
        dataset_path = resolve_path(str(config["dataset_path"]), repository_root)
        validation_path = resolve_path(str(config["validation_path"]), repository_root)
        output_root = (args.output_dir or resolve_path(str(config["output_dir"]), repository_root)).resolve()
        # Dry runs and full runs must never share Trainer checkpoint numbering or
        # accidentally resume/overwrite one another.
        output_dir = output_root / ("dry-run" if dry_run else "full-run")
        resume = args.resume_from_checkpoint or (
            resolve_path(str(config["resume_from_checkpoint"]), repository_root)
            if config.get("resume_from_checkpoint") else None
        )
        if not dataset_path.is_file() or not validation_path.is_file():
            raise ValueError(f"missing dataset split: {dataset_path} or {validation_path}")
        if resume:
            if dry_run:
                raise ValueError("resume is supported for full runs; pass --full-run --confirm-full-run")
            validate_checkpoint(resume)
        free_gb = shutil.disk_usage(output_root.parent if output_root.parent.exists() else repository_root).free / 1024**3
        if free_gb < 8:
            raise ValueError(f"only {free_gb:.1f} GB free; at least 8 GB is required for caches/checkpoints")

        import torch
        from datasets import load_dataset
        from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
        from trl import SFTConfig, SFTTrainer

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Select Runtime > Change runtime type > GPU in Colab.")
        properties = torch.cuda.get_device_properties(0)
        vram_gb = properties.total_memory / 1024**3
        minimum_vram = float(config.get("minimum_vram_gb", 0))
        if vram_gb < minimum_vram:
            raise RuntimeError(
                f"detected {properties.name} with {vram_gb:.1f} GB, below the preset minimum {minimum_vram:.1f} GB; choose a smaller preset"
            )
        bf16_supported = bool(torch.cuda.is_bf16_supported())
        precision = config["precision_mode"]
        use_bf16 = precision == "bf16" and bf16_supported or precision == "auto" and bf16_supported
        use_fp16 = not use_bf16
        if precision == "bf16" and not bf16_supported:
            raise RuntimeError("preset requires BF16 but the detected GPU does not support it; use precision_mode: auto or fp16")
        dtype = torch.bfloat16 if use_bf16 else torch.float16
        quantization_config = None
        if config["quantization_mode"] == "nf4_4bit":
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )

        LOGGER.info("GPU: %s, %.1f GB; precision=%s; free disk=%.1f GB", properties.name, vram_gb, "bf16" if use_bf16 else "fp16", free_gb)
        processor = AutoProcessor.from_pretrained(
            config["base_model_id"], revision=config["base_model_revision"], trust_remote_code=False
        )
        model = AutoModelForImageTextToText.from_pretrained(
            config["base_model_id"],
            revision=config["base_model_revision"],
            dtype=dtype,
            quantization_config=quantization_config,
            device_map="auto",
            trust_remote_code=False,
        )
        if quantization_config is not None:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=bool(config["gradient_checkpointing"]))

        expected_targets = set(config["lora_target_modules"])
        if config["training_mode"] == "continue_ocelot":
            model = PeftModel.from_pretrained(
                model,
                config["ocelot_adapter_id"],
                revision=config["ocelot_adapter_revision"],
                is_trainable=True,
                adapter_name="ocelowo",
            )
            peft_config = model.peft_config["ocelowo"]
            actual_targets = set(peft_config.target_modules or [])
            invariants = (peft_config.r, peft_config.lora_alpha, float(peft_config.lora_dropout), actual_targets)
            expected = (config["lora_rank"], config["lora_alpha"], float(config["lora_dropout"]), expected_targets)
            if invariants != expected:
                raise RuntimeError(f"released Ocelot adapter invariants {invariants} do not match preset {expected}")
        else:
            available = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
            missing_targets = expected_targets - available
            if missing_targets:
                raise RuntimeError(f"LoRA targets do not exist in loaded architecture: {sorted(missing_targets)}")
            model = get_peft_model(model, LoraConfig(
                r=int(config["lora_rank"]),
                lora_alpha=int(config["lora_alpha"]),
                lora_dropout=float(config["lora_dropout"]),
                target_modules=sorted(expected_targets),
                bias="none",
                task_type="CAUSAL_LM",
            ), adapter_name="ocelowo")
        for name, parameter in model.named_parameters():
            if name.startswith("visual.") or ".visual." in name:
                parameter.requires_grad = False
        model.config.use_cache = False
        model.print_trainable_parameters()

        dataset = load_dataset("json", data_files={"train": str(dataset_path), "validation": str(validation_path)})
        if config["assistant_only_loss"]:
            # TRL 0.26.1 rejects assistant_only_loss=True for VLMs. Conversational
            # prompt/completion data is its supported VLM path for masking every
            # prompt token and learning only the final assistant completion.
            dataset = dataset.map(to_prompt_completion, desc="Build completion-only conversations")
        train_dataset = dataset["train"]
        eval_dataset = dataset["validation"]
        if dry_run:
            train_dataset = train_dataset.select(range(min(8, len(train_dataset))))
            eval_dataset = eval_dataset.select(range(min(4, len(eval_dataset))))
            if not train_dataset or not eval_dataset:
                raise RuntimeError("dry run requires at least one train and validation example")

        output_dir.mkdir(parents=True, exist_ok=True)
        resolved = dict(config)
        resolved.update({
            "resolved_output_dir": str(output_dir),
            "resolved_dataset_path": str(dataset_path),
            "resolved_validation_path": str(validation_path),
            "resolved_precision": "bf16" if use_bf16 else "fp16",
            "detected_gpu": properties.name,
            "detected_vram_gb": round(vram_gb, 2),
            "dry_run": dry_run,
        })
        (output_dir / "resolved_config.json").write_text(json.dumps(resolved, indent=2) + "\n", encoding="utf-8")
        training_args = SFTConfig(
            output_dir=str(output_dir),
            run_name=str(config["experiment_name"]),
            max_length=int(config["max_sequence_length"]),
            packing=bool(config["sequence_packing"]),
            # VLM-compatible assistant masking is implemented by the conversational
            # prompt/completion conversion above. TRL masks the completion boundary.
            assistant_only_loss=False,
            completion_only_loss=bool(config["assistant_only_loss"]),
            learning_rate=float(config["learning_rate"]),
            num_train_epochs=float(config["num_train_epochs"]),
            max_steps=2 if dry_run else int(config["max_steps"]),
            per_device_train_batch_size=int(config["per_device_train_batch_size"]),
            per_device_eval_batch_size=int(config.get("per_device_eval_batch_size", 1)),
            gradient_accumulation_steps=1 if dry_run else int(config["gradient_accumulation_steps"]),
            warmup_ratio=float(config["warmup_ratio"]),
            weight_decay=float(config["weight_decay"]),
            max_grad_norm=float(config.get("max_grad_norm", 1.0)),
            logging_steps=1 if dry_run else int(config["logging_steps"]),
            save_steps=1 if dry_run else int(config["save_steps"]),
            eval_steps=1 if dry_run else int(config["eval_steps"]),
            eval_strategy="steps",
            save_strategy="steps",
            save_total_limit=int(config["save_total_limit"]),
            seed=int(config["seed"]),
            data_seed=int(config["seed"]),
            bf16=use_bf16,
            fp16=use_fp16,
            gradient_checkpointing=bool(config["gradient_checkpointing"]),
            gradient_checkpointing_kwargs={"use_reentrant": False},
            report_to="none",
            remove_unused_columns=False,
        )
        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processor,
        )
        result = trainer.train(resume_from_checkpoint=str(resume) if resume else None)
        trainer.save_state()
        final_adapter = output_dir / "final_adapter"
        trainer.model.save_pretrained(final_adapter, safe_serialization=True)
        processor.save_pretrained(final_adapter)
        metrics = dict(result.metrics)
        metrics.update(trainer.evaluate())
        trainer.log_metrics("final", metrics)
        trainer.save_metrics("final", metrics)
        LOGGER.info("saved adapter to %s", final_adapter)
        return 0
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        LOGGER.error("training aborted: %s", exc)
        return 1


if __name__ == "__main__":
    # Avoid allocator fragmentation before torch imports honor this variable.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    sys.exit(main())
