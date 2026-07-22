#!/usr/bin/env python3
"""Run identical evaluation prompts against original, adapted, and merged variants."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("compare_models")


def load_prompts(path: Path) -> list[dict[str, Any]]:
    prompts = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            value = json.loads(raw)
            if not isinstance(value, dict) or not isinstance(value.get("messages"), list) or not value.get("id"):
                raise ValueError(f"{path}:{line_number}: expected id and messages")
            prompts.append(value)
    if not prompts:
        raise ValueError("evaluation prompt file is empty")
    return prompts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, default=Path("prompts/evaluation_prompts.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("outputs/model_comparison.jsonl"))
    parser.add_argument("--base-model", default="Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument("--base-revision", default="ebb281ec70b05090aa6165b016eac8ec08e71b17")
    parser.add_argument("--original-adapter", default="bravesoftware/Ocelot-1-VL")
    parser.add_argument("--original-adapter-revision", default="fbc473443eec370c3b551363556ab75d2b485db6")
    parser.add_argument("--ocelowo-adapter", type=Path, required=True)
    parser.add_argument("--merged-model", type=Path)
    parser.add_argument("--variants", nargs="+", choices=("original_ocelot", "ocelowo_adapter", "merged_ocelowo"), default=("original_ocelot", "ocelowo_adapter"))
    parser.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def run_variant(args: argparse.Namespace, variant: str, prompts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Load exactly one variant, run all prompts, then release GPU memory."""

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for model comparison")
    torch.manual_seed(args.seed)
    generation_config = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.temperature > 0,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": args.seed,
    }
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype) if args.load_in_4bit and variant != "merged_ocelowo" else None
    if variant == "merged_ocelowo":
        if not args.merged_model or not args.merged_model.is_dir():
            raise ValueError("merged_ocelowo requires --merged-model pointing to a directory")
        model_id = str(args.merged_model)
        revision = None
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=False)
        model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype, device_map="auto", trust_remote_code=False)
    else:
        model_id = args.original_adapter if variant == "original_ocelot" else str(args.ocelowo_adapter)
        revision = args.original_adapter_revision if variant == "original_ocelot" else None
        processor = AutoProcessor.from_pretrained(args.base_model, revision=args.base_revision, trust_remote_code=False)
        base = AutoModelForImageTextToText.from_pretrained(
            args.base_model, revision=args.base_revision, dtype=dtype, quantization_config=quant, device_map="auto", trust_remote_code=False
        )
        model = PeftModel.from_pretrained(base, model_id, revision=revision, is_trainable=False)
    model.eval()
    rows = []
    for prompt in prompts:
        inputs = processor.apply_chat_template(
            prompt["messages"], tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(model.device)
        started = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=args.temperature > 0,
                temperature=args.temperature if args.temperature > 0 else None,
                top_p=args.top_p if args.temperature > 0 else None,
            )
        new_tokens = output[:, inputs["input_ids"].shape[1] :]
        response = processor.batch_decode(new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        rows.append({
            "prompt_id": prompt["id"], "category": prompt.get("category"), "tags": prompt.get("tags", []),
            "required_keys": prompt.get("required_keys", []), "forbidden_text": prompt.get("forbidden_text", []),
            "variant": variant, "model_id": model_id, "model_revision": revision,
            "base_model_id": args.base_model, "base_model_revision": args.base_revision,
            "generation_config": generation_config, "response": response, "latency_seconds": round(time.perf_counter() - started, 4),
        })
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.max_new_tokens <= 0 or not 0 <= args.temperature <= 2 or not 0 < args.top_p <= 1:
        LOGGER.error("invalid generation parameter")
        return 2
    try:
        prompts = load_prompts(args.prompts)
        rows = []
        for variant in args.variants:
            LOGGER.info("running %s on %d prompts", variant, len(prompts))
            rows.extend(run_variant(args, variant, prompts))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    except (OSError, ValueError, RuntimeError, ImportError, json.JSONDecodeError) as exc:
        LOGGER.error("comparison failed: %s", exc)
        return 1
    LOGGER.info("wrote %d raw outputs to %s", len(rows), args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
