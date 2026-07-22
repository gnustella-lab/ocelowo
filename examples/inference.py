#!/usr/bin/env python3
"""Load a local Ocelowo adapter on the pinned Qwen base and run one text prompt."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

LOGGER = logging.getLogger("ocelowo_inference")
BASE_MODEL = "Qwen/Qwen3-VL-4B-Instruct"
BASE_REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--base-revision", default=BASE_REVISION)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not args.adapter.is_dir() or not (args.adapter / "adapter_config.json").is_file():
        LOGGER.error("adapter directory is missing adapter_config.json: %s", args.adapter)
        return 2
    if args.max_new_tokens <= 0:
        LOGGER.error("--max-new-tokens must be positive")
        return 2
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required by this example; use the Colab notebook or a CUDA host")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        quantization = (
            BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
            if args.load_in_4bit else None
        )
        processor = AutoProcessor.from_pretrained(args.base_model, revision=args.base_revision, trust_remote_code=False)
        base = AutoModelForImageTextToText.from_pretrained(
            args.base_model,
            revision=args.base_revision,
            dtype=dtype,
            quantization_config=quantization,
            device_map="auto",
            trust_remote_code=False,
        )
        model = PeftModel.from_pretrained(base, str(args.adapter), is_trainable=False).eval()
        messages = [{"role": "user", "content": args.prompt}]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        response = processor.batch_decode(
            output[:, inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        LOGGER.error("inference failed: %s", exc)
        return 1
    print(response)
    return 0


if __name__ == "__main__":
    sys.exit(main())
