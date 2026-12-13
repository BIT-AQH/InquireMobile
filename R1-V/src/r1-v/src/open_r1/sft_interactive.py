# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Stage-1 supervised fine-tuning (LoRA SFT) for InquireMobile on ShareGPT trajectories."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
import sys
from typing import Optional

import datasets
from datasets import load_dataset
from peft import PeftModel
from qwen_vl_utils import process_vision_info
import torch
import transformers
from transformers import (
    AutoConfig,
    AutoProcessor,
    Qwen2VLForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint
import trl
from trl import (
    ModelConfig,
    ScriptArguments,
    SFTTrainer,
    TrlParser,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
)

logger = logging.getLogger(__name__)


@dataclass
class InteractiveSFTScriptArguments(ScriptArguments):
    """Arguments for InquireMobile Stage-1 ShareGPT SFT."""

    data_root: str = field(
        default="data/InquireMobile",
        metadata={"help": "Root of the downloaded InquireMobile dataset (contains `data/` and `images/`)."},
    )
    train_file: str = field(
        default="data/interactive_sft.jsonl",
        metadata={"help": "SFT JSONL file, absolute or relative to `data_root`."},
    )
    max_pixels: int = field(
        default=1003520,
        metadata={"help": "Maximum number of pixels per image."},
    )
    min_pixels: int = field(
        default=3136,
        metadata={"help": "Minimum number of pixels per image."},
    )
    merge_and_save_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Optional output directory to save the merged full model after LoRA SFT."},
    )


@dataclass
class SFTConfig(trl.SFTConfig):
    """Extended SFTConfig matching R1-V options."""

    hub_model_revision: Optional[str] = field(default="main")
    overwrite_hub_revision: bool = field(default=False)
    push_to_hub_revision: bool = field(default=False)


processor = None
DATA_ROOT = "data/InquireMobile"
ASSISTANT_PREFIX_IDS: list[int] = []
IGNORED_TOKEN_IDS: set[int] = set()


def resolve_image_path(img_ref: str, data_root: str) -> str:
    """Resolve a dataset-relative image reference against ``data_root``."""
    if os.path.isabs(img_ref) and os.path.isfile(img_ref):
        return img_ref
    candidate = os.path.join(data_root, img_ref)
    if os.path.isfile(candidate):
        return candidate
    fallback = os.path.join(data_root, "images", "trajectory", os.path.basename(img_ref))
    if os.path.isfile(fallback):
        return fallback
    return candidate


def convert_sharegpt_example(example: dict, data_root: str) -> list[dict]:
    """Convert a ShareGPT-style InquireMobile SFT row into Qwen-VL chat messages."""
    conversations = example["conversations"]
    images = list(example.get("images") or [])
    img_idx = 0
    messages = []

    for turn in conversations:
        role_raw = turn["from"]
        val = turn["value"]
        if role_raw == "system":
            messages.append({"role": "system", "content": [{"type": "text", "text": val}]})
        elif role_raw in ("human", "user"):
            n_placeholders = val.count("<image>")
            if n_placeholders == 0:
                messages.append({"role": "user", "content": [{"type": "text", "text": val}]})
                continue
            if img_idx + n_placeholders > len(images):
                raise ValueError(f"Expected at least {img_idx + n_placeholders} images, got {len(images)}")
            parts = val.split("<image>")
            content = []
            for idx, part in enumerate(parts):
                if part:
                    content.append({"type": "text", "text": part})
                if idx < len(parts) - 1:
                    content.append({"type": "image", "image": resolve_image_path(images[img_idx], data_root)})
                    img_idx += 1
            messages.append({"role": "user", "content": content})
        elif role_raw in ("gpt", "assistant"):
            messages.append({"role": "assistant", "content": [{"type": "text", "text": val}]})
        else:
            raise ValueError(f"Unsupported conversation role: {role_raw!r}")

    if img_idx != len(images):
        raise ValueError(f"Unused images in example: used {img_idx} of {len(images)}")
    return messages


def _find_last_subsequence(seq: list[int], subseq: list[int]) -> int:
    """Return index immediately after the last match of ``subseq`` in ``seq`` (or 0)."""
    if not subseq or len(subseq) > len(seq):
        return 0
    width = len(subseq)
    for start in range(len(seq) - width, -1, -1):
        if seq[start : start + width] == subseq:
            return start + width
    return 0


def collate_fn(examples: list[dict]) -> dict:
    """Tokenize ShareGPT vision-language conversations and mask prompt/vision tokens in labels."""
    messages_batch = [convert_sharegpt_example(ex, DATA_ROOT) for ex in examples]
    texts = [
        processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        for msgs in messages_batch
    ]
    image_inputs = []
    for msgs in messages_batch:
        imgs, _ = process_vision_info(msgs)
        image_inputs.append(imgs)

    batch = processor(
        text=texts,
        images=image_inputs,
        return_tensors="pt",
        padding=True,
    )

    labels = batch["input_ids"].clone()
    for row_idx in range(labels.size(0)):
        ids = labels[row_idx].tolist()
        resp_start = _find_last_subsequence(ids, ASSISTANT_PREFIX_IDS)
        if resp_start > 0:
            labels[row_idx, :resp_start] = -100

    for tok_id in IGNORED_TOKEN_IDS:
        labels[labels == tok_id] = -100

    batch["labels"] = labels
    return batch


def _load_vlm_model(model_name_or_path: str, model_kwargs: dict, trust_remote_code: bool):
    config = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=trust_remote_code)
    is_qwen25 = (
        getattr(config, "model_type", "") == "qwen2_5_vl"
        or "2.5" in model_name_or_path.lower()
        or "2_5" in model_name_or_path.lower()
    )
    model_cls = Qwen2_5_VLForConditionalGeneration if is_qwen25 else Qwen2VLForConditionalGeneration
    return model_cls.from_pretrained(model_name_or_path, **model_kwargs), is_qwen25


def main(script_args, training_args, model_args):
    global processor, DATA_ROOT, ASSISTANT_PREFIX_IDS, IGNORED_TOKEN_IDS

    set_seed(training_args.seed)
    DATA_ROOT = script_args.data_root

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    log_level = training_args.get_process_log_level()
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    last_checkpoint = None
    if os.path.isdir(training_args.output_dir):
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
    if last_checkpoint is not None and training_args.resume_from_checkpoint is None:
        logger.info(f"Checkpoint detected, resuming training at {last_checkpoint=}.")

    train_path = (
        script_args.train_file
        if os.path.isabs(script_args.train_file)
        else os.path.join(script_args.data_root, script_args.train_file)
    )
    dataset = load_dataset("json", data_files=train_path, split="train")

    processor = AutoProcessor.from_pretrained(
        model_args.model_name_or_path,
        min_pixels=script_args.min_pixels,
        max_pixels=script_args.max_pixels,
        trust_remote_code=model_args.trust_remote_code,
    )
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    ASSISTANT_PREFIX_IDS = processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    IGNORED_TOKEN_IDS = {processor.tokenizer.pad_token_id}
    for tok_attr in ("image_token", "video_token"):
        tok = getattr(processor, tok_attr, None)
        if tok:
            tid = processor.tokenizer.convert_tokens_to_ids(tok)
            if tid is not None and tid >= 0:
                IGNORED_TOKEN_IDS.add(tid)
    for tok_str in ("<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"):
        tid = processor.tokenizer.convert_tokens_to_ids(tok_str)
        if tid is not None and tid >= 0 and tid != processor.tokenizer.unk_token_id:
            IGNORED_TOKEN_IDS.add(tid)

    torch_dtype = (
        model_args.torch_dtype
        if model_args.torch_dtype in ["auto", None]
        else getattr(torch, model_args.torch_dtype)
    )
    quantization_config = get_quantization_config(model_args)
    model_kwargs = dict(
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        attn_implementation=model_args.attn_implementation,
        torch_dtype=torch_dtype,
        use_cache=False if training_args.gradient_checkpointing else True,
        device_map=get_kbit_device_map() if quantization_config is not None else None,
        quantization_config=quantization_config,
    )
    model, is_qwen25 = _load_vlm_model(
        model_args.model_name_or_path, model_kwargs, model_args.trust_remote_code
    )

    training_args.dataset_kwargs = {"skip_prepare_dataset": True}
    training_args.remove_unused_columns = False
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=processor.tokenizer,
        data_collator=collate_fn,
        peft_config=get_peft_config(model_args),
    )

    checkpoint = training_args.resume_from_checkpoint or last_checkpoint
    train_result = trainer.train(resume_from_checkpoint=checkpoint)
    metrics = train_result.metrics
    metrics["train_samples"] = len(dataset)
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()

    trainer.save_model(training_args.output_dir)
    if trainer.accelerator.is_main_process:
        processor.save_pretrained(training_args.output_dir)
    trainer.accelerator.wait_for_everyone()

    if script_args.merge_and_save_dir and model_args.use_peft and trainer.accelerator.is_main_process:
        logger.info(f"Merging LoRA adapter into {script_args.merge_and_save_dir}...")
        merge_cls = Qwen2_5_VLForConditionalGeneration if is_qwen25 else Qwen2VLForConditionalGeneration
        base_model = merge_cls.from_pretrained(
            model_args.model_name_or_path,
            torch_dtype=torch_dtype or torch.bfloat16,
            trust_remote_code=model_args.trust_remote_code,
        )
        peft_model = PeftModel.from_pretrained(base_model, training_args.output_dir)
        merged = peft_model.merge_and_unload()
        merged.save_pretrained(script_args.merge_and_save_dir)
        processor.save_pretrained(script_args.merge_and_save_dir)
        logger.info(f"Merged checkpoint saved to {script_args.merge_and_save_dir}")
    trainer.accelerator.wait_for_everyone()


if __name__ == "__main__":
    parser = TrlParser((InteractiveSFTScriptArguments, SFTConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    main(script_args, training_args, model_args)
