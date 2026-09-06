"""Objective 2 - fine-tune the vision modality on medical imagery.

Base model:  ``unsloth/Llama-3.2-11B-Vision-Instruct`` (4-bit)
Datasets:    ``unsloth/Radiology_mini`` (ROCOv2 chest/CT images + expert captions)
             ``FreedomIntelligence/Med-MAT`` (dermatology and other modalities)
Method:      LoRA over both the vision and language towers, trained with TRL's
             ``SFTTrainer`` and a vision-aware data collator.

Each row becomes a chat-style exchange that mirrors a real clinical Q&A::

    user      [image] + "You are an expert radiographer. Describe the findings..."
    assistant the expert caption

Per the project report, radiology and dermatology are trained *separately* with
identical hyper-parameters, producing one adapter per domain.

Usage::

    python training/finetune_vision.py --domain radiology --max-steps 60
    python training/finetune_vision.py --domain dermatology --max-steps 60
    python training/finetune_vision.py --config training/configs/vision_radiology.yaml

Requires an NVIDIA GPU with >= 16 GB VRAM.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

from utils import (
    build_lora_config,
    default_arg_parser,
    load_backbone,
    load_config,
    log_trainable_parameters,
    save_adapter,
    set_seed,
    setup_logging,
    unsloth_available,
)

logger = logging.getLogger("training.vision")

# Domain presets. The instruction text matches ai_doctor.prompts so the served
# model is cued exactly the way it was trained.
DOMAINS: dict[str, dict[str, Any]] = {
    "radiology": {
        "dataset_name": "unsloth/Radiology_mini",
        "dataset_config": None,
        "image_column": "image",
        "caption_column": "caption",
        "instruction": (
            "You are an expert radiographer. Describe the findings in this image accurately, "
            "using correct anatomical and radiological terminology."
        ),
        "output_dir": "outputs/vision-radiology-lora",
    },
    "dermatology": {
        "dataset_name": "FreedomIntelligence/Med-MAT",
        "dataset_config": None,
        "image_column": "image",
        "caption_column": "caption",
        "instruction": (
            "You are a dermatologist. Describe the skin condition shown in this image, "
            "including morphology, distribution and the most likely diagnosis."
        ),
        "output_dir": "outputs/vision-dermatology-lora",
    },
}

DEFAULTS: dict[str, Any] = {
    "model_name": "unsloth/Llama-3.2-11B-Vision-Instruct",
    "domain": "radiology",
    "dataset_split": "train",
    "max_seq_length": 2048,
    "load_in_4bit": True,
    "lora_r": 16,
    "lora_alpha": 16,
    "lora_dropout": 0.0,
    "finetune_vision_layers": True,
    "finetune_language_layers": True,
    # Batch size 2 with 4 accumulation steps simulates an effective batch of 8,
    # which is what the project report used.
    "batch_size": 2,
    "gradient_accumulation_steps": 4,
    "learning_rate": 2e-4,
    "warmup_steps": 5,
    "max_steps": 60,
    "num_train_epochs": None,
    "weight_decay": 0.01,
    "lr_scheduler_type": "linear",
    "logging_steps": 1,
    "save_steps": 30,
    "seed": 3407,
    "num_samples": None,
    "report_to": "none",
    # Filled in from DOMAINS unless overridden explicitly.
    "dataset_name": None,
    "dataset_config": None,
    "image_column": None,
    "caption_column": None,
    "instruction": None,
    "output_dir": None,
}


def to_conversation(sample: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """Turn one dataset row into a single-turn image chat exchange."""
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": config["instruction"]},
                    {"type": "image", "image": sample[config["image_column"]]},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": sample[config["caption_column"]]}],
            },
        ]
    }


def apply_domain_defaults(config: dict[str, Any]) -> dict[str, Any]:
    """Fill any unset dataset field from the selected domain's preset."""
    domain = config["domain"]
    if domain not in DOMAINS:
        raise SystemExit(f"Unknown domain {domain!r}. Choose one of: {', '.join(sorted(DOMAINS))}.")
    for key, value in DOMAINS[domain].items():
        if config.get(key) is None:
            config[key] = value
    return config


def validate_columns(dataset: Any, config: dict[str, Any]) -> None:
    """Fail early and clearly when the dataset does not have the expected columns."""
    columns = set(dataset.column_names)
    missing = [
        config[key] for key in ("image_column", "caption_column") if config[key] not in columns
    ]
    if missing:
        raise SystemExit(
            f"Dataset {config['dataset_name']!r} has columns {sorted(columns)}, "
            f"but {missing} were expected. Override them with --image-column / --caption-column."
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = default_arg_parser(
        __doc__,
        {**DEFAULTS, "model_name": DEFAULTS["model_name"], "dataset_name": "per-domain preset"},
    )
    parser.add_argument(
        "--domain",
        choices=sorted(DOMAINS),
        default=None,
        help="Which imaging domain to train (default: radiology).",
    )
    parser.add_argument(
        "--dataset-config", default=None, help="Dataset subset, if the dataset has one."
    )
    parser.add_argument("--image-column", default=None)
    parser.add_argument("--caption-column", default=None)
    parser.add_argument("--instruction", default=None, help="Override the system instruction.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging()
    config = apply_domain_defaults(load_config(DEFAULTS, args))
    set_seed(config["seed"])

    logger.info("Training the %s domain.", config["domain"])
    logger.info("Configuration: %s", config)

    if not unsloth_available():
        logger.warning(
            "unsloth is not installed. Vision fine-tuning without it needs a manual "
            "collator; installing unsloth is strongly recommended for this script."
        )

    # --- 1. Model and processor -------------------------------------------
    model, processor = load_backbone(
        config["model_name"],
        max_seq_length=config["max_seq_length"],
        load_in_4bit=config["load_in_4bit"],
        vision=True,
    )

    # --- 2. LoRA over the vision and language towers ----------------------
    model = build_lora_config(model, config, vision=True)
    log_trainable_parameters(model)

    # --- 3. Dataset -------------------------------------------------------
    from datasets import load_dataset

    split = config["dataset_split"]
    if config["num_samples"]:
        split = f"{split}[:{config['num_samples']}]"

    logger.info("Loading %s (%s).", config["dataset_name"], split)
    dataset = load_dataset(config["dataset_name"], config["dataset_config"], split=split)
    validate_columns(dataset, config)

    conversations = [to_conversation(sample, config) for sample in dataset]
    logger.info("Prepared %d image-caption conversations.", len(conversations))
    logger.info("Example caption: %s", dataset[0][config["caption_column"]][:300])

    # --- 4. Training ------------------------------------------------------
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastVisionModel, is_bf16_supported
    from unsloth.trainer import UnslothVisionDataCollator

    FastVisionModel.for_training(model)

    training_args = SFTConfig(
        output_dir=config["output_dir"],
        per_device_train_batch_size=config["batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        learning_rate=config["learning_rate"],
        warmup_steps=config["warmup_steps"],
        max_steps=config["max_steps"] or -1,
        num_train_epochs=config["num_train_epochs"] or 1,
        weight_decay=config["weight_decay"],
        lr_scheduler_type=config["lr_scheduler_type"],
        logging_steps=config["logging_steps"],
        save_steps=config["save_steps"],
        seed=config["seed"],
        optim="adamw_8bit",
        report_to=config["report_to"],
        fp16=not is_bf16_supported(),
        bf16=is_bf16_supported(),
        # The collator produces the model inputs, so TRL must not touch the dataset.
        remove_unused_columns=False,
        dataset_text_field="",
        dataset_kwargs={"skip_prepare_dataset": True},
        dataset_num_proc=1,
        max_seq_length=config["max_seq_length"],
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=processor,
        train_dataset=conversations,
        data_collator=UnslothVisionDataCollator(model, processor),
        args=training_args,
    )

    logger.info("Starting training.")
    stats = trainer.train()
    logger.info("Training finished: %s", stats.metrics)

    # --- 5. Save ----------------------------------------------------------
    output = Path(config["output_dir"])
    save_adapter(model, processor, output)
    logger.info("Saved the %s adapter to %s.", config["domain"], output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
