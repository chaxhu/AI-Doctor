"""Objective 1 - fine-tune the text modality for chain-of-thought clinical reasoning.

Base model:  ``unsloth/DeepSeek-R1-Distill-Llama-8B`` (4-bit)
Dataset:     ``FreedomIntelligence/medical-o1-reasoning-SFT`` (``en`` subset, 25.4k rows)
Method:      LoRA (parameter-efficient) supervised fine-tuning via TRL's ``SFTTrainer``

The dataset gives three columns - ``Question``, ``Complex_CoT`` and ``Response``.
Each row is rendered into one prompt that teaches the model to reason inside
``<think>`` tags before committing to an answer, which is what makes the served
model's reasoning inspectable.

Usage::

    python training/finetune_text_cot.py --max-steps 60
    python training/finetune_text_cot.py --config training/configs/text_cot.yaml
    python training/finetune_text_cot.py --num-samples 500 --output-dir outputs/quick-run

Requires an NVIDIA GPU with >= 16 GB VRAM. Install with::

    pip install -r requirements-train.txt
    pip install "unsloth[cu121-torch240] @ git+https://github.com/unslothai/unsloth.git"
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
)

logger = logging.getLogger("training.text_cot")

DEFAULTS: dict[str, Any] = {
    "model_name": "unsloth/DeepSeek-R1-Distill-Llama-8B",
    "dataset_name": "FreedomIntelligence/medical-o1-reasoning-SFT",
    "dataset_config": "en",
    "dataset_split": "train",
    "output_dir": "outputs/text-cot-lora",
    "max_seq_length": 2048,
    "load_in_4bit": True,
    "lora_r": 16,
    "lora_alpha": 16,
    "lora_dropout": 0.0,
    "target_modules": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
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
}

# The training-time prompt. ai_doctor.prompts mirrors this instruction style so
# the served model is cued the same way it was tuned.
PROMPT_TEMPLATE = """Below is an instruction describing a clinical task, paired with a patient's question.
Write a response that reasons carefully before answering.

Before answering, think through the case step by step inside <think> tags: consider the
presentation, the relevant differential, and the evidence for and against each option.

### Question:
{question}

### Response:
<think>
{reasoning}
</think>
{answer}"""

INFERENCE_TEMPLATE = """Below is an instruction describing a clinical task, paired with a patient's question.
Write a response that reasons carefully before answering.

Before answering, think through the case step by step inside <think> tags: consider the
presentation, the relevant differential, and the evidence for and against each option.

### Question:
{question}

### Response:
<think>
"""


def format_dataset(dataset: Any, eos_token: str) -> Any:
    """Render each row into a single ``text`` column for the SFT trainer.

    The EOS token must be appended explicitly; without it the model never learns
    to stop and will ramble past the end of its answer at inference time.
    """

    def _format(batch: dict[str, list[str]]) -> dict[str, list[str]]:
        texts = [
            PROMPT_TEMPLATE.format(question=question, reasoning=reasoning, answer=answer)
            + eos_token
            for question, reasoning, answer in zip(
                batch["Question"], batch["Complex_CoT"], batch["Response"], strict=True
            )
        ]
        return {"text": texts}

    return dataset.map(_format, batched=True, desc="Formatting prompts")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = default_arg_parser(__doc__, DEFAULTS)
    parser.add_argument(
        "--dataset-config", default=None, help="Dataset subset to load (default: en)."
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging()
    config = load_config(DEFAULTS, args)
    set_seed(config["seed"])

    logger.info("Configuration: %s", config)

    # --- 1. Model and tokenizer ------------------------------------------
    model, tokenizer = load_backbone(
        config["model_name"],
        max_seq_length=config["max_seq_length"],
        load_in_4bit=config["load_in_4bit"],
        vision=False,
    )

    # --- 2. LoRA adapters -------------------------------------------------
    model = build_lora_config(model, config, vision=False)
    log_trainable_parameters(model)

    # --- 3. Dataset -------------------------------------------------------
    from datasets import load_dataset

    logger.info(
        "Loading %s (%s / %s).",
        config["dataset_name"],
        config["dataset_config"],
        config["dataset_split"],
    )
    split = config["dataset_split"]
    if config["num_samples"]:
        split = f"{split}[:{config['num_samples']}]"

    dataset = load_dataset(config["dataset_name"], config["dataset_config"], split=split)
    dataset = format_dataset(dataset, tokenizer.eos_token or "")
    logger.info("Prepared %d training examples.", len(dataset))
    logger.info("Example prompt:\n%s", dataset[0]["text"][:800])

    # --- 4. Training ------------------------------------------------------
    from trl import SFTConfig, SFTTrainer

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
        dataset_text_field="text",
        max_seq_length=config["max_seq_length"],
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=training_args,
    )

    logger.info("Starting training.")
    stats = trainer.train()
    logger.info("Training finished: %s", stats.metrics)

    # --- 5. Save ----------------------------------------------------------
    output = Path(config["output_dir"])
    save_adapter(model, tokenizer, output)
    logger.info(
        "Done. Load the adapter for inference with:\n"
        "    from peft import PeftModel\n"
        "    model = PeftModel.from_pretrained(base_model, %r)",
        str(output),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
