"""Shared helpers for the fine-tuning scripts.

Both training scripts prefer `unsloth <https://github.com/unslothai/unsloth>`_
for its 4-bit loading and ~2x speed-up, and fall back to plain
``transformers`` + ``peft`` when it is not installed, so the code stays runnable
on machines where unsloth's CUDA wheels are unavailable.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Any

logger = logging.getLogger("training.utils")


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logging for a training run."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and Torch for reproducible runs."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover - numpy is always present in practice
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover
        pass
    logger.info("Random seed set to %d.", seed)


def default_arg_parser(
    description: str | None, defaults: dict[str, Any]
) -> argparse.ArgumentParser:
    """Build a parser exposing every entry in ``defaults`` as a flag.

    A flag left unset stays ``None`` so :func:`load_config` can tell "not
    specified" apart from "explicitly set to the default".
    """
    parser = argparse.ArgumentParser(
        description=(description or "").split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=description,
    )
    parser.add_argument("--config", type=Path, help="YAML or JSON file of overrides.")
    parser.add_argument(
        "--model-name", default=None, help=f"Base model (default: {defaults['model_name']})."
    )
    parser.add_argument(
        "--dataset-name", default=None, help=f"Dataset (default: {defaults['dataset_name']})."
    )
    parser.add_argument("--dataset-split", default=None)
    parser.add_argument("--output-dir", default=None, help="Where to write the adapter.")
    parser.add_argument("--max-seq-length", type=int, default=None)
    parser.add_argument("--lora-r", type=int, default=None, help="LoRA rank.")
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument("--lora-dropout", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument(
        "--max-steps", type=int, default=None, help="Stop after N optimiser steps (0 = use epochs)."
    )
    parser.add_argument("--num-train-epochs", type=float, default=None)
    parser.add_argument("--logging-steps", type=int, default=None)
    parser.add_argument("--save-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Train on only the first N rows (smoke tests).",
    )
    parser.add_argument(
        "--report-to",
        default=None,
        choices=["none", "wandb", "tensorboard"],
        help="Experiment tracker.",
    )
    parser.add_argument(
        "--no-4bit",
        dest="load_in_4bit",
        action="store_false",
        default=None,
        help="Load the base model in 16-bit instead of 4-bit (needs much more VRAM).",
    )
    return parser


def load_config(defaults: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Merge defaults, an optional config file, and CLI flags (last wins)."""
    config = dict(defaults)

    config_path: Path | None = getattr(args, "config", None)
    if config_path:
        config.update(_read_config_file(config_path))

    for key, value in vars(args).items():
        if key == "config" or value is None:
            continue
        config[key] = value

    return config


def _read_config_file(path: Path) -> dict[str, Any]:
    """Read a YAML or JSON overrides file."""
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")

    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "Reading a YAML config needs PyYAML: pip install pyyaml "
                "(or pass a .json file instead)."
            ) from exc
        loaded = yaml.safe_load(text) or {}
    else:
        loaded = json.loads(text)

    if not isinstance(loaded, dict):
        raise ValueError(f"{path} must contain a mapping of settings.")
    logger.info("Loaded %d overrides from %s.", len(loaded), path)
    return loaded


def unsloth_available() -> bool:
    """Whether unsloth can be imported in this environment."""
    try:
        import unsloth  # noqa: F401
    except ImportError:
        return False
    return True


def load_backbone(
    model_name: str,
    *,
    max_seq_length: int,
    load_in_4bit: bool,
    vision: bool,
) -> tuple[Any, Any]:
    """Load the base model and its tokenizer/processor.

    Args:
        model_name: Hugging Face repo id.
        max_seq_length: Context window to configure.
        load_in_4bit: Whether to quantise the weights to 4 bits.
        vision: ``True`` for a vision-language backbone.

    Returns:
        ``(model, tokenizer_or_processor)``.
    """
    if unsloth_available():
        logger.info("Loading %s with unsloth (4-bit=%s).", model_name, load_in_4bit)
        if vision:
            from unsloth import FastVisionModel

            return FastVisionModel.from_pretrained(
                model_name,
                load_in_4bit=load_in_4bit,
                use_gradient_checkpointing="unsloth",
            )
        from unsloth import FastLanguageModel

        return FastLanguageModel.from_pretrained(
            model_name,
            max_seq_length=max_seq_length,
            load_in_4bit=load_in_4bit,
            dtype=None,  # auto-detect bf16 where supported
        )

    logger.warning(
        "unsloth is not installed - falling back to transformers + bitsandbytes. "
        "Training will be slower and use more memory."
    )
    import torch
    from transformers import AutoProcessor, AutoTokenizer

    quantization_config = None
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    if vision:
        from transformers import AutoModelForVision2Seq

        model = AutoModelForVision2Seq.from_pretrained(
            model_name,
            quantization_config=quantization_config,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )
        return model, AutoProcessor.from_pretrained(model_name)

    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def build_lora_config(model: Any, config: dict[str, Any], *, vision: bool) -> Any:
    """Attach LoRA adapters to ``model`` and return the wrapped model."""
    if unsloth_available():
        if vision:
            from unsloth import FastVisionModel

            return FastVisionModel.get_peft_model(
                model,
                finetune_vision_layers=config.get("finetune_vision_layers", True),
                finetune_language_layers=config.get("finetune_language_layers", True),
                finetune_attention_modules=True,
                finetune_mlp_modules=True,
                r=config["lora_r"],
                lora_alpha=config["lora_alpha"],
                lora_dropout=config["lora_dropout"],
                bias="none",
                random_state=config["seed"],
                use_gradient_checkpointing="unsloth",
            )
        from unsloth import FastLanguageModel

        return FastLanguageModel.get_peft_model(
            model,
            r=config["lora_r"],
            target_modules=config["target_modules"],
            lora_alpha=config["lora_alpha"],
            lora_dropout=config["lora_dropout"],
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=config["seed"],
        )

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if config.get("load_in_4bit", True):
        model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=config["lora_r"],
        lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"],
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=config.get("target_modules"),
    )
    return get_peft_model(model, lora_config)


def log_trainable_parameters(model: Any) -> tuple[int, int]:
    """Log how few parameters LoRA actually trains, and return the counts."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    percentage = 100 * trainable / total if total else 0.0
    logger.info(
        "Trainable parameters: %s of %s (%.4f%%).",
        f"{trainable:,}",
        f"{total:,}",
        percentage,
    )
    return trainable, total


def save_adapter(model: Any, tokenizer: Any, output_dir: Path | str) -> Path:
    """Save the LoRA adapter and tokenizer to ``output_dir``."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output))
    tokenizer.save_pretrained(str(output))
    logger.info("Saved adapter and tokenizer to %s.", output)
    return output
