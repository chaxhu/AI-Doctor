# Fine-tuning scripts

Reproductions of the project's two research objectives. **You do not need to run
these to use the application** — the app calls a hosted multi-modal model on
Groq. These exist to reproduce the research.

| Script | Objective | Base model | Dataset |
|---|---|---|---|
| `finetune_text_cot.py` | 1 — chain-of-thought clinical reasoning | DeepSeek-R1-Distill-Llama-8B | `FreedomIntelligence/medical-o1-reasoning-SFT` |
| `finetune_vision.py` | 2 — medical image understanding | Llama-3.2-11B-Vision-Instruct | `unsloth/Radiology_mini`, `FreedomIntelligence/Med-MAT` |
| `utils.py` | — | Shared loading, LoRA and config helpers | — |

## Requirements

An NVIDIA GPU with **≥ 16 GB VRAM**.

```bash
pip install -r requirements-train.txt
pip install "unsloth[cu121-torch240] @ git+https://github.com/unslothai/unsloth.git"
```

Both scripts fall back to `transformers` + `peft` when unsloth is unavailable.
The vision script strongly prefers unsloth for its `UnslothVisionDataCollator`.

## Running

```bash
# Smoke test first - 100 rows, 5 steps, a couple of minutes.
python training/finetune_text_cot.py --num-samples 100 --max-steps 5 \
    --output-dir outputs/smoke

# Full runs.
python training/finetune_text_cot.py --config training/configs/text_cot.yaml
python training/finetune_vision.py  --config training/configs/vision_radiology.yaml
python training/finetune_vision.py  --config training/configs/vision_dermatology.yaml

python training/finetune_text_cot.py --help    # every flag
```

## Configuration

Three sources, later wins: the `DEFAULTS` dict in each script → `--config
file.yaml` → explicit CLI flags. So this overrides just the two values:

```bash
python training/finetune_text_cot.py --config training/configs/text_cot.yaml \
    --lora-r 64 --learning-rate 1e-4
```

Adapters are written to `--output-dir` (`outputs/` is gitignored).

Full write-up, including hyper-parameters and the reported loss curve:
[`../docs/training.md`](../docs/training.md).
