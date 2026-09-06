# Fine-tuning

The served application calls a hosted multi-modal model on Groq. The scripts in
`training/` reproduce the two fine-tuning objectives from the project report and
are independent of the running app — you do not need to train anything to use
AI Doctor.

## Requirements

- An NVIDIA GPU with **≥ 16 GB VRAM** (the report's runs used a single T4/A100-class card).
- CUDA 12.x.

```bash
pip install -r requirements-train.txt

# unsloth gives 4-bit loading and roughly a 2x speed-up. Match your CUDA/torch build:
pip install "unsloth[cu121-torch240] @ git+https://github.com/unslothai/unsloth.git"
```

Both scripts fall back to plain `transformers` + `peft` if unsloth is absent, so
they remain runnable where unsloth's wheels are not available. The vision script
strongly prefers unsloth — it uses `UnslothVisionDataCollator` to batch
image-text pairs.

## Objective 1 — chain-of-thought text reasoning

| | |
|---|---|
| Base model | `unsloth/DeepSeek-R1-Distill-Llama-8B` |
| Dataset | `FreedomIntelligence/medical-o1-reasoning-SFT` (`en`, 25.4k rows) |
| Method | 4-bit QLoRA, rank 16, via TRL `SFTTrainer` |
| Context | 2,048 tokens |

```bash
# Quick smoke test — 100 rows, 5 steps.
python training/finetune_text_cot.py --num-samples 100 --max-steps 5 \
    --output-dir outputs/smoke

# The run from the report.
python training/finetune_text_cot.py --config training/configs/text_cot.yaml
```

Each row is rendered so the model learns to reason before answering:

```
### Question:
{Question}

### Response:
<think>
{Complex_CoT}
</think>
{Response}<eos>
```

The `<eos>` token is appended explicitly. Without it the model never learns to
stop and rambles past the end of its answer at inference time — a common and
confusing failure.

## Objective 2 — medical vision

| | |
|---|---|
| Base model | `unsloth/Llama-3.2-11B-Vision-Instruct` |
| Datasets | `unsloth/Radiology_mini`, `FreedomIntelligence/Med-MAT` |
| Method | 4-bit QLoRA over **both** the vision and language towers |
| Batch | 2 × 4 accumulation steps = effective batch 8 |
| LR | 2e-4, linear schedule, 5 warm-up steps |

The two domains are trained **separately** with identical hyper-parameters,
producing one adapter each:

```bash
python training/finetune_vision.py --domain radiology
python training/finetune_vision.py --domain dermatology
```

Each row becomes a single-turn chat exchange mirroring a real clinical Q&A:

```python
{"role": "user", "content": [
    {"type": "text",  "text": "You are an expert radiographer. Describe the findings..."},
    {"type": "image", "image": <PIL.Image>},
]}
{"role": "assistant", "content": [{"type": "text", "text": "<expert caption>"}]}
```

Those instruction strings are duplicated in `ai_doctor.prompts`
(`RADIOLOGY_PROMPT`, `DERMATOLOGY_PROMPT`) so the served model is cued exactly
the way it was trained.

## Configuration precedence

Every knob can come from three places. Later wins:

1. the `DEFAULTS` dict at the top of each script,
2. `--config path/to.yaml` (or `.json`),
3. an explicit command-line flag.

```bash
python training/finetune_text_cot.py \
    --config training/configs/text_cot.yaml \
    --lora-r 64 --learning-rate 1e-4    # these two override the file
```

Ready-made configs live in `training/configs/`:

| File | Objective |
|---|---|
| `text_cot.yaml` | Objective 1 — text CoT |
| `vision_radiology.yaml` | Objective 2a — radiology |
| `vision_dermatology.yaml` | Objective 2b — dermatology |

## Results from the report

Training loss on the text objective fell from ~1.9 to ~0.3 over 60 steps with no
instability spikes. The report notes qualitative gains in both reasoning depth
and answer clarity; formal held-out benchmarks were not run, and that limitation
is stated rather than papered over.

To track a run properly, pass `--report-to wandb` (or `tensorboard`).

## Using an adapter

The adapters are LoRA weights, not merged models:

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained("unsloth/DeepSeek-R1-Distill-Llama-8B")
model = PeftModel.from_pretrained(base, "outputs/text-cot-lora")
```

To serve one through the app rather than through Groq, implement the
`ChatClient` protocol (`complete_json(messages, *, model) -> dict`) around your
local model and pass it to `DiagnosticEngine(client=...)`. The engine depends on
that protocol, not on Groq — see [`architecture.md`](architecture.md).
