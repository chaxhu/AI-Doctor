# Datasets

The three datasets below are the ones used in the project, as recorded in the
final presentation (`docs/assets/final-project-presentation.pdf`, slide 15).

## 1. Text modality — medical chain-of-thought

**[`FreedomIntelligence/medical-o1-reasoning-SFT`](https://huggingface.co/datasets/FreedomIntelligence/medical-o1-reasoning-SFT)**

| | |
|---|---|
| Subset used | `en` |
| Split | `train` |
| Rows | ~25,400 |
| Used by | `training/finetune_text_cot.py` (Objective 1) |

| Column | Type | Description |
|---|---|---|
| `Question` | string | A clinical vignette or exam-style question (23–3,750 chars). |
| `Complex_CoT` | string | Expert step-by-step reasoning (560–5,540 chars). |
| `Response` | string | The final clinical answer (2–4,910 chars). |

This is the dataset that makes the system's reasoning inspectable. Each row is
rendered into a prompt that places `Complex_CoT` inside `<think>` tags before
`Response`, so the model learns to reason *then* answer rather than pattern-match
straight to a conclusion.

```python
# What a formatted training example looks like:
### Question:
A 61-year-old woman with a long history of involuntary urine loss...

### Response:
<think>
Okay, let's think about this step by step. There's a 61-year-old...
</think>
Cystometry in this case of stress urinary incontinence would most likely reveal...
```

## 2. Vision modality — radiology

**[`unsloth/Radiology_mini`](https://huggingface.co/datasets/unsloth/Radiology_mini)**
— a compact subset of [ROCOv2](https://huggingface.co/datasets/eltorio/ROCOv2-radiology).

| | |
|---|---|
| Split | `train` |
| Used by | `training/finetune_vision.py --domain radiology` (Objective 2) |

| Column | Type | Description |
|---|---|---|
| `image` | image | The radiological image (X-ray, CT, MRI, echocardiogram, fluoroscopy). |
| `image_id` | string | ROCOv2 identifier, e.g. `ROCOv2_2023_train_040679`. |
| `caption` | string | The expert-written finding (103–196 chars typical). |
| `cui` | sequence | UMLS Concept Unique Identifiers, e.g. `["C0040405"]` (CT). |

Sample captions:

> *Contrast-enhanced CT image showing massive thrombosis of the right and left pulmonary artery…*
> *Coronal view of a computed tomography scan of the abdomen showing widespread vascular calcification…*

## 3. Vision modality — dermatology and multi-domain

**[`FreedomIntelligence/Med-MAT`](https://huggingface.co/datasets/FreedomIntelligence/Med-MAT)**

| | |
|---|---|
| Split | `train` |
| Used by | `training/finetune_vision.py --domain dermatology` (Objective 2) |

A medical multi-modal alignment dataset spanning several imaging modalities and
anatomical regions, used here for the skin-lesion portion of the vision
fine-tune.

> **Note:** Med-MAT ships several configurations, and the exact column names vary
> by configuration. `finetune_vision.py` validates the columns up front and tells
> you what it found, so point it at the right ones with `--image-column` /
> `--caption-column` if the defaults do not match:
>
> ```bash
> python training/finetune_vision.py --domain dermatology \
>     --dataset-config <config> --image-column <col> --caption-column <col>
> ```

## Licensing and clinical use

Each dataset carries its own licence on its Hugging Face page — check them before
any redistribution or commercial use. None of them constitutes clinical
validation: models trained on this data are suitable for research, education and
triage-support demonstrations, not for diagnosis. See the safety notes in
[`architecture.md`](architecture.md#safety-posture).

## Downloading

```bash
pip install datasets

python -c "
from datasets import load_dataset
d = load_dataset('FreedomIntelligence/medical-o1-reasoning-SFT', 'en', split='train[:100]')
print(d)
print(d[0]['Question'][:200])
"
```

Both training scripts accept `--num-samples N` to pull only the first N rows,
which is the fastest way to verify the pipeline before committing to a full run.
