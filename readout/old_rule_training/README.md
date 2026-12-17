# Old-rule adapters for the readout study

Section 6 evaluates twelve adapters. Four old rules share 320 state–query prompts and the same minibatches for a given seed. Rule IDs 0000, 0100, 1000 and 1100 denote ALL/ANY, ALL/ALL, ANY/ANY and ANY/ALL, respectively. Training only supervises the final Boolean token, with thinking disabled and no update in the prompt.

Run from this directory with Python 3.10 or later. To regenerate the synthetic families and check the exact training examples and schedules, use the standard library alone.

```sh
python -B -m meta_reasoning.suspension.rule_revision_composition_v3.materials --out materials.json
python -B train.py --materials materials.json
```

The generator uses seed 20261111 for 64 training, 16 calibration and 128 evaluation families. The 64 training families contribute five questions each. Omitting `--materials` rebuilds the same materials in memory. Only the `--out` flag on **train.py** requests GPU training.

## Rebuilding the weights

The archived run used PyTorch 2.8.0+cu128 on an NVIDIA H200 NVL. Use a Linux CUDA environment with BF16 support, FlashAttention 2, NumPy, Accelerate, PEFT, huggingface_hub and Transformers with Qwen3_5ForCausalLM and Qwen3_5TextConfig. The source loader targets the Transformers 5.13 conversion mapping. The archive does not pin every dependency. Cache the model and tokenizer in the same Hugging Face cache before running. This is a full dense model download. The loader verifies all 26 archived file digests and prompt lengths locally.

```sh
hf download Qwen/Qwen3.8-27B --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
python -B train.py --materials materials.json --out runs
```

Use a fresh output directory. Each seed (11, 23, 37) resets the LoRA parameters before each rule. Training uses 600 AdamW steps per adapter with four examples per step, a linear 20-step warmup to 1e-4, weight decay zero and gradient clipping at 1. The model is frozen in BF16. LoRA uses rank 16, alpha 32 and dropout zero.

The twelve terminal checkpoints are `runs/adapters/rule{rule}_seed{seed}.pt`. The manifest `runs/receipt.json` includes the file SHA-256 and tensor fingerprint for every completed adapter. Check for 12 entries and 7,200 optimizer steps before the readout evaluation. Different numerical environments may produce different weights. Each `matches_archived_weights` field compares a new tensor fingerprint to the original one.

## Provenance and limits

The original training bundle supplied the unchanged graph generator, prompt functions, model loader and LoRA backend in `meta_reasoning/`. The portable `train.py` extracts the training logic from the original plan builder and job runner. It omits site-specific scheduling, timing forecasts and a separate calibration/evaluation job. Only the training path of the shared loader is used. The model weights and large intermediate files are excluded.

The digest checks use canonical compact JSON with sorted keys and UTF-8 text. The original material file, training targets, prompts and minibatch schedules were checked against the archived plan. GPU execution of the portable wrapper has not been retested.
