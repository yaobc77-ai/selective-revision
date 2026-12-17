# Section 6 · Untuned base with the full rule

This comparison covers 16 synthetic records × 4 rules × 4 question types. Each of the 256 user prompts appears under both standard modes with the same sampling seed. R0 here means **generation with thinking disabled**, distinct from the first-token classifier used in the old-rule study. R2 enables thinking. Its template adds a default system instruction. These modes differ in both input formatting and generation behavior.

## Read the archived scores

From this directory, use Python 3.10+ without third-party packages.

~~~sh
python -B check.py
python -B -m unittest discover -s deployment -p test_answer_parser.py
~~~

The check joins the compact prediction table to the original questions by ID, verifies the prompt hashes, targets and seeds, and checks complete paired coverage. It reproduces 97/256 (37.9%) and 254/256 (99.2%). Only a strict lowercase Boolean after a valid stop is scored. Invalid answers remain in the denominator.

## Recompute generations on an authorized machine

All inputs are included. The request file contains the exact synthetic prompts, targets, per-case seeds and a historical score used for a diagnostic only. The tokenization receipts retain hashes and lengths. Weights and free-text generations are excluded.

Use Linux with one visible 80 GB-class A100 or H200. Match the pinned Python packages in [protocol.json](protocol.json) under runtime_versions, with CUDA 12.8, a compatible driver, Accelerate and the Hugging Face Hub CLI. Pre-cache the [pinned Qwen snapshot](https://huggingface.co/Qwen/Qwen3.8-27B/tree/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0) in the same environment that will run generation.

~~~sh
hf download Qwen/Qwen3.8-27B --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
python -B deployment/worker.py --out paired_results --seconds 43200
python -B check.py paired_results/generation.jsonl
~~~

Use a new output directory and a time limit within the available allocation. The runner checks first-token parity and a transient zero-LoRA control, removes it, then samples from the untuned model. The first 16 pairs estimate whether time remains for the rest. An incomplete panel fails verification. GPU kernels and sampling may affect reruns.

## Provenance

The completed run's manifest SHA-256 was 03dbdf7f912b137e81ba7eb0f107a47ef78a6b0f3f79ab7733216697f240669c. The release uses that packet's prompt rendering, model loader, numerical checks, generation and answer parser. This portable entry replaces the original scheduler, site accounting and execution manifest with local paths, a time limit and the supplied input checks. The model module includes only the loading and auditing components. The new check.py also accepts the original generation file. All 512 original continuations were reparsed and matched the supplied scores. The portable GPU entry has not been rerun.
