# Two notices, one clause per update

This folder reproduces Section 5, Table 7 and the constant-answer counts in Section 7.3. Run commands **from this folder** in a fresh Python process. The other studies use separate snapshots of shared modules.

## Rebuild and score the synthetic data on CPU

Use Python 3.10+ and its standard library. No dataset download, network connection, GPU or model is needed. Use fresh output directories. The generator deterministically writes 213,504 presentations, so allow a few GB of scratch space.

```sh
python -B -m unittest discover -s meta_reasoning/suspension/acl_scope_v2 -t .
python -B -m meta_reasoning.suspension.acl_scope_v2.materials --seeds seeds.json --out work/data
python -B -m meta_reasoning.suspension.acl_scope_v2.audit --input work/data --out work/audit.json
python -B report.py --data work/data --out work/replay
```

The generator constructs graphs, withdrawals, two clause updates, labels and question swaps. The audit independently parses prompts and checks truth values and separation of training and test graphs. Each old rule uses a common 160-step checkpoint, followed by 440 steps per branch. In each branch, 768 training slots use local notices, 768 use full rules and 224 use other prompts. The number of distinguishing slots changes from 0 to 512 locally and from 704 to 192 under full rules.

The compact file `decisions.json` holds all 146,944 recorded, parsed decisions in source order. Each character represents false (0), true (1) or an invalid reply (?). The export was matched by ID and prompt hash against the original run. `input_hashes.json` binds the ordered source files and their blinded runtime projections. The replay checks the input hashes before reconstructing the fields needed for scoring. Invalid replies count as errors. The compact file supports scoring only, without the original free text, token IDs or timing data. The replay's prediction-file hashes therefore differ from raw-worker hashes.

Compare `work/replay/blocks.csv` and `summary.json` to the console output. History 0100 is ALL/ALL and 1000 is ANY/ANY. D must beat U under both old rules within a seed block, with ties counting as failures. The archived scores are 3/512 and 7/512 local graph successes for U and D, 1/512 and 9/512 full-rule successes, and 0/8 block wins. The post hoc D training check gives 439/512 identical replies and 503/1,024 correct answers. The test and interval use the locked analysis in `meta_reasoning/suspension/acl_scope_v2/analysis.py`. Leave the optional human-review flag off as in the original study.

## Optional training and evaluation on the original platform

The GPU implementation targets Linux with an authorized BU SCC Grid Engine allocation. It retains scheduler, ownership, software, GPU, numerical and time checks. The worker cannot run from a login node or an ordinary laptop. The original scheduler-specific submission controller and account paths are omitted. This release contains no submission command. The new `run.py` prepares blinded files and invokes the original worker inside an allocation. The identity check in the shared training module uses the current Unix account and your authorized project in `SCC_PROJECT`.

Use the model and tokenizer revision in `backend.json`. In the intended environment, install the packages listed in `requirements-gpu.txt`, using the matching CUDA 12.8 PyTorch wheel and compatible extension builds. With the Hugging Face CLI and network access on a staging machine, populate a standard Hugging Face cache. Keep its symlinks and blob names intact. If access is restricted, obtain authorization from the model provider.

```sh
export HF_HOME="$HOME/.cache/huggingface"
hf download Qwen/Qwen3.8-27B --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
python -B run.py prepare work/data work/audit.json work/packet
```

Preparation compares the official tokenizer with archived per-file token and label-mask hashes in `local_tokens/`. It checks the pinned weight shards without loading a model. The scored test targets stay outside the worker input. For each key of `protocol.json` under `jobs`, invoke the following once in its own authorized allocation, retaining the offline variables above and setting `SCC_PROJECT` to the project that owns the job. The original worker checks for eight CPU slots, one assigned A100 or H200 with at least 80 GB and a 12-hour limit. Example for the first pair only:

```sh
python -B run.py pair work/packet 01/0100
```

Run all sixteen matched pairs to obtain a complete matrix. Each pair restores the adapter, optimizer and RNG before each branch, in the recorded order. The output uses greedy true/false decoding with thinking off and up to 64 new tokens. Hardware and floating-point variation can change new predictions. To score new worker files instead of the compact decisions, use a fresh directory:

```sh
python -B report.py --data work/data --results work/packet/predictions --out work/new_analysis
```

The frozen data generator, prompt renderer, independent audit, analysis and tests were checked against the study protocol. The worker and its backend come from the execution packet. The CPU replay and unit tests were checked for this distribution. No new GPU run was performed.

