# Selective revision on new graphs

Run these commands from the directory containing *reproduce.py*. This part of the project covers the 36 adapters in Sections 2–4 and 7.3. The training and evaluation code comes from the experiment bundle. A standalone driver replaces site-specific job orchestration and retains only the 36 reported configurations.

## Rebuild the synthetic data on CPU

Python 3.10+ suffices. No dataset, weights or network access are needed.

~~~sh
python -B reproduce.py list
python -B reproduce.py graphs --out graphs
python -B reproduce.py check
~~~

The graph export is optional. The check builds the graphs in memory. It uses the original random streams, the structure hashes excluded before sampling and two independent Boolean evaluators. It compares the 512 training and 64 test graphs against their archived hashes. For every adapter it then regenerates the entire material file, including prompt text, response targets, sampling order and evaluation queries, and checks its SHA-256 against the original deployment manifest. The model specification, seeds, exclusions and expected hashes are in *design.json*. No external training inputs are required.

The 24 paired runs cross two old rules (0100 is ALL/ALL, 1000 is ANY/ANY), two output orders (direct or group labels first), three seeds (42–44) and two curricula (noB, B). The six answer-first and six synthetic procurement runs use B. The internal name *cot* denotes supervised group labels in a fixed format. All 36 runs have thinking disabled.

## Train and evaluate a single adapter

This optional step requires a dedicated, authorized Linux CUDA environment with one visible BF16 GPU. The primary pairs used H200 NVL. The recorded package versions are in *requirements-gpu.txt*. Use the CUDA 12.8 PyTorch wheel and matching native extensions. Building the latter requires the appropriate CUDA toolkit and compiler. Install the dependencies in a fresh environment. Cache the [base model and tokenizer](https://huggingface.co/Qwen/Qwen3.8-27B/tree/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0) once before going offline.

~~~sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install packaging ninja wheel setuptools psutil
python -m pip install --no-build-isolation -r requirements-gpu.txt
hf download Qwen/Qwen3.8-27B --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
id=symbolic_0100_direct_B_seed42
python -B reproduce.py train --run "$id" --out "runs/$id" --hours 6
~~~

Choose a run ID from *list* and a new output directory for each adapter. This is an expensive operation. The time budget is a standalone run guard. The script performs token checks and discards three diagnostic optimizer steps after restoring the initialization. It then runs 600 updates of four examples and evaluates the final checkpoint with greedy decoding. The output includes *training.jsonl*, *eval.jsonl*, *metrics.json* and adapter checkpoints. Review *ordered_supervision_v1/backend.py* under *meta_reasoning/suspension/* for loss masking and generation, *prepare.py* for the schedule, *business.py* for the approval wording, and *contract.py* for parsing and scoring. Hardware and kernel changes may affect BF16 trajectories.

## Recompute endpoint scores

Choose one command. The first reads an existing main-study archive. Substitute the actual path to the archived file. The second reads new output directories after all 36 adapters have run.

~~~sh
python -B score.py --archive /path/to/main_study.zip > archived.csv
python -B score.py --runs runs > rerun.csv
~~~

The scorer re-parses every response. A run passes only if each of 16 conditions reaches 95% accuracy. Invalid answers count as errors. Each condition has 64 test graphs for the symbolic runs or the first 20 of those graphs for the procurement task. The separate small-graph panel enumerates 16 input assignments. Its answers do not enter that pass criterion.

The release checks covered all 36 material hashes and re-scoring of archived outputs. The standalone GPU driver was not run again for this release.
