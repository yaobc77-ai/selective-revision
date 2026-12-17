# Section 6 and Table 8

The adapter experiment uses four old rules and three training seeds. A local notice states one changed clause. The separate base-model benchmark gives the complete rule on different questions.

## CPU checks

From this directory with Python 3.10 or later, run the following standard-library checks.

~~~sh
python -B notice/check.py
python -B full_rule_base/check.py
~~~

The first script reconstructs 350 generation prompts and 165 scoring prompts from the 23 selected synthetic graphs in the release and checks every prompt against its original SHA-256. It uses the saved final answers and first-token logits in `notice/results`. It recomputes which nine adapters passed the restatement screen, the registered comparison, the matched readout comparison, and the 28 truncated responses among 31 distinguishing local notices for the untuned model. Table 8A counts every attempted answer from eligible adapters on the registered questions. The ANY/ALL validity gate failed. Table 8B retains the 301 of 310 adapter–question pairs on which both readouts answered the restatement correctly. Of these, 110 require changes, 71 are boundaries and 120 are ordinary items.

The second script checks the separate untuned benchmark with the full rule. Its R0 is ordinary generation with thinking disabled. The first-token readout in Table 8 instead compares two logits. Details and GPU commands are in [full_rule_base](full_rule_base/README.md).

## Reconstructing the local-notice experiment

Use the [old-rule training instructions](old_rule_training/README.md) first. They cover data generation, downloading the pinned Qwen revision and building the twelve checkpoints under `old_rule_training/runs`. Both stages require a compatible Linux GPU environment with PyTorch, CUDA, Transformers, PEFT, Accelerate, NumPy and FlashAttention 2. The original readout used PyTorch 2.8.0+cu128 on an H200 NVL. The complete software environment was not retained.

From the present directory, after training, run the following commands with a fresh output folder.

~~~sh
cd notice
python -B -m meta_reasoning.suspension.revision_notice_only_v1.no_main_run --packet . --out trial
python -B -m meta_reasoning.suspension.revision_notice_only_v1.no_main_analysis --plan meta_reasoning/suspension/revision_notice_only_v1/design.json --run trial --out trial/analysis.json
python -B check.py --run trial
~~~

The local runner retains the original first-token comparison, greedy batched generation, 3,072-token cap, ordering, time checks, and eligibility gates. It reads local training receipts and flags differences in the saved weights. The release replaces site-specific packet and scheduling code and omits four early checkpoints outside Table 8. Base-model local notices run with the adapter reset to its zero-effect state. Different hardware or timing can change outputs or yield an incomplete run. The portable GPU paths have not been rerun.

## Intermediate-judgment audit

The archived 24-text check uses the extractor and independent reader judgments in `notice/results/steps.json`. Among intermediate nodes, 62 of 63 extracted judgments agreed with the reader, whose 84 judgments included 22 the extractor missed. The reader was another model. Its precise version and raw reasoning texts are excluded from this release. For a new run, use fresh independent judgments, never the archived labels.

~~~sh
# From notice/
python -B -m meta_reasoning.suspension.revision_notice_only_v1.no_main_step_check sample trial --out sample
# Follow meta_reasoning/suspension/revision_notice_only_v1/reader_instructions.md
python -B -m meta_reasoning.suspension.revision_notice_only_v1.no_main_step_check report trial --reader sample/reader.json --reader-kind model_agent --out audit
~~~
