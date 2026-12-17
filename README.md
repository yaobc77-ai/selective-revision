# Which Answers Should Change? Testing Selective Revision after Fine-Tuning

Code and replication materials for the CS599 final report by Bochuan Yao. The study tests whether a model changes the required answers while preserving decisions outside the scope of a rule update.

## Reproduce the reported numbers

Download the ZIP or clone this directory. Extract the outer ZIP once and leave `analysis/evidence/main_study.zip` compressed. From the directory containing this README, use Python 3.10 or later with assertions enabled.

```sh
python -X utf8 -B analysis/verify_all.py
```

The nine offline checks read the archived records and recompute the reported comparisons, including the graph-level paired bootstrap. The checks use the standard library. They require no GPU, model download, network access or private data. A successful run ends with `PASS: 9 portable checks.` and a note about the optional source-file comparisons. See [analysis](analysis/README.md) for the data behind each table.

## Locate the implementation

| Report | Directory | What to reproduce |
| --- | --- | --- |
| Sections 2–4 and 7, Tables 1–6 | [Main experiment](main/README.md) | Synthetic graphs, matched training inputs, 36 adapters, local and full prompts, approval wording, predictions and scoring |
| Section 5, Table 7 | [Two notices](two_notices/README.md) | Eight blocks, two old rules and two training branches per rule, paired evaluation and the registered block criterion |
| Section 6, Table 8 | [Readouts](readout/README.md) | Old-rule adapters, first-token scores, thinking-first responses, screening and the untuned comparison |
| Sections 3–7 | [Analysis](analysis/README.md) | Archived scores and diagnostics, exact denominators, invalid responses, uncertainty and decision criteria |

Run each study from its own directory as described there. The studies keep separate versions of their original Python modules. Use separate processes and avoid adding multiple study roots to the same Python path.

## Inputs, weights and replay

All study inputs are synthetic. The repository contains the prompts, data-generation code, configuration and seeds or compact input records needed for each study. No external training corpus is needed. Use the study READMEs to rebuild the larger files. To check the main materials without loading a model, run the following commands from this directory.

```sh
cd main
python -X utf8 -B reproduce.py check
```

For a model rerun, obtain [Qwen3.8-27B at the recorded revision](https://huggingface.co/Qwen/Qwen3.8-27B/tree/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0) using the Hugging Face CLI in the intended GPU environment.

```sh
hf download Qwen/Qwen3.8-27B --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
```

Model weights, checkpoints and cluster infrastructure are excluded. Each study documents its dependencies, model setup, entry points and checks. GPU libraries, hardware and sampling may affect a fresh run. The portable drivers adapt the experimental code for local paths. Their GPU paths have not been rerun for this release. Use the supplied predictions and summaries to verify the published numbers. The recorded second-reader judgments are retained for auditing, with no claim that a new reader would duplicate them.

## Interpretation

The primary model-level criterion requires at least 95% correct in every test condition. The main symbolic evaluation has 64 graphs per condition and the approval subset has 20. Joint accuracy on a graph and the paired intervals are descriptive analyses. The two-notice study has its own block-level criterion, and the separate readout study has its own eligibility checks. These studies should not be pooled.
