# Recompute the report's numerical results

All inputs needed for the checks below are included here. Download the repository as a ZIP and extract it once, or clone it. Leave `evidence/main_study.zip` compressed. Run this command from the `analysis` directory with Python 3.10 or later and assertions enabled.

```bash
python -X utf8 -B verify_all.py
```

The nine checks use only the Python standard library. They read saved predictions, run the paired bootstrap and compare the recomputed results with the supplied tables. No model, GPU, network connection or additional dataset is needed. A failing assertion stops the run. Success ends with `PASS: 9 portable checks.` The final line also indicates whether the optional original-file checks ran.

## Where to find each result

| Report | Starting point | What the code checks |
|---|---|---|
| Sections 2–3, Tables 1–4 | `evidence/main_study.zip`, `evidence/verify.py`, `supplement/verify_r16_main.py` | The 36 main adapters, 86,400 training positions, question replacements, all test conditions, and the 20-graph approval subset. |
| Tables 2–4 | `supplement/verify_r12.py`, `verify_r13.py`, `verify_r14.py`, `verify_r15.py` | Matched answers, model thresholds, uncertainty over graphs and the frequency of answering true. See `r13_effects.csv`, `r13_pair_effects.csv` and `r13_true_rates.csv`. |
| Tables 5–6 | `supplement/verify_r15.py`, `verify_matched.py`, `verify_r16.py` | Candidate rule predictions, the two observed counterexamples and group-label filters. The 181 paired-model cases and 214 same-model cases come from separate filters on the same 384 observations. |
| Section 5, Table 7 | `evidence/two_notice_*.csv`, `supplement/verify_r12.py`, `verify_r15_secondary.py`, `verify_r16.py` | Joint scores from 32 endpoint summaries, strict wins across eight blocks, graph and target alignment, the training-question probe and the training counts by branch. |
| Section 6, Table 8 | `evidence/verify.py`, `supplement/verify_r15_secondary.py` | First-token scores, recorded generation outcomes, screening, matched denominators, unfinished answers, baseline scores and the recorded extraction audit. |
| Section 7 | `supplement/scope_72_to_36.csv`, `verify_r16_main.py`, `verify_r15.py` | Scope reduction after the first 14 completed runs, the six approval adapters, restatements and the two denominators for constant answers. |

The suffixes `r12` through `r16` identify when each check was introduced. The experiments and their decision criteria stay fixed across these checks.

## Data and scoring

The records are synthetic. The main archive includes training and test graph specifications, configuration, prompts keyed by SHA-256, ordered training rows, model responses and parsed fields. The scripts cross-check these against the compact prediction tables. The code for generating inputs and running the models is separate from these numerical checks.

- `0100` denotes ALL/ALL and `1000` ANY/ANY. The first clause applies within groups. The second applies across groups. A `cot` tag in the main study denotes explicitly requested group labels before the answer, with thinking disabled.
- In `graphs.csv` each bit string after the leading `b` follows four prompts in order (`B0` no notice, `N0` restatement, `N1` local update, `FNEW` full rule). Each has four questions in order (should-change, boundary, ordinary true, ordinary false). An `x` marks an invalid response and counts as incorrect. The 16 truth assignments in `small.csv` are a distinct test.
- The post hoc paired cluster bootstrap draws 64 graphs with replacement 10,000 times, keeping all model pairs and questions for each drawn graph. It uses seed 20261216. Its intervals describe variation over graphs with these trained models held fixed.
- The two-notice comparison uses archived per-endpoint scores plus the recorded training-question probe. The portable files retain evaluation identifiers, targets and hashes for the 4,096 local answers in the joint test. They do not include every raw generation from that study. The readout study retains logits, parsed generations, protocol fields and aggregate extraction checks. These scripts do not repeat the second model's judgments.

## Optional comparisons with original two-notice files

If the original two-notice input tree is available, supply the directory containing `01/0100/U_train.jsonl` and the corresponding evaluation and branch files through block 08. The following command adds three checks of original file hashes, training targets, distinguishing examples and evaluation graph identities.

```bash
python -X utf8 -B verify_all.py --two-notice-data /path/to/data
```

These extra checks require the original serialized files. A change of whitespace or line endings can invalidate a file hash. The default command uses the portable evidence and per-file hash summaries instead.
