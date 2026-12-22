# Pre-spec draft: Task 1, format-matched control for Qwen2.5-1.5B-Instruct

Created 2026-12-03. **Status: DRAFT, not frozen.** Section structure copied from `neurips/camera_ready_design.md`.
Only three things have been run, all disclosed in Sec. 3:

1. the sanity reproduction of the saved Qwen copying baseline (no ablation);
2. the unablated baseline on the new task;
3. one smoke run of the script. It ablated 2 heads that are not candidate heads, on 4 examples, and wrote to a temp folder outside the repo.
   Its numbers were not inspected or reported. It only checked that the code runs end to end.

No candidate head has been ablated on this task. No specificity statistic has been computed or looked at.

Key facts: the task has **92 examples**, below the aim of 100, from an uneven pool (Sec. 3, Limitations). Zero-ablation candidates are
primary and mean-ablation candidates secondary, following the GPT-2 version (C2). The full run is estimated at **13.5–14 hours on this Mac**
(measured, Sec. 3, Runtime).
The sections "Prediction" and "What result would change our conclusion" are left for Nick.

## 0. Decisions

| # | Decision | Status |
|---|---|---|
| 1 | Pool: nine familiar orderings (Sec. 3). Months and month abbreviations wrap from December to January. No descending orderings | Decided (Nick, 2026-12-03) |
| 2 | Size: **92 examples, short of the aim of at least 100**, from an uneven pool: letters are 38 of 92, and months and month abbreviations are the same 12 windows in two spellings. Every approved ordering is used in full, with no padding | Decided (Nick); whether 92 is enough is **OPEN for Julia** |
| 3 | "Far off" rule for the unablated baseline: more than 10 pp exact match or 0.5 nats below copying (99.0%, −0.38 nats) | Decided (Nick). Result: not far off, so no pool adjustment was made |
| 4 | Sanity tolerance: abort above 1e-4 (`SANITY_TOL`, imported from `run_camera_ready_robustness.py`), with no flag range, matching the camera-ready scripts | Decided (Nick, 2026-12-04; replaces the 2026-12-03 rule of abort above 1e-3, flag above 1e-4) |
| 5 | Primary vs secondary: zero candidates under zero ablation primary, mean candidates under mean ablation secondary, following the GPT-2 version (C2) | Decided (Nick, 2026-12-04) |
| 6 | Machine for the full run: measured estimate 13.5–14 h on this Mac (8 GB RAM); likely about 1 h with 16 GB or more (extrapolated, Sec. 3, Runtime) | **OPEN** |
| 7 | Whether and where the result enters the paper (App. C, Qwen) | **OPEN for Julia** |

## 1. Invariants (must hold at the end)

1. Nothing in `neurips/experiment_results/` is edited or overwritten. SHA-256 hashes of every file there are compared before and after.
2. The full run writes one new file, `neurips/experiment_results/qwen2.5-1.5b-instruct_sequence_control.json`. It is opened with mode `"x"`,
   and the script refuses to start if the file exists.
3. Existing generators are unchanged. The outputs of `get_induction_tasks`, `get_arithmetic_control_tasks`, `get_sequence_continuation_tasks`
   and `get_ioi_tasks` under both the GPT-2 and the Qwen tokenizer match their SHA-256 on `main` at `1f3667e`
   (pinned in `tests/test_qwen_sequence_control.py`).
4. The script starts with sanity checks that reproduce saved numbers and abort on mismatch (Sec. 3).
5. The result file carries its config: model, Hub revision, device, dtype, package versions, seeds, Git commit, timings.
6. The selection rule (top 5 on discovery), the control draws (1,000 random 5-head sets, seed 42) and the p-value (add-one Monte Carlo) are the
   existing ones. They are imported from `scripts/run_neurips_experiments.py`, `src/controls.py` and `scripts/run_camera_ready_robustness.py`
   (`contrast_vs_random`), not re-implemented.
7. The model is pinned to Hub commit `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` (`src/model_loader.py: PINNED_REVISIONS`) and runs on CPU in float32,
   as the saved Qwen run did.
8. `.venv/bin/python -m unittest discover -s tests` passes after every change.

## 2. Scientific framing

C2 (camera-ready) asked whether the candidates' larger effect on copying than on arithmetic comes from format, tokenization or baseline
differences. It did so with a control that has the copying template but cannot be solved by copying: `x1 x2 x3 x4 . x5 x6 x7` → ` x8` over a
familiar ordering. C2 ran on GPT-2 and DistilGPT2 only.

That control does not carry over to Qwen. Qwen's tokenizer splits a space-prefixed number (`" 8"` → `" "`, `"8"`), so the numerals family,
92 of GPT-2's 129 examples, yields nothing. Only 37 examples remain (letters 19, number words 13, months 5).
Task 1 builds a Qwen version with the same template and rules, using orderings that Qwen keeps as single tokens.

### Question

Proposed wording, to be checked against the brief: for Qwen2.5-1.5B-Instruct, is the selected heads' held-out effect on copying larger than
their effect on a format-matched task that cannot be solved by in-context copying, relative to random 5-head sets? This is asked for the
zero-selected heads under zero ablation and the mean-selected heads under mean ablation. The two sets contain the same five heads in a different order.

### Prediction

Prediction (Nick, written 2026-12-09, before the full run)
Ablating the copying heads will hurt the sequence control less than it hurts copying, by more than the ±10-point margin. Continuing a known sequence relies mostly on knowledge the model already has, while copying depends on looking back at the prompt.
Rough sizes (exact match): copying falls from 99.0% to about 60%; the sequence control falls from 91.3% to about 74%.
The copying heads will hurt the sequence control more than random heads do, including layer-matched random heads.

No prediction is made for log-prob.

(Committed 2026-12-16; written on 2026-12-09 and not changed since. No Qwen control results have been seen.)

## 3. Item specs

### Data

| Field | Spec |
|---|---|
| Generator | `get_qwen_sequence_continuation_tasks(tokenizer, n=None, seed=0)` in `src/dataset.py`, pool `_QWEN_ORDERED_SEQUENCES` |
| Template | `x1 x2 x3 x4 . x5 x6 x7` → ` x8`, eight consecutive items of one ordering (as `get_sequence_continuation_tasks`) |
| Filters, all required | the answer ` x8` is one token under the Qwen tokenizer; x8 is not among x1..x7; the example passes `is_valid_qa` (prefix stability). Items that are not single tokens: keep the longest single-token run of that ordering, never wrapped (as in the GPT-2 version) |
| Windows | every window of every ordering, tried once; months and month abbreviations also wrap (December → January) |
| Seed | `seed` shuffles the kept examples only (same seed, same examples in the same order; another seed, the same set). The run uses seed 0 and all 92 |
| Token length | sequence prompts: 87 have 8 tokens and 5 have 9; copying prompts: 155 have 8, 44 have 9 and 1 has 10 |

Examples per ordering (Qwen tokenizer at the pinned revision):

| Ordering | Items used | Examples |
|---|---|---|
| Capital letters | A–Z | 19 |
| Lowercase letters | a–z | 19 |
| Number words | one–twenty | 13 |
| Months (wrapping) | January–December | 12 |
| Month abbreviations (wrapping) | Jan–Dec | 12 |
| Roman numerals | I–XVI (XVII–XIX are multi-token; longest run kept) | 9 |
| Capitalized number words | One–Twelve (Thirteen–Nineteen are multi-token) | 5 |
| Ordinals | first–tenth (eleventh, twelfth are multi-token) | 3 |
| Days of the week | Monday–Sunday | **0**: 7 items cannot fill an 8-item window without repeating the first day as the answer |
| **Total** | | **92** |

Orderings checked and not used: Greek letters, NATO alphabet, planets and zodiac signs have multi-token items, which leave short runs.
Lowercase months and capitalized ordinals had multi-token items. Descending orderings were excluded by decision 1.

### Pilot disclosure (unablated only)

Before this draft, only the unablated exact match and gold log-prob were measured (`scripts/pilot_qwen_sequence_baseline.py`, CPU float32,
pinned revision). No head effect on this task was computed. The far-off rule (decision 3) was set before the pilot ran.

| Attempt | Pool | n | Exact match | Gold log-prob (nats) | Far off? |
|---|---|---|---|---|---|
| Copying (saved, reproduced) | 200 copying examples | 200 | 99.0% | −0.382 | reference |
| 0 (only attempt) | all 92 | 92 | 91.3% | −0.561 | no (bounds: ≥ 89.0%, ≥ −0.882) |

Since attempt 0 was not far off, no pool adjustment was tried. Per ordering:

| Ordering | n | Exact match | Log-prob |
|---|---|---|---|
| Capital letters | 19 | 100% | −0.27 |
| Lowercase letters | 19 | 94.7% | −0.40 |
| Number words | 13 | 76.9% | −0.77 |
| Month abbreviations | 12 | 91.7% | −0.63 |
| Months | 12 | 91.7% | −0.69 |
| Roman numerals | 9 | 100% | −0.83 |
| Capitalized number words | 5 | 60.0% | −0.86 |
| Ordinals | 3 | 100% | −0.39 |

Of the 92, 8 are missed. The two worst are the year-boundary windows (`… October November December` → ` January`, −4.1 nats;
`… Oct Nov Dec` → ` Jan`, −4.4 nats). The other six are in number words, either case, and one lowercase letter. All 92 are kept, with no
post-pilot filtering.

### Statistics

| Field | Spec |
|---|---|
| Targets (read, not recomputed) | saved per-head copying held-out Δ from `qwen2.5-1.5b-instruct_meanablation_results.json`: `rq2_candidate_vs_controls.per_head_delta_heldout` (zero) and `mean_ablation.rq2_candidate_vs_controls.per_head_delta_heldout` (mean) |
| Candidates | the saved top-5 on discovery. Zero: 8.3, 14.3, 18.8, 13.4, 2.3. Mean: 8.3, 13.4, 2.3, 14.3, 18.8. The script re-applies the selection rule to the saved discovery Δ and aborts unless it returns these |
| New measurements | one zero-ablation and one mean-ablation sweep over all 336 heads on the 92 sequence examples. Mean reference: copying discovery split, all non-padding positions (as in the saved mean run) |
| Primary statistic (decision 5) | S_seq = mean held-out copying Δ − mean sequence-control Δ for the zero candidates under zero ablation, against the same 1,000 random 5-head sets (seed 42). One-sided add-one Monte Carlo p |
| Secondary (decision 5) | the same contrast for the mean candidates under mean ablation |
| Also reported | the candidates' sequence-control Δ alone against random sets (does ablating them damage this task generally?); the saved arithmetic specificity p as reference (zero 0.004, mean 0.007); the baseline per ordering |
| Interpretation (as C2) | p ≥ 0.05: the copying-vs-arithmetic advantage is not specific relative to a format-matched task. p < 0.05: the effect is larger on in-context copying than on format-matched continuation, which is evidence of a task-dependent effect, not of an induction mechanism. Both are reported regardless |
| Confounds | The baseline is close but not identical (91.3% vs 99.0%; −0.56 vs −0.38 nats). The pool is uneven: letters are 38 of 92, and months and month abbreviations are the same 12 windows in two spellings. Both tasks share the "." token and short-list structure. Induction-like heads might still help predict sequence order. See also Limitations below |

### Limitations

1. **92 examples, not 100.** Every approved ordering is used in full. Reaching 100 would need orderings excluded by decision 1, such as descending orderings.
2. **Uneven pool.** Letters are 38 of 92 (19 capital, 19 lowercase), so letter sequences carry about 41% of the weight in the mean
   sequence-control Δ. Months and month abbreviations are the same 12 windows in two spellings, so the 24 month examples are not independent
   of each other. Number words in either case (18), Roman numerals (9) and ordinals (3) make up the rest.
3. **Weak December→January wrap examples.** Wrapping is allowed for months and their abbreviations. The two windows whose answer crosses
   the year boundary are Qwen's worst examples by far: `June July August September . October November December` → ` January` at −4.10 nats
   and `Jun Jul Aug Sep . Oct Nov Dec` → ` Jan` at −4.43 nats, both wrong under teacher-forced exact match. No other example falls below
   −2.5 nats. They are kept (no post-pilot filtering), but with their low baseline they can contribute a Δ unlike the rest, and Julia may
   prefer to drop them in the frozen version.
4. **Baseline gap.** 91.3% / −0.561 nats against copying's 99.0% / −0.382 nats: within the pre-set far-off rule, but not identical.
5. **Runtime.** About 13.5–14 hours on this Mac (measured, Runtime below). The single run is costly to repeat here.

### What result would change our conclusion

TODO (Nick)

### Sanity checks (abort on failure; run before any sweep)

Tolerance: abort above `SANITY_TOL` = 1e-4 (decision 4); there is no flag range.

1a. Copying baseline on the 200 examples (seed 0): exact match equals 0.990 exactly, and mean log-prob is within 1e-4 of −0.381766.
   Measured during the pilot and the smoke run: 0.990 and |dev| = 2.8e-8. Both ran under the earlier 1e-3 rule; 2.8e-8 also passes 1e-4.
1b. Re-applying top 5 to the saved discovery Δ returns the saved zero and mean candidates.
1c. (full run only) The held-out copying Δ of the 5 zero candidates (zero ablation) and of the 5 mean candidates (mean ablation) match the
   saved per-head held-out Δ within 1e-4. The smoke run skips 1c, because it ablates no candidate head.

### Smoke run

`scripts/run_qwen_sequence_control.py --smoke --output <temp folder outside the repo>` ran once, on 2026-12-03, on this branch.
It ablated heads (0, 0) and (27, 11), neither a candidate, on the first 4 sequence examples, under zero and mean ablation. Every other head's
sequence Δ was a 0.0 placeholder, so its statistics are meaningless and were not inspected. Result: **passed**, exit code 0. Sanity 1a: |dev| = 2.8e-8. Sanity 1b passed. Every block of the output file was written, with Δ for all 336 heads (334 of them placeholders). Wall clock was 1,162 s.

### Runtime (measured on this machine)

Measured by the smoke run on this machine (Apple M3, **8 GB RAM**, CPU, float32, pinned revision). The float32 model (about 6 GB) does not fit
in RAM alongside the OS, so every forward pass swaps. One pass costs about the same whatever the batch size:

| Measurement | Seconds |
|---|---|
| Unablated pass, all 92 sequence examples (3 timed passes) | 70.2, 63.8, 70.9 (median 70.2) |
| Ablated passes, 4 examples (6 passes in the smoke sweep: 2 heads × zero and mean, plus 2 baselines) | 420 total, about 70 each |
| Model load + sanity 1a (2 passes on 200 copying examples) + discovery means (1 pass) | 355 |

Forward passes in a full run: 676 on the 92 sequence examples (2 for the baseline, plus 2 × (1 + 336) for the zero and mean sweeps).
Sanity 1c adds 12 passes on 100 copying examples, and sanity 1a plus the means add 3.

**Estimate for the full run on this Mac: about 13.5–14 hours.** That is 676 × 70 s ≈ 47,400 s (13.2 h) for the sequence passes, plus about 6 min for load and
sanity 1a, plus about 15–20 min for sanity 1c.

On a machine with 16 GB or more, where the model stays in RAM, it should be far shorter. This is an extrapolation, not measured: the saved Qwen pipeline,
about 2,700 passes, took 3.3 CPU-hours (README), about 4.4 s per pass, which would put this run near 1 hour. Decision 6.

### Models / output

Qwen2.5-1.5B-Instruct only. `scripts/run_qwen_sequence_control.py` (no arguments) →
`neurips/experiment_results/qwen2.5-1.5b-instruct_sequence_control.json` (mode `"x"`). **Not run.**

## 4. Paper placement (open)

If the run happens, the natural home is App. C (Qwen) next to the existing C2 rows for GPT-2 and DistilGPT2, with one sentence in §4.3.
The camera-ready design said Qwen was excluded from C1/C2 on cost; that sentence would change. Decision 7.

## 5. Verification protocol

1. `.venv/bin/python -m unittest discover -s tests`: all pass.
2. SHA-256 of every file in `neurips/experiment_results/` identical before and after the run, apart from the one new file.
3. Sanity checks 1a–1c pass (the run stops otherwise); their deviations are recorded in the result file's `config.sanity`.
4. The new file's `config` records the pinned revision, device `cpu`, dtype `float32`, the Git commit and the timings.

## 6. Execution checklist

- [x] Pinned revision; sanity reproduction of the saved copying baseline (0.990, |dev| = 2.8e-8)
- [x] Generator `get_qwen_sequence_continuation_tasks` + tests (existing generators pinned by SHA-256)
- [x] Unablated pilot (one attempt, not far off)
- [x] Script `scripts/run_qwen_sequence_control.py` + tests; smoke run to a temp folder
- [x] Sanity tolerance set to `SANITY_TOL` = 1e-4; zero primary, mean secondary (decisions 4, 5)
- [ ] Julia: decisions 2, 6, 7. Nick: Prediction, What result would change our conclusion
- [ ] Freeze this pre-spec (commit), then run the script once

## Amendment 1 (2026-12-19, Nick)
Written after the prediction was committed (2026-12-16, 84fee41), and after seeing the headline result of Juli's secondary J4 run (Qwen copying heads specific against her sequence task, S = 0.234, p = 0.001), but before any run of this pre-spec. It only defines terms the prediction already used and changes no predicted value.
1. "±10-point margin": the sequence control's drop counts as "about the same" as copying's if the two drops in exact-match accuracy (percentage points, unablated minus ablated, top-5 heads under zero ablation) differ by at most 10 points; "less" if the sequence drop is smaller by more than 10 points; "more" if it is larger by more than 10 points.
2. Layer-matched controls: add 1,000 layer-matched random 5-head draws (seed 42, same procedure as the paper's layer-matched control) alongside the existing 1,000 random draws, so prediction 3 is tested against both.
3. Output: revision/experiment_results/qwen2.5-1.5b-instruct_sequence_control_task1.json, opened with mode "x". neurips/experiment_results/ is not touched.
4. Juli runs it on her machine.

Amendment 1a (2026-12-19, Nick): the layer-matched seed is 43, matching the paper's procedure (scripts/run_neurips_experiments.py:114); '42' in Amendment 1 was an error. Written before any run.

## Amendment 1b (2026-12-22, Nick)
Amendments 1 and 1a were written after Juli's run of this pre-spec (commit 972ef2f, 2026-12-19 02:42 UTC), not before it. They were committed later the same day, at 18:09 UTC (78ea2b6) and 18:14 UTC (53a8e6b). I did not know about that run when I wrote them. The commit was already in my local clone (fetched at 17:57 UTC that day), but I had not looked at it. So "before any run of this pre-spec" (Amendment 1) and "Written before any run" (Amendment 1a) are wrong. The ±10-point margin (Amendment 1, item 1) and the layer-matched draws (Amendment 1, item 2, with the seed from Amendment 1a) therefore count as post hoc. The earlier text is left unchanged.
