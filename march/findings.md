# What changed when we intervened on attention heads?

GPT-2 small recovered nearly the entire average IOI score gap when five
selected heads received clean activations. On Greater-Than, even an unrelated
donor recovered a large share. The strongest comparison for that task is
the advantage of using the correct donor over a different year.

## Paired restoration

Each task has 600 held-out pairs. We selected five heads per task on 200
separate discovery pairs. The intervals below are 95% paired bootstrap
intervals conditional on those selections. Each row uses the original
target and foil or year cutoff. The two columns have different units.

| Contrast | IOI, logit margin | Greater-Than, probability difference |
|---|---:|---:|
| Clean minus corrupted | 3.520 [3.378, 3.666] | 1.209 [1.169, 1.250] |
| Five-head recovery | 3.508 [3.372, 3.646] | 1.096 [1.058, 1.135] |
| Recovery / average gap | 99.7% [98.1, 101.2] | 90.7% [90.0, 91.3] |
| Layer-matched control recovery | 0.083 [0.077, 0.089] | 0.007 [0.007, 0.008] |
| Unrelated donor recovery | 0.143 [−0.036, 0.324] | 0.590 [0.546, 0.635] |
| Matched minus unrelated | 3.365 [3.164, 3.565] | 0.506 [0.454, 0.557] |
| Damage in reverse direction | 3.067 [2.944, 3.191] | 1.041 [1.002, 1.080] |

IOI selected 8.10, 8.6, 7.9, 9.9 and 7.3. Greater-Than selected 9.1,
7.10, 8.11, 6.9 and 5.1. All indices start at zero. The percentages refer
to a ratio of mean scores. They do not measure the percentage of prompts
answered correctly. A joint patch can override upstream changes at later
sites. These five heads need not be the complete circuit.

In Greater-Than, the strongest single MLP restoration was at block 10
(+0.707), followed by block 9 (+0.662). Clean probability difference was
0.838, mean cutoff sharpness was 0.058, and mean suffix mass was 0.999.
In the alternate corruption, restoration averaged +1.264 for lower replacement
years and −0.044 for higher years. A later cutoff can still put mass above
the original cutoff, which limits the usefulness of that score alone.

![Probability by year and cutoff diagnostics](runs/years.png)

## Did later heads repair a lesion?

**The primary IOI test did not establish repair of damage.** Zeroing 9.6
improved the margin by 0.496. With six published downstream backup heads
held at their intact outputs, it still improved by 0.136 [0.109, 0.164].
Allowing those heads to respond helped by 0.360 [0.332, 0.388], exceeding
the average response of 20 layer-matched sets by 0.342 [0.314, 0.369].
Replacing 9.6 with its mean also produced a positive downstream response
of 0.319 [0.296, 0.341]. The protocol required a loss with the later heads
frozen. That condition failed.

The exploratory three-head lesion of 9.6, 9.9 and 10.0 improved the score
by 0.194 when downstream heads were free. Holding 11.2 and 11.9 fixed
reduced the score by 0.558 relative to that free run. This is a different
intervention and should be replicated on a new split before drawing a
group-level conclusion.

Greater-Than had a large loss of 0.848 after zeroing 1.10. Allowing heads
5.0 and 5.6 to respond helped by 0.015 [−0.003, 0.033]. Their advantage
over matched controls was 0.011 [−0.007, 0.029]. Both intervals include zero.
The joint-zero interaction was positive at 0.016 [0.010, 0.021]. A joint
effect can be detectable even when evidence of a downstream response is weak.

## Scope

The site is the last token immediately before the output projection. The
GT task tests completion of a year within a century. The IOI sample uses
single-token names and a subset of the repository templates. The intervals
capture sampling variation within those prompt designs. The same names,
years and templates recur across groups. They do not estimate uncertainty
across all possible wordings, model checkpoints or research decisions.

The protocol is a local snapshot. No public registration or venue deadline
is implied. See [replication commands](README.md) and the [plan](../marchplan.txt)
for design choices and sources.

## Fitted replacements and directional swaps

Each constant minimized full-vocabulary KL on the fit split. We chose one
rate and checkpoint per site by averaging tuning losses over three seeds.
The table averages the three resulting estimates within each prompt before
computing uncertainty. Lower KL means closer to the intact distribution.

| Task and head | Zero KL | Mean KL | Learned KL | Learned minus mean, 95% interval |
|---|---:|---:|---:|---:|
| IOI 9.6 | 0.02547 | 0.01653 | 0.01490 | −0.00163 [−0.00209, −0.00117] |
| IOI 8.10 | 0.03670 | 0.02716 | 0.01810 | −0.00905 [−0.01082, −0.00735] |
| Greater-Than 9.6 | 0.00244 | 0.00118 | 0.00070 | −0.00047 [−0.00052, −0.00043] |
| Greater-Than 9.1 | 0.13622 | 0.11931 | 0.04536 | −0.07395 [−0.07880, −0.06918] |

The learned constants reduced divergence in all four comparisons. These
were two selected sites per task, with no guarantee of a global optimum.
The earlier Qwen letter-only objective and these full-vocabulary losses
measure different distributions.

| Task and head | Whole swap | Fitted direction | Complement | Shuffled signs | Alternate corruption, fitted direction |
|---|---:|---:|---:|---:|---:|
| IOI 9.6 | −0.202 | −0.053 | −0.164 | −0.012 | −0.104 |
| IOI 8.10 | 1.000 | 0.046 | 0.974 | 0.138 | 0.085 |
| Greater-Than 9.6 | −0.002 | −0.007 | 0.005 | 0.002 | −0.001 |
| Greater-Than 9.1 | 0.423 | 0.225 | 0.152 | 0.009 | 0.031 |

At 8.10 the IOI complement retained almost all the effect. On 9.1 the
Greater-Than direction outperformed the shuffled control under corruption
to 01, but its effect shrank under the alternate year. On the latter
condition the full swap recovered 0.274. These results leave open whether
the direction tracks a specific donor pattern or a more general comparison.

## Follow-up checks

Holding the final LayerNorm denominator at its clean value increased the
IOI response from 0.360 to 0.420 [0.390, 0.450]. The frozen lesion still
improved the score by 0.046 [0.018, 0.075]. This post hoc result preserves
the main interpretation.

On 100 unseen name pairs in two held-out templates the IOI recovery was
3.695 [3.382, 4.019] against a gap of 3.326. On 100 distinct combinations
with four new duration nouns the year recovery was 1.076 [0.992, 1.156]
against a gap of 1.211. Patching individual early heads at the start suffix
changed probability difference by +0.0053 (1.0), −0.0045 (3.4) and −0.000006
(5.1). These heads were selected by final-token performance.

The exploratory year response was +0.053 [0.007, 0.097] on the new nouns.
This result uses four nouns and held-out year contexts reused from the main
test. The first version of this check contained six repeated combinations.
We retained that output in audit/gt_before_dedup.json, removed duplicates
by group key and took the next eligible cases in manifest order. Only the
corrected run enters the summary. The 600 main cases were already unique.

## Qwen3 on the same IOI prompts

Both four-bit models passed token alignment on all cases. We used the same
32 pilot, 40 discovery and 100 held-out cases for both models. The intervention
sites were chosen separately from a restricted search in the final three
blocks. Scores below are logit margins, with 95% paired intervals.

| Model | Source → responder | Loss with responder frozen | Benefit of letting it respond | Clean source patch recovery |
|---|---|---:|---:|---:|
| 1.7B | 26.10 → 27.12 | 3.727 [3.112, 4.343] | 0.127 [0.096, 0.157] | 0.023 [0.000, 0.046] |
| 8B | 33.17 → 34.2 | 0.273 [0.132, 0.435] | 0.000 [−0.011, 0.012] | 0.290 [0.176, 0.424] |

The 1.7B response exceeded its same-layer control by 0.137 [0.106, 0.167].
It offset about 3.4% of the frozen loss. The 8B response was indistinguishable
from its control. Head selection, quantization and the different initial
losses limit comparisons across sizes. These results concern specific
pairs and prompts. Other heads may behave differently.

## Implication for a submission

The strongest question is how the answer changes with the intervention.
The five-head swaps restored large average score gaps on both tasks. A
helpful later response, a nonadditive joint effect and the reversal of
actual damage gave different answers. Keep the failed GPT-2 damage criterion
visible. A follow-up should freeze the 1.7B pair and the three-head IOI
lesion in advance and repeat both on previously unused data. Test more
than one control head on Qwen, and match initial damage before comparing
models. The earlier paper and the current venue rules still need a separate
overlap review before submission.
