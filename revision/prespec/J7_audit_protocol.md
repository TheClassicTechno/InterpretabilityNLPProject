# Protocol J7: how often is per-head ablation implemented at the wrong place?

Written 2026-12-17. No repository or tutorial covered by this audit has been opened for this purpose. The protocol is frozen when both coders sign the log at the end. After that, any change is an amendment with a date and a reason, made before the affected step runs.

## Question
Among published interpretability work that reports per-head ablation or patching effects in transformer language models and releases code, how many implementations intervene on a head after the output projection has mixed all heads (the naive placement), or are otherwise invalid?

Zero naive cases is a valid result. The paper would then present the one-line test as a safeguard, not as evidence of a widespread error.

## Roles
- **Coder 1:** Juli. **Coder 2:** Nick.
- Claude (assistant) runs the fixed search script and prepares blank sheets. It does not screen or code any case.
- Neither coder sees the other's sheet until both have finished. Disagreements are then adjudicated jointly and logged.

## Step 1: Sampling frame (fixed search; run once, archived)
- **Paper search.**
  - Service: Semantic Scholar Graph API `paper/search/bulk`.
  - Years: 2022–2026.
  - Venues: NeurIPS, ICML, ICLR, ACL, EMNLP, NAACL (including Findings), and the BlackboxNLP workshop.
  - Run one query per term, each matched against title and abstract:
    1. "attention head ablation"
    2. "ablating attention heads"
    3. "head ablation" transformer
    4. "activation patching"
    5. "path patching"
    6. "circuit discovery" language model
    7. "mean ablation" attention
    8. "attention heads" causal intervention
  - Venue strings are matched against the `venue` and `publicationVenue` fields. The exact string list is saved in the script.
  - Archive the raw JSON responses with the date of the run.
  - The union, deduplicated by Semantic Scholar paperId, is the paper frame.
- **Tutorial frame.**
  - Covers the official documentation or tutorial sites of TransformerLens, nnsight and pyvene, as they stand on the run date.
  - Every tutorial or demo notebook whose title or text contains "ablat" or "patch" is included.
  - Save the list of URLs and the commit or version of each library.
- **Fixed in advance:** the search script and its outputs are committed before Step 2 starts.

## Step 2: Screening (title and abstract, then the paper)
A paper is **included** if all three hold:
- (a) It reports at least one effect of ablating, replacing or patching an individual attention head (or a set of individually named heads) in a transformer language model.
- (b) The effect supports a claim in the paper (a figure, table or stated finding).
- (c) The paper or its official page links a public code repository.

**Excluded:**
- papers that intervene only on whole layers, MLPs, neurons, SAE features or the residual stream;
- vision-only models;
- papers whose code link is dead on the screening date (recorded as "code unavailable" and counted separately).

**Screening rules:**
- Coder 1 screens every paper. Coder 2 independently screens a random 25% (seed 20261217).
- Screening agreement is reported.
- If the included set has more than 60 papers, code a random sample of 60 (seed 20261217). Report the sampling.

## Step 3: Coding (each coder independently)
For each included paper:
- Locate the code that produces the paper's main per-head result.
- Record:
  - the repository URL and commit hash;
  - file and line;
  - the library used;
  - the model family;
  - the code category below, with the verbatim line(s) that justify it.

Code categories:
- **C (correct):** the intervention acts on the head's own term before W_O mixes heads. Examples:
  - TransformerLens `hook_z`, `hook_v` or `hook_pattern` (per head) or `hook_result`;
  - a slice of the input to the output projection (`c_proj` / `o_proj` / `out_proj` / `dense` pre-hook);
  - per-head value or attention-weight edits.
- **N (naive post-projection):** a head_dim-wide slice of the attention block output is zeroed or replaced after the output projection. Examples:
  - slicing `hook_attn_out`;
  - a forward hook on the attention module's output, or the projection's output, indexed by head.
- **O (other invalid):** the code runs but does not remove one head. Examples:
  - slicing `k_proj` / `v_proj` outputs in a grouped-query model, which removes a KV group shared by several query heads;
  - a Hugging Face `head_mask` passed to an attention implementation that ignores it (this is checked by running the J8 test, not assumed).
- **A (ambiguous):** cannot be determined from the code without running it. Write down why.
- **NA:** after inspection the code contains no per-head intervention (for example, a result computed only with a published tool whose location is documented as correct). Write down why.

**Tutorials** are coded the same way. They are reported separately from papers, because a tutorial is a template that others copy.

## Step 4: Agreement and adjudication
- Report Cohen's kappa between the two coders over C / N / O / A, with NA cases included and with them excluded.
- Report the raw percent agreement.
- Adjudicate each disagreement jointly. Log both original codes, the final code and a one-line reason.

## Step 5: Reporting
- **Counts:** per category, for papers and tutorials separately, with Clopper–Pearson 95% intervals.
- **Breakdown** by library and by year.
- **No naming.** No individual paper is called wrong in the paper unless we rerun its claim with the correct placement and the conclusion changes. The released sheet then replaces repository names with IDs for every case coded N or O.
- **Courtesy note.** We notify the authors of any N or O case before the paper is public.

## What would change the paper
- **N + O = 0:** the paper says the error was found in our code and was not found in the audited sample, gives the upper confidence bound, and presents the test as a safeguard.
- **N + O > 0:** the paper reports the rate and its interval, describes the patterns, and does not extrapolate beyond the sampling frame.

## Outputs
Under `revision/audit/` (sheets are never overwritten; one file per coder):
- `search_<date>.json` (raw API responses) and `frame_<date>.csv`;
- `screening_coder1.csv` and `screening_coder2.csv`;
- `coding_coder1.csv` and `coding_coder2.csv`;
- `adjudication.csv`;
- `summary.json` (counts, kappa, intervals, produced by a script).

## Amendment 1 (2026-12-18, before any search, screening or coding)
Roles change at Juli's request. Coding by an LLM agent is part of the method and must be described in the paper itself, not only in an AI disclosure statement.

**Roles:**
- **Coder 1: Claude**, an LLM agent (model ID `claude-opus-5-5`, run in Claude Code). It:
  - runs the search;
  - screens every paper;
  - codes every included case.
  For every code it records the repository URL, the commit hash, the file and line, and the verbatim line(s) that justify the code. Without these, the code does not count.
- **Coder 2: Nick**, independently and blind to Coder 1's codes. He:
  - screens a random 25% of the frame (seed 20261217);
  - codes every case Coder 1 marks N, O or A;
  - codes a random 30% (seed 20261217) of the cases Coder 1 marks C or NA.
  If time allows, he codes all cases. The number he coded is reported.
- **Adjudicator: Juli.** She resolves every disagreement and logs it.

**Agreement:**
- Cohen's kappa and raw agreement are reported on the double-coded set.
- They are reported separately for the cases selected because Coder 1 marked them N/O/A and for the random sample.
- The first set is not a random sample, so only the random sample estimates Coder 1's error rate on C/NA.

**Reported counts:** final (adjudicated) codes for double-coded cases, and Coder 1's codes for the rest, stated as such.

**Freezing:** the role lines below replace the earlier ones. Juli's earlier approval covered the two-human design, so she re-approves here.

## Sign-off log (freezes the protocol)
- Coder 1 (Claude, LLM agent) and adjudicator (Juli): approved by Juli 2026-12-18 (Amendment 1)
- Coder 2 (Nick): ______ date ______
