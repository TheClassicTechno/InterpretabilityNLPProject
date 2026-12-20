# Which head effects survive a change of task?

The earlier [GPT-2 IOI experiment](../results/naacl_ioi/gpt2_ioi_minimal_pair.json) already swapped activations from a minimally changed prompt. Compared with a different-example donor, four of the top five heads overlapped. The rank correlation was 0.79925, just below the stated 0.8 threshold. The overlap met its target. The joint prediction missed. A position-specific mean also appears in the [saved experiments](experiment_results/gpt2_position_mean_ablation.json).

## Engineering check

With PyTorch 2.8.0 and Transformers 4.57.3 on CPU, run
`HF_HUB_OFFLINE=1 python scripts/paired_patch_smoke.py LOCAL_SNAPSHOT_DIRECTORY`
and `python -m unittest discover -s tests -p test_paired_patch_smoke.py`.
The two prompts differ in one repeated name. Swap final-position query head index 0 in both directions immediately before the last attention output projection. For the all-head control, exchange every head there. Other residual contributions remain in place. A full attention swap need not exchange the final predictions.

| Model and snapshot | Original | Head 0 exchanged | All heads exchanged |
| --- | --- | --- | --- |
| GPT-2 607a30d | 2.820, −3.096 | 2.781, −3.051 | 3.260, −3.557 |
| Qwen2.5-1.5B-Instruct 989aa79 | 3.353, −7.521 | 3.464, −7.418 | 0.486, −5.925 |

Each pair gives the Mary logit minus the John logit for the John-subject and Mary-subject prompts. Both no-op and hook-removal checks reproduced the original logits exactly. This one-pair diagnostic tests wiring. It gives no estimate of generalization.

## Proposed study

Can a head that moves the intended answer also leave unrelated facts about the same entity intact? This separates a targeted effect from a broad disruption of the answer distribution.

1. Use [RAVEL](https://arxiv.org/abs/2402.17700) to measure transfer of one attribute and collateral changes to others. Split by entity before selecting heads. Include unseen templates. Keep [MMLU-Pro](https://arxiv.org/abs/2406.01574) as a separate reasoning transfer test. Counterbalance answer letters and compare permuted versions of each item. A letter change alone tests answer formatting. To test reasoning, independently verify edits that change the correct answer while keeping option order fixed.
2. Start with [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) in a fixed non-thinking mode and repeat on a second family if feasible. Implement and validate the architecture adapter first. Record exact model and tokenizer revisions, dtype, attention backend, prompt format and memory use. Check intact performance and report all exclusions. Score multi-token answers by teacher-forced sequence log probability.
3. Compare zero, position mean, matched resampling and a constant fitted on discovery data to minimize output divergence following [Li and Janson](https://arxiv.org/abs/2409.09951). Freeze it for evaluation. Measure both directions of matched swaps separately, with identical donors as no-ops and unrelated donors as negative controls. Report raw answer contrasts and distributional changes because [Zhang and Nanda](https://arxiv.org/abs/2309.16042) show that corruption and metric choice affect localization.
4. Screen candidate heads on discovery items only. Verify exact swaps on held-out items, layer-matched random heads and a random sample of heads that screening missed. Compare single and joint interventions on putative compensating heads chosen on discovery data. Measure downstream changes before interpreting weak effects as redundancy. [McGrath et al.](https://arxiv.org/abs/2307.15771) describe downstream compensation.
5. Predeclare the primary contrast as target-attribute transfer with matched versus unrelated donors. Report unrelated-attribute changes alongside it. Bootstrap paired differences by entity or original question, keep all templates together, and adjust confirmatory head comparisons for multiplicity. Report correct-only analyses as sensitivity checks. These methods have precedents. Any contribution depends on what the controlled comparison reveals.
