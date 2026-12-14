# Interview reference

## Decoder inference

[Causal mask](#causal-mask) · Earlier positions cannot read later tokens, even indirectly through another layer.

[KV cache](#cache-read) · Reuse past keys and values. Only the newest query is needed for the next attention row.

[Cache footprint](#cache-cost) · $2TLGdp$ bytes per sequence. Count KV heads, not query heads.

[PagedAttention](#find-mat) · The quotient selects a table entry. The remainder selects a slot. [Tail waste](#block-waste) is less than one block per private sequence.

## Detection and evaluation

[Decision threshold](#decision-threshold) · Lowering the cutoff can increase both hits and false alarms without improving ranking.

[Sensitivity and criterion](#sensitivity-criterion) · Under equal-variance Gaussian evidence, the difference of the two normal quantiles measures separation. Their negative average measures bias.

[ROC](#roc-curve) · A threshold selects one operating point. A false-alarm budget limits which points are acceptable.

[AUC](#auc-ranking) · Probability that a random positive outranks a random negative, with half credit for ties. This measures ranking, not calibration.
