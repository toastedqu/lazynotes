# Visual handbook

:::::{grid} 1 1 2 2
:class: trails

::::{card}
:link: inference/attention.md

```{image} images/pilot/decoder-cover.svg
:alt: The cat sat, viewed through three progressively wider fields of attention.
:width: 100%
```

**Inside a decoder**

One sentence, from attention weights to addresses in GPU memory.

Causal attention
::::

::::{card}
:link: mind/change-blindness.md

```{image} images/pilot/harbor-a.svg
:alt: A quiet harbor at sunset, with a lighthouse and sailboats.
:width: 100%
```

**Perception and measurement**

One missed change, from conscious report to classifier evaluation.

Change blindness
::::
:::::

## Concept paths

**[Decoding](nlp/infer/dec.md)** · NLP / Inference · Token selection, sampling, verification and search.

**Reusing the past** · [Causal attention](inference/attention.md) fixes the past. The [KV cache](inference/kv-cache.md) reuses it. [PagedAttention](inference/paged-attention.md) allocates space as it grows.

**Measuring perception** · [Change blindness](mind/change-blindness.md) exposes a gap between a scene and a report. [Signal detection](mind/detection.md) separates sensitivity from response bias. [ROC and AUC](evaluation/roc.md) compare decisions across thresholds.

[Interview reference](interview.md) · Key distinctions and formulas
