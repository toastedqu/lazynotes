# KV cache

:::{div}
:class: trailhead

Inside a decoder · 2 of 3
:::

A **key–value cache** stores each layer's keys and values for processed tokens. It avoids recomputing the prefix, not reading it. {cite:p}`kwon2023efficient`

```{figure} ../images/pilot/cache.svg
:alt: The first pass stores keys and values for The cat sat and samples on. The next pass reuses the first three positions, stores on and samples the.
:width: 100%

A sampled token has an ID but no cached vectors until the next forward pass processes it.
```

(cache-read)=
## Prefill and decode

**Prefill** processes the prompt in parallel. **Decode** processes one new token per step in ordinary autoregressive generation. Each layer appends its new key and value.

```{figure} ../images/pilot/read.svg
:alt: One query from on scores four keys. The four weights mix the corresponding values. No previous query enters the computation.
:width: 100%

One new query reads four positions. Old queries have already produced their outputs.
```

For one head at position $t$, the [attention sum](#one-row) needs only the current query $q_t$ and the accumulated keys and values $K_{\le t},V_{\le t}$:

$$
o_t=V_{\le t}^{\top}
\operatorname{softmax}\!\left(\frac{K_{\le t}q_t}{\sqrt{d_k}}\right).
$$

**Reuse boundary.** With fixed model and positions, the [causal mask](#causal-mask) protects an unchanged prefix. Replacing *cat* with *dog* also invalidates later cached states, even for identical words such as *sat*.

(cache-cost)=
## Memory footprint

For one sequence of $T$ tokens across $L$ layers with $G$ KV heads, equal key and value width $d$, and $p$ bytes per element:

$$
\text{KV bytes}=2TLGdp.
$$

The factor 2 counts keys and values. **Grouped-query attention** shares one KV head across several query heads. Only the KV head count enters the storage formula. {cite:p}`ainslie2023gqa`

At $L=32$, $G=8$, $d=128$ and $p=2$, each token costs **128 KiB**. At 8,192 tokens the raw cache occupies **1 GiB**, excluding allocation overhead.

:::{div}
:class: bridge

**Allocation** · Cache size grows with the sequence. [PagedAttention](paged-attention.md) lets that sequence grow without a contiguous reservation.
:::
