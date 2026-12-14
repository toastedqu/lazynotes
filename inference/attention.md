# Causal attention

:::{div}
:class: trailhead

Inside a decoder · 1 of 3
:::

**Causal self-attention** mixes information from the current token and its predecessors. Future tokens cannot affect earlier positions. {cite:p}`vaswani2017attention`

(causal-mask)=
## Visibility

```{figure} ../images/pilot/mask.svg
:alt: Four query rows. The reads itself, cat reads the first two words, sat reads the first three and on reads all four.
:width: 100%

Adding *on* creates a fourth row. The first three rows keep the same inputs.
```

For query position $i$, the mask admits key positions $j\le i$. Every layer respects this boundary. Training can process all positions together without exposing the next-token label.

(one-row)=
## Mixing weights

One head compares a **query** $q_i$ with each visible **key** $k_j$. The resulting weights mix the corresponding **values** $v_j$.

$$
\begin{aligned}
s_{ij} &= q_i^\top k_j/\sqrt{d_k},\\
a_{ij} &= \frac{e^{s_{ij}}}{\sum_{r\le i} e^{s_{ir}}}
  \quad (j\le i),\\
o_i &= \sum_{j\le i} a_{ij}v_j.
\end{aligned}
$$

The scale $\sqrt{d_k}$ compensates for the width of the key vectors. Softmax normalizes the visible scores. Masked positions have zero weight.

```{figure} ../images/pilot/mix.svg
:alt: The query at sat gives The, cat and sat weights of one quarter, one half and one quarter. Value coordinates of 2, 8 and 2 contribute 0.5, 4 and 0.5.
:width: 100%

At *sat*, scores $(0,\ln 2,0)$ give weights $(1/4,1/2,1/4)$. The output coordinate is 5.
```

**Weight vs. contribution.** Changing the value for *cat* from 8 to 0 leaves its weight at $1/2$ but reduces the output to 1.

:::{div}
:class: bridge

**Reuse** · Earlier keys and values remain valid when a token is appended. The [KV cache](kv-cache.md) retains them across decoding steps.
:::
