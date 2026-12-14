---
jupytext:
  formats: md:myst
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
site:
  hide_outline: false
  outline_maxdepth: 3
---
# Attention

:::{div}
:class: handbook-index

[Scores](#scaled-dot-product-attention) · [Masks](#masking) · [Cross](#cross-attention) · [Heads](#multi-head-attention) · [Sharing](#head-sharing) · [QK-Norm](#qk-norm) · [Sinks](#attention-sink) · [Flash](#flashattention) · [Sparse](#sparse-attention) · [Linear](#linear-attention)
:::

```{figure} ../images/nlp-attn/weighted-read.svg
:alt: At sleeps, a toy head puts 20%, 60% and 20% on The, cat and sleeps. Their values are 0, 10 and 5. The weighted average is 7.
:width: 100%

Each word represents one token. In this output coordinate, *cat* contributes 6 of the 7 units read at *sleeps*.
```

{span .concept-label}`What:` Attention lets a token **choose how much to read from each visible position**.

{span .concept-label}`Why:` In *The cat sleeps*, the verb can use information about its subject. What if many words separate them?

- A recurrent model passes that information through intervening states.
- A local convolution needs enough layers to span the distance.
- Full attention connects the two positions in one layer, with weights that depend on the input.

{span .concept-label}`How:` An attention **head** uses three kinds of vectors:

- The **query** represents what the current position seeks.
- Each **key** describes a candidate for comparison with the query.
- Each **value** carries the information available at that position. The best match need not have the largest value.

For query $i$, ordinary softmax attention assigns nonnegative weights $a_{ij}$ summing to one over the visible positions $j\in\mathcal A_i$. The read averages their values $\mathbf v_j$; the second line shows one coordinate:

$$
\begin{aligned}
\mathbf o_i&=\sum_{j\in\mathcal A_i}a_{ij}\mathbf v_j,\\
o_{\text{sleeps}}&=0.2(0)+0.6(10)+0.2(5)=7.
\end{aligned}
$$

- In **self-attention**, all three inputs come from the same sequence.
- In [cross attention](#cross-attention), the query reads a different sequence.
- In both cases the weights index **positions**, not vocabulary entries as in [next-token prediction](infer/dec.md).

:::{note} Q&A
:class: dropdown

**Can you recover the attention weights from the output?**

Not in general. For the scalar values $(0,10,5)$, two different rows give the same read:

- $(0.2,0.6,0.2)$ gives $6+1=7$.
- $(0.1,0.5,0.4)$ gives $5+2=7$.

For vector values, uniqueness requires the visible values to be affinely independent if every weight is positive. More than $d_v+1$ values in $d_v$ dimensions cannot meet that condition.
:::

&nbsp;

(scaled-dot-product-attention)=
## Scaled Dot-Product Attention

```{figure} ../images/nlp-attn/scaled-scores.svg
:alt: For the query at sleeps, dividing dot products 0, 8 times log 3 and 0 by 8 gives scores 0, log 3 and 0. Row softmax gives 20%, 60% and 20%.
:width: 100%

The scaled score for *cat* exceeds the others by $\ln 3$. It receives three times as much weight as either neighbor.
```

{span .concept-label}`What:` Scaled dot-product attention (SDPA) applies a **row-wise softmax** to scaled query–key dot products. {cite:p}`vaswani2017attention`

{span .concept-label}`Why:`

- Dot products score all pairs with one matrix multiplication. Additive attention instead evaluates a small neural network on each pair.
- At initialization, wider heads typically produce larger dot products. Large gaps can saturate [softmax](../dl/basics/activation.md#softmax), leaving almost no gradient to change the match.

{span .concept-label}`How:` In one self-attention head, $X\in\mathbb R^{m\times d_{\text{model}}}$ contains $m$ token states, one per row.

1. Form $Q=XW_Q$, $K=XW_K$ and $V=XW_V$. The learned projections give queries and keys width $d_k$, and values width $d_v$.
2. Compare query $i$ with key $j$. Writing individual vectors as columns, the score is $s_{ij}=\mathbf q_i^\top\mathbf k_j/\sqrt{d_k}$.
3. Add the [mask](#masking) $M$: zero on visible keys $j\in\mathcal A_i$ and $-\infty$ elsewhere.
4. Normalize over visible keys and mix their values $\mathbf v_j$. The weight on key $j\in\mathcal A_i$ is $a_{ij}=e^{s_{ij}}/\sum_{\ell\in\mathcal A_i}e^{s_{i\ell}}$.

For all queries at once:

$$
\begin{aligned}
S&=QK^\top/\sqrt{d_k},\\
A&=\operatorname{softmax}_{\text{row}}(S+M),\\
O&=AV\in\mathbb R^{m\times d_v}.
\end{aligned}
$$

For $d_k=64$, the divisor is 8. At *sleeps*, the scores $(0,\ln 3,0)$ exponentiate to $(1,3,1)$, so the weights are $(1,3,1)/5$.

- **Keys and queries must agree in width. Values need not.** Multiplication by $A$ combines rows of $V$, regardless of their width. [MLA](infer/cache.md#mla) uses this freedom.
- Dense scores and value mixing cost $\Theta(m^2(d_k+d_v))$ per head. [Sparse attention](#sparse-attention) skips some pairs.
- Storing $A$ takes $m^2$ entries per head. [FlashAttention](#flashattention) avoids storing them.

:::{note} Q&A
:class: dropdown

**Can the dot product tell which token came first?**

- Without a mask or position signal, jointly permuting keys and values leaves each read unchanged. Permuting queries permutes the outputs. This is [permutation equivariance](pos.md#permutation-equivariance).
- [RoPE](pos.md#rope) rotates queries and keys so their relative offset affects the score.
- A [causal mask](#causal) also breaks the symmetry. Even [without explicit positions](pos.md#nope), different rows see different prefixes.

**A new kernel returns plausible weights but wrong gradients. What invariants would you check?**

- Adding a constant to all visible scores in a row leaves the output unchanged. The score gradients in that row must therefore sum to zero.
- A blocked score has zero gradient. A row with just one allowed key also has zero score gradients, but its value still receives the output gradient.
- With dropout disabled, compare directional derivatives against centered finite differences on a tiny, nonsaturated example in high precision.
:::

:::{tip} Derivation · Why divide by the square root of the width?
:class: dropdown

1. **Model initialization.** Suppose all components of $\mathbf q,\mathbf k$ are independent, centered and have unit variance. For channel $c$,

   $$
   \mathbb E[q_ck_c]=0,\qquad
   \mathbb E[q_c^2k_c^2]=\mathbb E[q_c^2]\mathbb E[k_c^2]=1.
   $$

2. **Add independent terms.** The variances add, so

   $$
   \operatorname{Var}(\mathbf q^\top\mathbf k)=d_k,\qquad
   \operatorname{Var}\left(\frac{\mathbf q^\top\mathbf k}{\sqrt{d_k}}\right)=1.
   $$

3. **Check the gradient.** For softmax probabilities $\mathbf a$, the Jacobian is $\operatorname{diag}(\mathbf a)-\mathbf a\mathbf a^\top$. As the row approaches a one-hot vector, the terms cancel.
4. Scaling limits the initial spread but does not constrain learned projections. [QK-Norm](#qk-norm) addresses that later drift.
:::

:::{tip} Derivation · Backpropagation without a softmax Jacobian per row
:class: dropdown

Write $\bar X=\partial\mathcal L/\partial X$ for any variable $X$ and scalar loss $\mathcal L$. Assume a fixed mask, nonempty rows and no dropout.

1. **Differentiate the read.** From $O=AV$,

   $$
   \bar V=A^\top\bar O,\qquad G=\bar A=\bar O V^\top.
   $$

2. **Differentiate a row.** The derivative of $a_{i\ell}$ with respect to $s_{ij}$ is $a_{i\ell}(\mathbf 1[\ell=j]-a_{ij})$. Contracting with row $i$ of $G$ gives

   $$
   \bar s_{ij}=a_{ij}\left(G_{ij}-\sum_\ell a_{i\ell}G_{i\ell}\right).
   $$

3. **Reuse the output.** Since $\mathbf o_i=\sum_\ell a_{i\ell}\mathbf v_\ell$, the sum is $\mathbf o_i^\top\bar{\mathbf o}_i$. A tiled kernel can compute that scalar **before** reconstructing any probabilities.

4. **Differentiate the scores.** Both paths inherit the same scale:

   $$
   \bar Q=\bar S K/\sqrt{d_k},\qquad
   \bar K=\bar S^\top Q/\sqrt{d_k}.
   $$
:::

&nbsp;

(masking)=
## Masking

```{figure} ../images/nlp-attn/masking.svg
:alt: For the query at cat, blocking sleeps removes 60% of the unrestricted weight. The and cat each rise from 20% to 50%.
:width: 100%

Removing *sleeps* leaves 40% of the old mass. Each surviving weight is divided by 0.4.
```

{span .concept-label}`What:` A hard attention mask determines **which keys participate** in each query's softmax.

{span .concept-label}`Why:` A high score does not make a key valid.

- A future token can reveal a training label.
- A different document can introduce unrelated context.
- Padding can steal weight from real tokens, even when its value is zero.

{span .concept-label}`How:`

1. Intersect the visibility requirements to get the allowed set $\mathcal A_i$ for query $i$.
2. Add the mask $M$ to the score matrix $S$ **before** computing the probabilities $A$:

$$
\begin{aligned}
M_{ij}&=\begin{cases}
0&j\in\mathcal A_i,\\
-\infty&j\notin\mathcal A_i
\end{cases}\\
A&=\operatorname{softmax}_{\text{row}}(S+M).
\end{aligned}
$$

- Since $e^{-\infty}=0$, a blocked key contributes to neither the numerator nor the denominator.
- Zeroing weights **after** softmax without renormalizing leaves only 40% of the mass in the example. The two surviving weights should each be $0.2/0.4=0.5$.
- {span .critical}`An entirely blocked row has denominator zero.` Omit padded queries or handle them explicitly.

For regular masks, [tiled kernels](#flashattention) can infer causal and window boundaries from indices and skip fully blocked tiles.

:::{dropdown} Table · Visibility rules, with positions numbered from 1

| Mask | Key $j$ is visible to query $i$ when… | Use |
|:--|:--|:--|
| Full | Every real key is visible | Bidirectional encoder, reranker |
| Padding | $j$ is not padding | Variable-length batches |
| [Causal](#causal) | $j\le i$ | Next-token prediction |
| [Prefix](#prefix) | $j\le\max(p,i)$ for prefix length $p$ | Known prompt, generated answer |
| [Document](#document) | $j\le i$ and both belong to the same document | Packed causal training |
| [Sliding window](#sliding-window) | $i-W<j\le i$ for width $W$ | Local decoder layer |
:::

:::{note} Q&A
:class: dropdown

**Will replacing every blocked score with a large negative finite number fix NaNs?**

- If all scores in a row become the same finite number, softmax returns a **uniform distribution over forbidden keys**.
- If the number overflows to $-\infty$ in a lower precision, the original problem returns.
- Check for empty rows after combining masks. For unused queries, skip the read or define its output as zero without evaluating an invalid softmax.

**Why did adding a mask exhaust GPU memory?**

At $131{,}072=2^{17}$ tokens, one dense mask has $2^{34}$ entries. That's 16 GiB at one byte per entry or 32 GiB in FP16, even before any batch or head replication. A dense mask can also prevent the backend from selecting a fused kernel.
:::

&nbsp;

(causal)=
### Causal

```{figure} ../images/nlp-attn/causal.svg
:alt: Four query rows see one, two, three and four keys respectively. The row for cat sees The and cat, and its label is sleeps.
:width: 100%

The diagonal stays visible. The label sits one position to the right, with an end-of-sequence label after the period.
```

{span .concept-label}`What:` A causal mask lets position $i$ read **through itself**, never beyond it: $\mathcal A_i=\{1,\ldots,i\}$.

{span .concept-label}`Why:` During [causal language modeling](pre/obj.md#clm), the entire training sentence is in memory. Without a mask, *cat* could copy its label, *sleeps*, which is unavailable at generation time.

{span .concept-label}`How:`

1. Pair input $x_i$ with target $x_{i+1}$.
2. Allow the lower triangle **including the diagonal** in every self-attention layer.
3. Compute one loss per labeled position in a single parallel forward pass.

For $m$ input tokens, $1+2+\cdots+m=m(m+1)/2$ of the $m^2$ pairs survive. Skipping whole tiles above the diagonal can nearly halve the pairwise work on long sequences.

:::{note} Q&A
:class: dropdown

**Where is the diagonal when decoding with a cache?**

- Use **absolute positions**. With $c$ cached tokens, new query row $r$ can see keys $j\le c+r$.
- With *The cat* cached, row 1 of a chunk starting at *sleeps* can read all three positions, not just *The*.
- Earlier rows cannot see newly appended tokens, so their [keys and values stay valid](infer/cache.md#kv-cache).

**How would you test for leakage that a training loss curve might miss?**

1. With dropout off, change only the suffix after position $i$. Logits through $i$ should agree within numerical tolerance.
2. Compare a full pass with a cached pass on the same sequence. Include a chunk of at least two new tokens: the first new row must read the prefix but not the second new token.
:::

&nbsp;

(prefix)=
### Prefix

```{figure} ../images/nlp-attn/prefix.svg
:alt: The first two rows, The and cat, can both read the first two columns. The remaining rows for sleeps and the period remain causal.
:width: 100%

Only one edge changes from the causal example: *The* can now read *cat*.
```

{span .concept-label}`What:` A prefix mask makes the known prompt **bidirectional** and the continuation **causal** in one stack. {cite:p}`dong2019unified`

{span .concept-label}`Why:` Later prompt words can disambiguate earlier ones before generation starts. A strictly causal prompt cannot update earlier representations with that evidence.

{span .concept-label}`How:` With a prefix of $p$ tokens and positions starting at 1, allow key $j$ for query $i$ when $j\le\max(p,i)$. Train a [prefix language model](pre/obj.md#prefix-lm) on **continuation targets**.

For the two-token prefix *The cat*:

1. Row 1 already sees *cat*. Exclude the loss for predicting *cat* there.
2. Row 2 sees the same two words and can legitimately predict *sleeps*.
3. Row 3 adds *sleeps* but cannot see the period it must predict.

:::{note} Q&A
:class: dropdown

**Can two requests reuse the same cached system prompt?**

- Yes, if the shared text is the entire bidirectional prefix and both requests append only causal tokens, with identical model and position settings.
- Not in general if each request adds different words **inside** the bidirectional prefix. Earlier states can now depend on those new words, invalidating cached keys and values in deeper layers.
:::

&nbsp;

(document)=
### Document

```{figure} ../images/nlp-attn/document.svg
:alt: Packing The cat and Le chat creates two separate causal triangles. The third token Le cannot read The or cat.
:width: 100%

In the same four slots, position 3 now sees just one key. It starts a new document.
```

{span .concept-label}`What:` A document mask gives each sequence in a [packed batch](pre/obj.md#document-packing) its **own attention region**.

{span .concept-label}`Why:` Concatenating short documents saves padding. A causal mask alone still lets *Le* use *The cat* as context, even if a separator marks the boundary.

{span .concept-label}`How:` Let $D(i)$ identify the document containing position $i$. For a causal model, keep a separate triangle per document:

$$
\mathcal A_i=\{j:D(j)=D(i),\ j\le i\}.
$$

- Exclude the training target that would predict *Le* from *cat* across the boundary.
- Reset learned absolute positions so each document starts at its usual position.
- With fixed-frequency [RoPE](pos.md#rope), a common offset cancels in the within-document difference $j-i$. Those scores need no reset.

**Resetting positions does not isolate documents.** Only the visibility rule prevents cross-document reads.

:::{note} Q&A
:class: dropdown

**Packed training gives a different loss from processing each document separately. How do you isolate the cause?**

1. Disable dropout. Replace the first document with equal-length unrelated text. If logits for the second change appreciably, check the attention boundaries.
2. Vary the length of the first document. If the second changes only now, check position IDs and any length-dependent position scaling.
3. If logits agree, compare the valid target indices and the loss denominator. A mean over tokens differs from an unweighted mean of per-document losses when document lengths differ.
:::

&nbsp;

(cross-attention)=
## Cross Attention

```{figure} ../images/nlp-attn/cross-attention.svg
:alt: Two English decoder queries read all three encoder states for Le chat dort. The query after The cat places 70% on dort before predicting sleeps.
:width: 100%

The toy map has two target rows and three source columns. The last source word is visible even to the first target row shown.
```

{span .concept-label}`What:` Cross attention takes queries from one stream and **keys and values from another**. {cite:p}`vaswani2017attention`

{span .concept-label}`Why:` The [Transformer decoder](transformer.md#decoder) can read the same encoded source, *Le chat dort*, differently as the English prefix grows.

- After *The*, the example head gives 80% of its weight to *chat*.
- After *The cat*, it gives 70% to *dort*. Neither the encoder nor the source projections need to run again.

{span .concept-label}`How:` Let $X$ contain $n$ encoded source states and $Y$ contain $m$ target states.

1. Project and cache $K=XW_K$ and $V=XW_V$ once per cross-attention layer. Keys have width $d_k$ and values width $d_v$.
2. Keep [target self-attention causal](#causal). Project the resulting target states to queries $Q=YW_Q$ of width $d_k$.
3. For a complete source, use mask $M$ to exclude source padding. **Do not apply a target triangle to the source.** Each query still scans all $n$ source positions.

$$
\begin{aligned}
A&=\operatorname{softmax}_{\text{row}}\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)
\in\mathbb R^{m\times n},\\
O&=AV\in\mathbb R^{m\times d_v}.
\end{aligned}
$$

:::{note} Q&A
:class: dropdown

**Why not prepend the source to a decoder-only model?**

- Prepending costs $\Theta((n+m)^2)$ pairwise work per full layer at fixed width. Every such layer caches the source.
- A causal source token cannot see later source words unless a [prefix mask](#prefix) changes the rule.
- With separate streams, target self-attention costs $\Theta(m^2)$ per layer. Only cross-attention layers read the projected source, at $\Theta(mn)$ each. A dense encoder adds $\Theta(n^2)$ per encoder layer.
- Separate streams also let a frozen decoder read speech or visual features through new cross-attention layers without changing its pretrained self-attention weights.

**Which cache can four beams share during translation?**

- All four can reference the same source keys and values at each cross-attention layer. For one head, that needs $n(d_k+d_v)$ scalars rather than $4n(d_k+d_v)$ if stored once.
- After the beams diverge, their target self-attention caches need separate suffixes. Their source reads also differ because their queries differ.
:::

&nbsp;

(multi-head-attention)=
## Multi-Head Attention

```{figure} ../images/nlp-attn/multi-head.svg
:alt: At sleeps, head 1 puts 60% on cat and head 2 puts 70% on sleeps. All eight heads return 64 channels each, totaling 512.
:width: 100%

Two of the eight heads disagree about the best match. Both reads reach the output projection.
```

{span .concept-label}`What:` Multi-head attention (MHA) mixes the outputs of several parallel [attention heads](#scaled-dot-product-attention). {cite:p}`vaswani2017attention`

{span .concept-label}`Why:` In one head, every value channel uses the same weights. Different projections let the heads at *sleeps* emphasize different positions:

- Head 1 gives 60% of its weight to the subject, *cat*.
- Head 2 gives 70% to the verb itself.

{span .concept-label}`How:` Let $X$ contain $m$ states of width $d_{\text{model}}$.

1. Project the **whole** input for each head $r=1,\ldots,h$, not a fixed slice. Queries and keys have width $d_k$; values have width $d_v$.
2. Compute each $m\times d_v$ head output $H_r$ with the same visibility mask $M$.
3. Concatenate the results, then apply the learned output projection $W_O$:

$$
\begin{aligned}
H_r&=\operatorname{SDPA}(XW_Q^{(r)},XW_K^{(r)},XW_V^{(r)};M),\\
Y&=[H_1\ \cdots\ H_h]W_O
  =\sum_{r=1}^h H_r W_O^{(r)}.
\end{aligned}
$$

- $W_O$ has shape $hd_v\times d_{\text{model}}$. Its $r$-th block of $d_v$ rows is $W_O^{(r)}$. Every head can write to every output channel, even canceling another head's contribution.
- For $d_{\text{model}}=512$, $h=8$ and $d_k=d_v=64$, the concatenation is $8\times64=512$ channels wide.
- With $d_k=d_v=d_{\text{model}}/h$, increasing $h$ adds more softmax rows but leaves the number of multiply–accumulates in the matrix products unchanged.
- [Sharing keys and values](#head-sharing) preserves distinct queries without storing a separate history for each.

:::{note} Q&A
:class: dropdown

**Why not use 512 one-channel heads?**

- Before masking and softmax, $QK^\top$ has rank at most $d_k$. With one channel and a fixed visible set, a positive query ranks keys in scalar order, a negative query reverses it and a zero query ties them.
- Widths of 64 or 128 are common. Some [Gemma](models.md#gemma) configurations use 256.

**Two heads have identical attention maps. Can one be pruned?**

Not on that evidence alone. Their value projections and output blocks can differ. Compare $H_rW_O^{(r)}$ across inputs and measure held-out loss with each head disabled. Even identical contributions would double in the original sum.
:::

:::{tip} Derivation · What stays constant as the head count rises?
:class: dropdown

Let $d=d_{\text{model}}$ and $d_k=d_v=d/h$. Count multiply–accumulates (MACs) for dense, unmasked self-attention.

1. **Project.** Each of $Q,K,V$ concatenates $h$ projections of width $d/h$, costing $hmd(d/h)=md^2$. The output projection adds another $md^2$.
2. **Read.** Computing $QK^\top$ and $AV$ costs $2m^2(d/h)$ per head, or $2m^2d$ total.
3. **Combine.** The matrix products cost $4md^2+2m^2d$ MACs, independent of $h$. The $hm^2$ softmax entries, kernel overhead and memory behavior are not constant.
:::

&nbsp;

(head-sharing)=
## Head Sharing

```{figure} ../images/nlp-attn/head-sharing.svg
:alt: Eight 64-channel query heads use eight, two or one key-value pairs. That costs 1,024, 256 or 128 cached scalars per token per layer. DeepSeek-V2 instead stores a 512-channel latent and a 64-channel position key.
:width: 100%

The first three rows keep eight queries while shrinking the cache. The last uses a different model's dimensions to show what a latent cache holds.
```

{span .concept-label}`What:` Query heads share key–value (KV) pairs or a **compressed representation** of them.

{span .concept-label}`Why:` During [decode](infer/cache.md#decode), one new query can require reading the whole KV cache. With $h$ independent heads of width $d_k=d_v$, each past token costs:

- About $4hd_k$ floating-point operations for the scores and weighted sums.
- A read of $2hd_k$ FP16 elements, or $4hd_k$ bytes, if each is loaded once.

That leaves only **one FLOP per byte** to hide memory traffic.

{span .concept-label}`How:` Split $h$ query heads evenly across $n_g$ KV groups. Each pair serves $h/n_g$ queries, each with its own scores. Storage per token per layer is $n_g(d_k+d_v)$ scalars.

For eight query heads with 64 channels per key and per value:

- Multi-head attention (MHA) stores eight KV pairs: $8(64+64)=1{,}024$ scalars.
- Grouped-query attention (GQA) with $n_g=2$ shares one pair among four queries: $2(64+64)=256$ scalars.
- Multi-query attention (MQA) shares one pair across all eight queries: $64+64=128$ scalars.

**Multi-head latent attention (MLA) does not tie the heads' content keys.** Instead:

1. Cache a latent $\mathbf c_j$ of width $d_c$ and a separate [rotary](pos.md#rope) key of width $d_R$ per token $j$.
2. Move the head's content up-projection $U_K$ onto the content query $\mathbf q_i$ to avoid reconstructing every past key:

   $$
   \mathbf q_i^\top U_K\mathbf c_j
   =(U_K^\top\mathbf q_i)^\top\mathbf c_j.
   $$

3. Apply the linear value up-projection once, after the weighted sum of latents.

DeepSeek-V2 stores $512+64=576$ scalars, equivalent in size to $576/(2\cdot128)=2.25$ ordinary 128-channel KV pairs.

:::{dropdown} Table · Cache contents per token per layer

| Variant | Stored scalars | Example |
|:--|:--|:--|
| [MHA](#multi-head-attention) | $h(d_k+d_v)$ | GPT-2, Llama 2 7B |
| [Grouped-query attention](infer/cache.md#gqa) (GQA) | $n_g(d_k+d_v)$ | Llama 3, Mistral 7B {cite:p}`ainslie2023gqa` |
| [Multi-query attention](infer/cache.md#mqa) (MQA) | $d_k+d_v$ | PaLM, Falcon-7B {cite:p}`shazeer2019fast` |
| [Multi-head latent attention](infer/cache.md#mla) (MLA) | $d_c+d_R$ | DeepSeek-V2/V3, Kimi K2 {cite:p}`deepseekai2024deepseek` |
:::

:::{note} Q&A
:class: dropdown

**Does a fourfold cache reduction make attention four times faster?**

- GQA shrinks the key and value projections but still computes $h$ score rows and weighted sums per query position. [Prefill](infer/cache.md#prefill) can be limited by that arithmetic.
- During decode, check actual memory traffic. Expanding each pair into four physical copies before attention can erase the bandwidth saving.
- Even if the KV read becomes four times faster, a step that spent half its time there speeds up by only $1/(0.5+0.5/4)=1.6\times$ if other costs stay fixed.

**Why might the smallest per-token cache be the wrong deployment choice?**

- In a larger model, eight KV heads divide evenly across eight tensor-parallel devices. A single MQA head may require replication or communication.
- MQA restricts the model to a single shared key and value projection. Compare quality against GQA at the intended context length.
- MLA needs specialized kernels to exploit its compressed form. For an encoder with no growing cache, ordinary MHA may suffice.
:::

&nbsp;

(qk-norm)=
## QK-Norm

```{figure} ../images/nlp-attn/qk-norm.svg
:alt: With key (1, 0), queries (1, 1) and (4, 4) score about 0.71 and 2.83 after square-root scaling. RMS-normalizing both queries and the key gives score 1 in both cases.
:width: 100%

Multiplying the query by four changes its length, not its direction. With unit gains and no numerical stabilizer, both normalized scores are exactly 1.
```

{span .concept-label}`What:` QK-Norm normalizes **projected queries and keys** before the dot product. {cite:p}`henry2020querykey`

{span .concept-label}`Why:`

- The usual $1/\sqrt{d_k}$ scale accounts for head width $d_k$, not for growing projection weights.
- Even a normalized layer input can produce a long query. Large score gaps can saturate softmax, weakening gradients and destabilizing training.

{span .concept-label}`How:` Two forms differ in what sets the score scale.

- The original form uses the cosine of nonzero query $\mathbf q_i$ and key $\mathbf k_j$. A learned scalar $g$ replaces the usual scale:

  $$
  s_{ij}=g\frac{\mathbf q_i^\top\mathbf k_j}
  {\|\mathbf q_i\|_2\|\mathbf k_j\|_2},
  \qquad |s_{ij}|\le |g|.
  $$

- Per-head root mean square normalization (RMSNorm) retains the usual scale. It uses learned channel gains $\boldsymbol\gamma_q,\boldsymbol\gamma_k$, elementwise multiplication $\odot$ and a stabilizer $\epsilon>0$:

  $$
  \begin{aligned}
  N(\mathbf x,\boldsymbol\gamma)
  &=\frac{\mathbf x\odot\boldsymbol\gamma}
  {\sqrt{\|\mathbf x\|_2^2/d_k+\epsilon}},\\
  s_{ij}&=\frac{N(\mathbf q_i,\boldsymbol\gamma_q)^\top
  N(\mathbf k_j,\boldsymbol\gamma_k)}{\sqrt{d_k}}.
  \end{aligned}
  $$

Each normalized vector has norm at most $\sqrt{d_k}\|\boldsymbol\gamma\|_\infty$. By Cauchy–Schwarz,

$$
|s_{ij}|\le\sqrt{d_k}\|\boldsymbol\gamma_q\|_\infty
\|\boldsymbol\gamma_k\|_\infty.
$$

- The bound depends on the gains, not the projection norms. A subsequent [RoPE](pos.md#rope) rotation preserves it.
- A head loses most of its ability to signal confidence through the original query length. In the figure, multiplying the query by four no longer increases the score.

The normalization axis varies by model. {cite:p}`gemmateam2025gemma,yang2025qwen3,teamolmo2024olmo`

- Gemma 3 and Qwen3 normalize per head, as the bound above assumes.
- [OLMo 2](models.md#olmo) [normalizes before splitting into heads](https://github.com/huggingface/transformers/blob/v4.55.4/src/transformers/models/olmo2/modeling_olmo2.py#L148-L164), separately across all query channels and all key channels.
- Both choices add work linear in the projected size without enlarging the KV cache.

:::{note} Q&A
:class: dropdown

**Can attention still saturate with unit RMSNorm gains?**

Yes. With $d_k=64$ and negligible $\epsilon$, a query aligned with one key and opposite to another can give scores near $8$ and $-8$. Their odds ratio is $e^{16}$, almost nine million to one.

**Loss spikes persist after adding QK-Norm. What would you log?**

- Compare per-head score gaps and attention entropy at matched visible lengths. A large common shift in scores does not affect softmax.
- Check the gain magnitudes and the norms **after** normalization. Joint normalization can hide a single large head in an otherwise ordinary layer average.
- Compare these traces before and during the spike. A peaked row by itself does not establish the cause.
:::

&nbsp;

(attention-sink)=
## Attention Sink

```{figure} ../images/nlp-attn/attention-sink.svg
:alt: Adding a zero-value slot with 50% weight changes the three token weights from 20, 60 and 20 percent to 10, 30 and 10 percent. The read falls from 7 to 3.5.
:width: 100%

The learned sink halves this read without changing the odds between any two real tokens.
```

{span .concept-label}`What:` An attention sink absorbs probability even when there is little useful content to retrieve. {cite:p}`xiao2023efficient,openai2025gptoss`

{span .concept-label}`Why:`

- Ordinary softmax must assign one unit of mass somewhere.
- The first key is visible to every query in full causal attention. A stripe down an early column can indicate a sink rather than semantic importance.

{span .concept-label}`How:`

- An **emergent sink** is a real position that attracts attention across changes in content. Evicting it moves mass onto other tokens and can sharply worsen perplexity.
- [StreamingLLM](infer/cache.md#streamingllm) keeps a few such initial tokens alongside the rolling window. Four worked well in the reported experiments. Their values need not be zero.
- A **learned sink** in gpt-oss gives each head a trainable logit $\sigma$ paired with a zero value. It needs no token position or cached KV pair.

For visible scores $s_{ij}$, let $Z_i=\sum_{j\in\mathcal A_i}e^{s_{ij}}$. The learned sink changes both the real-token weights and the output:

$$
a_{ij}=\frac{e^{s_{ij}}}{Z_i+e^\sigma},\qquad
\mathbf o_i^{\text{sink}}
=\frac{Z_i}{Z_i+e^\sigma}\,\mathbf o_i^{\text{ordinary}}.
$$

For *sleeps*, $Z_i=1+3+1=5$. Setting $\sigma=\ln 5$ allocates half the mass to the sink, so $7$ becomes $3.5$.

:::{note} Q&A
:class: dropdown

**Is subtracting the row maximum still safe with a learned sink?**

Only if the same shift applies to **every** logit, including the sink.

- In the example, subtracting $\ln 5$ from all logits makes the real-token exponential sum and sink weight both 1. The read stays $3.5$.
- Shifting only the real tokens leaves the sink weight at 5. The read incorrectly falls to $7/6$.

**How can you distinguish a sink from a useful first token?**

Vary the first token's content while preserving positions. Compare attention mass, output changes and held-out loss. Persistent mass is evidence of a sink, but a real token can also carry information. Eviction alone confounds loss of that information with redistribution of its weight.
:::

&nbsp;

(flashattention)=
## FlashAttention

```{figure} ../images/nlp-attn/online-softmax.svg
:alt: Processing one key per tile, the running maximum rises at cat. The weight for The falls from 1 to one third. The final unnormalized weights are one third, 1 and one third, and the read is 7.
:width: 100%

Each row shows the weights implied by the running maximum. The kernel only needs their sum and weighted value sum, not the old weights themselves.
```

{span .concept-label}`What:` FlashAttention computes **exact softmax attention in tiles**, without storing the full score or probability matrix. {cite:p}`dao2022flashattention`

{span .concept-label}`Why:` For $m$ tokens, a conventional implementation moves two large matrices through GPU high-bandwidth memory (HBM):

- It writes $m^2$ scores and reads them back to compute probabilities.
- It then writes the probabilities and reads them back to mix values.

The transfers can take longer than the matrix multiplications. FlashAttention reduces storage and traffic while still evaluating all allowed pairs.

{span .concept-label}`How:` Keep a query tile on chip and stream key–value tiles through fast local memory. For each row:

1. Initialize the maximum $\mu=-\infty$, denominator $\ell=0$ and unnormalized output $\mathbf u=\mathbf 0$.
2. Skip tiles with no visible keys. For each nonempty tile $B$ of visible scores $s_j$ and values $\mathbf v_j$, compute the new state (primed):

   $$
   \begin{aligned}
   \mu'&=\max(\mu,\max_{j\in B}s_j),\\
   c&=e^{\mu-\mu'},\qquad b_j=e^{s_j-\mu'},\\
   \ell'&=c\ell+\sum_{j\in B}b_j,\\
   \mathbf u'&=c\mathbf u+\sum_{j\in B}b_j\mathbf v_j.
   \end{aligned}
   $$

3. Divide once at the end: $\mathbf o=\mathbf u/\ell$. Save the output and a row statistic such as $\mu+\ln\ell$.
4. During backward, recompute score tiles from queries and keys to recover the probabilities for the [gradients](#scaled-dot-product-attention).

With one key per tile, scores $(0,\ln 3,0)$ and values $(0,10,5)$:

1. *The* sets the maximum to 0. The first weight is 1 and the first value is 0.
2. *cat* raises the maximum to $\ln 3$. Multiply both old accumulators by $1/3$, then add weight 1 and weighted value 10.
3. *sleeps* leaves the maximum unchanged. The final read is $(10+5/3)/(1/3+1+1/3)=7$.

:::{note} Q&A
:class: dropdown

**How much memory traffic does tiling save?**

In the original paper's memory model, let $d$ be the common head width and $\mathcal M$ the on-chip capacity in scalar elements, with $d\le\mathcal M\le md$.

- Standard attention transfers $\Theta(md+m^2)$ elements to or from HBM.
- The tiled algorithm transfers $\Theta(m^2d^2/\mathcal M)$. The advantage grows when $\mathcal M$ is large relative to $d^2$.
- At fixed width, saved activations grow linearly with $m$. Traffic can still grow quadratically because different query tiles reread keys and values. Backward recomputation adds arithmetic.

**Peak memory is still quadratic. What would you inspect first?**

1. Check whether the caller requests the full attention map, constructs a dense mask or materializes a pairwise bias.
2. Inspect the actual kernel in a profiler. The chosen mask, precision or head width may trigger a backend fallback.
3. Hold batch, head count and width fixed. Double the sequence length and compare peak **allocated** memory during the attention operation, not the allocator's reserved pool.
:::

:::{tip} Derivation · Why one rescaling factor suffices
:class: dropdown

1. **State the invariant.** For the set $P$ of processed keys,

   $$
   \ell=\sum_{j\in P}e^{s_j-\mu},\qquad
   \mathbf u=\sum_{j\in P}e^{s_j-\mu}\mathbf v_j.
   $$

2. **Change the reference.** When the maximum increases, every old term needs the same adjustment:

   $$
   e^{s_j-\mu'}=e^{s_j-\mu}e^{\mu-\mu'}.
   $$

   Factor the second term out of each sum. This yields $c\ell$ and $c\mathbf u$ without revisiting $P$. Adding the new tile at reference $\mu'$ restores the invariant for $P\cup B$.

3. **Cancel the final shift.** Dividing the accumulators cancels $e^{-\mu}$:

   $$
   \frac{\mathbf u}{\ell}
   =\frac{\sum_j e^{s_j}\mathbf v_j}{\sum_j e^{s_j}}.
   $$

   The result is algebraically identical to dense attention. Floating-point rounding can differ with the order of accumulation.
:::

&nbsp;

(flashattention-2)=
### FlashAttention-2

```{figure} ../images/nlp-attn/flashattention-2.svg
:alt: On a four by four score tile, two warps splitting key columns each compute only half of each row. Splitting query rows gives each warp two complete rows instead.
:width: 100%

The same 16 scores are computed either way. Only the column split requires the two warps to merge partial reads for each row.
```

{span .concept-label}`What:` FlashAttention-2 partitions forward work across GPU thread blocks by **query tile**, then across warps by **query row**. {cite:p}`dao2023flashattention2`

{span .concept-label}`Why:`

- One block per batch item and head can leave processors idle at small batch sizes.
- Within a block, warps that split the keys must merge partial reads through shared memory.

{span .concept-label}`How:`

1. Give separate thread blocks different query tiles from the same head. Long sequences now expose more parallel work.
2. Within each block, have warps share the key and value tiles but own different query rows. Each warp completes its own reads.
3. Rescale the [running numerator](#flashattention) when the maximum changes, but divide by the denominator only at the end. This saves work outside fast matrix multiplications.

The paper reports two different A100 measurements:

- The kernel reached 50–73% of peak throughput, up from 25–40%, for roughly $2\times$ the original speed.
- End-to-end GPT-style training reached up to 225 TFLOP/s per GPU, or 72% model FLOP utilization.

:::{note} Q&A
:class: dropdown

**Why might a long prompt see a large speedup but single-token decode see little?**

- With one sequence, eight heads and 4,096 query rows, a tile height of 128 offers $8(4{,}096/128)=256$ forward blocks.
- With one new query row per head, the same partition offers only eight blocks, however long the KV history.
- Splitting the history can expose more work, but then partial reads need a reduction with a shared softmax normalization.
:::

&nbsp;

(flashattention-3)=
### FlashAttention-3

```{figure} ../images/nlp-attn/flashattention-3.svg
:alt: A schematic schedule overlaps loading tile 3, multiplying queries and keys for tile 2, and computing softmax for tile 1.
:width: 100%

At the highlighted instant, three different tiles use three different resources. The columns illustrate overlap, not measured durations.
```

{span .concept-label}`What:` FlashAttention-3 overlaps data transfers, matrix multiplies and softmax on NVIDIA Hopper GPUs. {cite:p}`shah2024flashattention3`

{span .concept-label}`Why:` Faster matrix hardware makes time spent waiting for data and exponentials more conspicuous. The authors measured only about 35% utilization for FlashAttention-2 on H100.

{span .concept-label}`How:` Different tiles occupy different parts of the pipeline.

- Producer warps issue asynchronous loads through the Tensor Memory Accelerator.
- Consumer warps issue asynchronous matrix operations on ready tiles.
- While tensor cores multiply the next score tile, other execution units compute softmax for a previous one.

The optional FP8 path limits the effect of outliers:

1. Spread large components across channels with a common random orthogonal transform $R$. Before quantization, it preserves each query–key dot product: $(R\mathbf q)^\top R\mathbf k=\mathbf q^\top\mathbf k$.
2. Quantize by block so one large number need not set the scale of the entire tensor. Quantization itself still introduces error.

On H100, the paper reports:

- $1.5$–$2.0\times$ speedups over FlashAttention-2.
- Up to 740 TFLOP/s in FP16 (75% utilization) and nearly 1.2 PFLOP/s in FP8.
- FP8 numerical error lower by a factor of 2.6 than the tested FP8 baseline.

:::{note} Q&A
:class: dropdown

**An FP8 kernel disagrees with the reference. How do you separate scheduling bugs from quantization error?**

1. Disable dropout and compare against a high-precision reference with the same mask, score scale and input layout.
2. Apply the same rotations, block scales and rounding to the reference inputs, then accumulate in high precision. Compare this result with the original reference to estimate input quantization error.
3. Compare the kernel with the rounded-input reference. Check differences near tile boundaries and on partial tiles. Account for intermediate rounding before attributing a discrepancy to scheduling.
:::

&nbsp;

(sparse-attention)=
## Sparse Attention

```{figure} ../images/nlp-attn/sparse-attention.svg
:alt: Query 8 sees all eight keys in dense attention. A width-three window keeps 6, 7 and 8. A toy content selector keeps 2, 5 and 8.
:width: 100%

The window and the content selector both read three keys. Only one can retrieve position 2 directly.
```

{span .concept-label}`What:` Sparse attention restricts each query to a **subset** of otherwise visible keys.

{span .concept-label}`Why:`

- [FlashAttention](#flashattention) reduces memory traffic but still evaluates all allowed pairs. Full attention has quadratically many.
- Many pairs may carry little weight. Finding them by computing every full score would spend much of the work sparsity should save.

{span .concept-label}`How:`

1. For query $i$, choose a nonempty subset $B_i$ of the allowed positions $\mathcal A_i$.
2. Compute scores $s_{ij}$ and normalize **within** $B_i$ to mix the retained values $\mathbf v_j$:

$$
\mathbf o_i=\frac{\sum_{j\in B_i}e^{s_{ij}}\mathbf v_j}
{\sum_{j\in B_i}e^{s_{ij}}}.
$$

With at most $k$ keys for each of $m$ queries, the main read uses at most $mk$ pairs. Count the cost of finding $B_i$ separately.

- A static [window](#sliding-window) needs only index arithmetic. Expired keys can be evicted because no future window will request them.
- [NSA](#nsa) selects blocks and [DSA](#dsa) selects tokens using the input. A key skipped now may matter later. Reading fewer keys does not by itself shrink the stored history.

:::{note} Q&A
:class: dropdown

**If the selected keys retain 99% of the dense attention mass, is the output error below 1%?**

No. Suppose all retained values are zero and the omitted 1% sits on a value of 100. The dense read is 1, the sparse read is 0 and the relative error is 100%.

For unchanged scores, let $\delta$ be the omitted mass and let $\mathbf u,\mathbf w$ be the normalized averages of the retained and omitted values.

- The dense read is $(1-\delta)\mathbf u+\delta\mathbf w$. The sparse read is $\mathbf u$.
- If every value has norm at most $R$, the absolute error is $\delta\|\mathbf w-\mathbf u\|\le2R\delta$. No comparable relative bound follows when the dense read is close to zero.
:::

&nbsp;

(sliding-window)=
### Sliding Window

```{figure} ../images/nlp-attn/sliding-window.svg
:alt: Tracing position 8 back through windows of width three reaches positions 6 through 8 after one layer, 4 through 8 after two, and 2 through 8 after three.
:width: 100%

The path $8\to6\to4\to2$ takes three layers. Position 1 is still out of reach.
```

{span .concept-label}`What:` A causal sliding window of width $W$ lets a query read itself and at most $W-1$ immediately preceding keys. {cite:p}`jiang2023mistral`

{span .concept-label}`Why:`

- The visible keys form a contiguous range of positions, with no content-dependent search.
- A [rolling cache](infer/cache.md#sliding-window-attention) needs at most $W$ entries per local layer. Once a key expires, the next token can reuse its slot.

{span .concept-label}`How:` At position $i$, allow $i-W<j\le i$ with $j\ge1$. Each layer reaches at most $W-1$ positions farther back. Through $L$ consecutive local layers the span is

$$
\min\{i,\ 1+L(W-1)\}.
$$

- For $i=8$, $W=3$ and $L=3$, the span is 7.
- **Reachability is not direct retrieval.** The first two layers must preserve whatever position 8 needs from position 2.
- Interleaving full-attention layers restores a one-hop path in those layers, at the cost of a growing cache there.

:::{note} Q&A
:class: dropdown

**Why might a rolling cache pass single-token tests but fail during chunked prefill?**

With $W=3$, suppose the cache holds positions 4, 5 and 6. The next chunk contains 7 and 8.

- Query 7 needs keys 5, 6 and 7. Query 8 needs keys 6, 7 and 8.
- Writing both new entries first overwrites 4 **and 5**, so the final cache is correct but query 7 reads the wrong history.
- Keep the old keys needed by the earliest query until the chunk finishes. Compare against a nonrolling implementation at the wrap boundary.
:::

&nbsp;

(nsa)=
### NSA

```{figure} ../images/nlp-attn/nsa.svg
:alt: In a toy Native Sparse Attention read, eight tokens become four compressed pairs. One branch selects tokens 5 and 6 at full resolution. Another reads tokens 7 and 8 locally.
:width: 100%

Query 8 gets a summary of every pair, the original values from pair 5–6 and the two most recent tokens.
```

{span .concept-label}`What:` Native Sparse Attention (NSA) trains three reads together: **summaries, selected blocks and a local window**. {cite:p}`yuan2025native`

{span .concept-label}`Why:`

- Eviction methods such as [H2O](infer/cache.md#h2o) and [SnapKV](infer/cache.md#snapkv) can remove tokens a dense model learned to use.
- In a comparison cited by NSA, the largest 20% of weights covered only about 70% of the mass.
- Training with sparse reads lets the model adapt to the information that will remain available.

{span .concept-label}`How:`

- Learned networks compress blocks of past keys and values into summary pairs. Attention over the summaries supplies coarse context and scores for selection.
- The selector aggregates summary scores onto candidate blocks, summing importance across heads in a [GQA group](#head-sharing). The group reads the chosen blocks at full resolution.
- A separate window preserves recent detail even when the selector favors a distant block.

Let $\mathbf o_i^c$ be the output of branch $c$ at position $i$. A network $f$ of the input state $\mathbf x_i$ supplies one sigmoid gate per branch. The gates need not sum to one:

$$
\mathbf g_i=\operatorname{sigmoid}(f(\mathbf x_i)),\qquad
\mathbf o_i=\sum_{c=1}^3g_i^c\mathbf o_i^c.
$$

The paper used a mixture of experts with 27 billion parameters, 3 billion active:

- Compression used 32-token blocks with stride 16.
- Selection kept 16 blocks of 64 tokens, including fixed initial and local blocks.
- The local window covered 512 tokens.
- The introduction reports 260 billion pretraining tokens; Section 4.1 reports 270 billion.

The authors report comparable or better evaluation results than their full-attention baseline. The performance evidence differs by phase:

- They measured faster forward and backward kernels at long contexts.
- For **decoding**, Table 4 estimates speedup from memory traffic. At 65,536 tokens, the equivalent of 5,632 token reads gives $65{,}536/5{,}632\approx11.6$. This is **not measured decode latency**.

:::{note} Q&A
:class: dropdown

**How can the selector learn if choosing block indices is discrete?**

The hard indices do not provide ordinary gradients through the ranking. The compression branch also contributes directly to the gated output, so its parameters receive gradients through the summary read. Updating those parameters can change later rankings.

**Why share the same selected blocks across a group?**

- If four heads independently select two disjoint blocks each, their shared KV group must fetch eight distinct blocks.
- If all four select the same two blocks, the kernel can load two contiguous ranges and reuse them across the heads.
- Sharing trades some freedom to specialize for less memory traffic. The heads still compute different attention weights within the same blocks.
:::

&nbsp;

(dsa)=
### DSA

```{figure} ../images/nlp-attn/dsa.svg
:alt: Index scores for eight tokens are 1, 7, 3, 2, 8, 4, 1 and 6. Only keys 2, 5 and 8 enter the main attention read.
:width: 100%

The highest index score belongs to key 5. That gets it selected, not necessarily the largest final attention weight.
```

{span .concept-label}`What:` DeepSeek Sparse Attention (DSA) uses a lightweight **indexer** to select individual tokens for [multi-head latent attention](infer/cache.md#mla). {cite:p}`deepseekai2025v32`

{span .concept-label}`Why:`

- A cheap scan preserves access to remote tokens without a full-width read of each one.
- DeepSeek-V3.2-Exp added sparsity by continued training of a dense model. Unlike [NSA](#nsa), it did not need three parallel attention branches.

{span .concept-label}`How:` At position $i$, indexer head $r$ has a query $\mathbf q^I_{ir}$ and a scalar mixing weight $w^I_{ir}$. All $H_I$ heads share one index key $\mathbf k^I_j$ per position $j$.

1. Score all causal candidates with the lightning indexer:

   $$
   I_{ij}=\sum_{r=1}^{H_I}w^I_{ir}
   \max(0,(\mathbf q^I_{ir})^\top\mathbf k^I_j).
   $$

   The rectifier is inexpensive. Ranking the final scores does not require a softmax.

2. Select the $\min(k,i)$ highest-scoring indices among $j\le i$. The toy budget $k=3$ selects keys 5, 2 and 8 in rank order. The published model uses $k=2{,}048$.
3. Read the selected latent vectors using the main attention projections and their own softmax, not the index scores.

- Across $m$ queries, the main read uses $O(mk)$ pairs. **The indexer remains quadratic.**
- The authors report similar overall evaluation results under aligned training settings: V3.2-Exp and V3.1-Terminus both scored 85.0 on MMLU-Pro in reasoning mode without tools.

:::{note} Q&A
:class: dropdown

**How much work remains when the context doubles from 4,096 to 8,192 tokens?**

- For one decode query, the indexer scans twice as many keys. The main read still takes at most 2,048 keys.
- Across the causal prompt, the indexer scores $m(m+1)/2$ pairs, nearly four times as many. Fewer heads, a shared key and FP8 arithmetic reduce the constant, not the order.
- For $m\ge k$, the main read covers $\sum_{i=1}^m\min(i,k)=mk-k(k-1)/2$ pairs. The first $k$ rows are still dense.

**How would you diagnose a drop in long-range retrieval?**

1. On a small evaluation batch, compute the same model's main attention over all visible keys for comparison.
2. Measure the dense probability mass retained by the indexer's choices and compare read vectors. Rank agreement alone ignores the values.
3. Increase $k$ or force the relevant source span into the selection. Recovery implicates routing; otherwise check whether the dense read itself uses the evidence.
:::

&nbsp;

(linear-attention)=
## Linear Attention

```{figure} ../images/nlp-attn/linear-attention.svg
:alt: The three key feature vectors are (1, 0), (1, 2) and (0, 1). With values 0, 10 and 5, the final weighted sum is (10, 25) and the key sum is (2, 3). Reading with (1, 1) gives 35 over 5.
:width: 100%

Two running sums reproduce the read of 7 for this example. The individual past keys and values are no longer stored.
```

{span .concept-label}`What:` Kernel linear attention replaces the exponential dot product with a similarity that **factors into query and key features**. {cite:p}`katharopoulos2020transformers`

{span .concept-label}`Why:`

- Even a sparse selector can scan every old key.
- A factored kernel combines keys and values **before** the next query arrives. One fixed-size recurrent state replaces the growing KV cache.
- The state mixes associations together. It cannot keep an independent record of every past token indefinitely.

{span .concept-label}`How:` Let $\phi$ map queries and keys to $f$ nonnegative features, for example elementwise [ELU](../dl/basics/activation.md#elu) plus one. Start both running sums at zero.

1. Add the outer product of the width-$d_v$ value $\mathbf v_t$ and key features $\phi(\mathbf k_t)$ to the matrix $B_t\in\mathbb R^{d_v\times f}$.
2. Add the same key features to the vector $\mathbf z_t\in\mathbb R^f$.
3. Read both sums with $\phi(\mathbf q_t)$ and divide. The denominator must be positive.

$$
\begin{aligned}
B_t&=B_{t-1}+\mathbf v_t\phi(\mathbf k_t)^\top,\\
\mathbf z_t&=\mathbf z_{t-1}+\phi(\mathbf k_t),\\
\mathbf o_t&=\frac{B_t\phi(\mathbf q_t)}
{\mathbf z_t^\top\phi(\mathbf q_t)}.
\end{aligned}
$$

For the toy row at *sleeps*:

- The query features $(1,1)$ have dot products $1,3,1$ with the three key features.
- Values $(0,10,5)$ give the final read $(10+25)/(2+3)=7$.
- The features were chosen to match [softmax](#scaled-dot-product-attention) on this row. **Changing the kernel generally changes the answer.**

At fixed width the work grows linearly with sequence length:

- Training can compute pairs within fixed-size chunks in parallel and pass the state between chunks.
- Recurrent evaluation costs $O(mfd_v)$ over $m$ tokens, with $f(d_v+1)$ state elements per head.

:::{note} Q&A
:class: dropdown

**When does a constant-size read cost less arithmetic?**

Ignore projections, feature maps and normalization. With feature width $f=d_k$:

- Writing and reading the matrix costs roughly $2d_kd_v$ multiply–accumulates per token.
- Dense attention over $t$ cached tokens costs roughly $t(d_k+d_v)$ for dot products and value mixing.

The counts match at

$$
t=\frac{2d_kd_v}{d_k+d_v}.
$$

Equal widths of 64 give a crossover at 64 tokens; widths of 128 give 128. The latency crossover also depends on kernel efficiency, batching and bytes moved per update.

**Does the smaller arithmetic count guarantee a smaller cache?**

No. For eight heads with $f=d_k=d_v=64$:

- The recurrent states hold $8\cdot64\cdot65=33{,}280$ scalars.
- GQA with two KV heads stores $2(64+64)=256$ scalars per token. It reaches the same size at 130 tokens at equal precision.
- If the recurrent state uses FP32 and the cache uses FP16, the storage crossover moves to 260 tokens. Neither number is the 64-token arithmetic crossover.
:::

:::{tip} Derivation · Moving the query outside the history sum
:class: dropdown

1. **Factor the score.** Set $u_{tj}=\phi(\mathbf k_j)^\top\phi(\mathbf q_t)$. The normalized read is $\sum_{j\le t}u_{tj}\mathbf v_j/\sum_{j\le t}u_{tj}$.
2. **Collect outer products.** The current query is independent of the summation index:

   $$
   \begin{aligned}
   \sum_{j\le t}\mathbf v_j u_{tj}
   &=\left(\sum_{j\le t}\mathbf v_j\phi(\mathbf k_j)^\top\right)\phi(\mathbf q_t)\\
   &=B_t\phi(\mathbf q_t).
   \end{aligned}
   $$

3. **Collect the normalizer** in the same way:

   $$
   \begin{aligned}
   \sum_{j\le t}u_{tj}
   &=\left(\sum_{j\le t}\phi(\mathbf k_j)\right)^\top\phi(\mathbf q_t)\\
   &=\mathbf z_t^\top\phi(\mathbf q_t).
   \end{aligned}
   $$

   Both sums extend by one term each step. Normalization is still possible; the key change is that the kernel admits a finite feature factorization.
:::

&nbsp;

(gated-deltanet)=
### Gated DeltaNet

```{figure} ../images/nlp-attn/gated-deltanet.svg
:alt: Decaying the state (10, 25) by 0.8 gives (8, 20). Correcting the first coordinate halfway toward 4 gives (6, 20).
:width: 100%

Decay affects both coordinates. A write along the first basis vector leaves the second coordinate at its decayed value.
```

{span .concept-label}`What:` Gated DeltaNet combines **global decay** with a **key-specific correction** to a recurrent matrix state. {cite:p}`yang2024gated`

{span .concept-label}`Why:` Adding a new value to an old one does not replace it.

- Decay weakens stale associations across the whole state.
- The delta update corrects the value read along one key without changing perpendicular directions.

{span .concept-label}`How:` Let $B_{t-1}\in\mathbb R^{d_v\times d_k}$ be the old state. The decay and write gates $\alpha_t,\beta_t\in(0,1)$ are learned functions of the input.

1. Decay the state to obtain $C_t$.
2. Read $C_t$ with the unit key $\mathbf k_t$ of width $d_k$. Subtract the read from the target value $\mathbf v_t$ of width $d_v$.
3. Write a fraction $\beta_t$ of this error along the key.
4. Read the updated state with the unit query $\mathbf q_t$ of width $d_k$. There is no separate normalizer as in kernel linear attention.

$$
\begin{aligned}
C_t&=\alpha_t B_{t-1},\\
\boldsymbol\delta_t&=\mathbf v_t-C_t\mathbf k_t,\\
B_t&=C_t+\beta_t\boldsymbol\delta_t\mathbf k_t^\top,\\
\mathbf o_t&=B_t\mathbf q_t.
\end{aligned}
$$

For the row $(10,25)$:

1. Decay by $\alpha_t=0.8$ to get $(8,20)$.
2. The key $(1,0)^\top$ reads 8. A target of 4 gives an error of $4-8=-4$.
3. With $\beta_t=0.5$, add $0.5(-4)=-2$ to just the first entry. The new row is $(6,20)$.

Removing one mechanism at a time gives two related updates:

- Setting $\alpha_t=1$ recovers DeltaNet without decay.
- Dropping the subtraction in $\boldsymbol\delta_t$ and absorbing $\beta_t$ into the value gives the gated additive recurrence underlying [Mamba-2](ssm.md#mamba-2).

:::{note} Q&A
:class: dropdown

**Can updating one key corrupt another even if both are normalized?**

Yes. For another unit key $\mathbf u$, the change relative to the decayed state is

$$
(B_t-C_t)\mathbf u
=\beta_t\boldsymbol\delta_t(\mathbf k_t^\top\mathbf u).
$$

- Orthogonal keys have no interference from this write.
- If their dot product is $0.5$, the other key receives half the correction. In the example, its read decreases by 1.
- Nearly parallel keys receive nearly the same correction. Normalization controls length, not separation.
:::

:::{tip} Derivation · What does a unit key protect?
:class: dropdown

1. **Separate old state and new information.** Suppress time indices and let $I$ be the $d_k$-dimensional identity:

   $$
   B=C(I-\beta\mathbf k\mathbf k^\top)
   +\beta\mathbf v\mathbf k^\top.
   $$

2. **Read along the key.** If $\|\mathbf k\|_2=1$, then

   $$
   B\mathbf k=(1-\beta)C\mathbf k+\beta\mathbf v.
   $$

   This interpolates between the old read after decay and the new value. For any $\mathbf u$ perpendicular to $\mathbf k$, both correction terms vanish and $B\mathbf u=C\mathbf u$.

3. **Check stability.** Without normalization the old-state factor along the key is $1-\beta\|\mathbf k\|_2^2$ before decay. Its magnitude can exceed one.
4. A unit key keeps that factor in $(0,1)$ and the perpendicular factors at one. This bounds the transition of the old state, not the size of new writes.
:::

&nbsp;

(hybrid-stack)=
### Hybrid Stack

```{figure} ../images/nlp-attn/hybrid-stack.svg
:alt: Qwen3-Next repeats three fixed-state Gated DeltaNet layers followed by one full attention layer twelve times. Of 48 layers, 36 hold fixed states and 12 hold growing KV caches.
:width: 100%

Only every fourth layer in this stack adds another history that grows with the sequence length.
```

{span .concept-label}`What:` A hybrid stack interleaves **fixed-state recurrent layers** with **full-attention layers**.

{span .concept-label}`Why:`

- Enlarging a recurrent matrix costs more to read and write at every step.
- A full layer can retrieve a distant detail and write it into the shared residual stream.
- Later recurrent layers can use that detail without keeping their own copies of the entire history.

{span .concept-label}`How:` Repeat a block of $a$ recurrent layers and one full layer $b$ times. At sequence length $m$:

- Each recurrent layer holds $s$ state scalars, for $bas$ fixed scalars.
- Each full layer holds $c$ KV scalars per token, for $bmc$ scalars that grow with context.

$$
\text{Total state in scalars}=b(as+mc).
$$

Compared with $b(a+1)$ identical full layers, the growing term shrinks to $1/(a+1)$ of its former size. The [cache saving](infer/cache.md#hybrid-attention) does not make the whole stack linear: even a few quadratic layers can dominate [prefill](infer/cache.md#prefill) for long prompts.

Two models use three recurrent layers per full-attention layer:

- Qwen3-Next has 12 blocks of four layers: 36 fixed states and 12 growing caches. Its full-attention gate scales the head output before the output projection, unlike the gates that update a recurrent state.
- Kimi Linear uses Kimi Delta Attention, with finer-grained decay than Gated DeltaNet.
- The Kimi Linear authors report up to 75% less KV cache and up to $6\times$ decoding throughput at a million-token context compared with their full-MLA baseline.

:::{dropdown} Table · Recurrent layers per full-attention layer

| Model | Recurrent layer | Full layer | Ratio |
|:--|:--|:--|:--|
| MiniMax-Text-01 {cite:p}`minimax2025minimax01` | Lightning Attention | Softmax attention | 7:1 |
| Qwen3-Next {cite:p}`qwenteam2025qwen3next` | [Gated DeltaNet](#gated-deltanet) | Gated softmax attention | 3:1 |
| Kimi Linear {cite:p}`team2025kimi` | Kimi Delta Attention | [MLA](infer/cache.md#mla) | 3:1 |
:::

:::{note} Q&A
:class: dropdown

**Does a 3:1 hybrid save 75% of total state memory at every length?**

No. At equal precision, compare one block with four full layers of the same KV width:

- The full stack stores $4mc$ scalars per block. The hybrid stores $3s+mc$.
- The hybrid saves memory only when $m>s/c$. At $m=2s/c$ it saves $1-(3s+2s)/(8s)=37.5\%$.
- The saving approaches 75% as $m$ grows. Neither the fixed state nor unrelated allocations, such as model weights, shrink by that percentage.

**How would you choose the spacing of full layers?**

Compare variants at matched training budgets. Measure retrieval accuracy as a function of evidence distance, not just average perplexity. Report prefill latency, decode throughput and state bytes separately across the intended context lengths and batch sizes.
:::
