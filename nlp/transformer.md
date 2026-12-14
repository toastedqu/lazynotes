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
# Transformer

:::{div}
:class: handbook-index

[Architecture](#architecture) · [Input](#input) · [Sub-layers](#sub-layers) · [Encoder](#encoder) · [Decoder](#decoder) · [Output](#output) · [Training](#training) · [Inference](#inference)
:::

```{figure} ../images/nlp-transformer/translation.svg
:alt: The encoder reads all of Le chat dort. Given The cat, the decoder can consult dort before choosing between sleeps, runs and purrs.
:width: 100%

*The cat* has many plausible continuations. The French verb *dort* tells the decoder which one translates the source.
```

{span .concept-label}`What:` The original Transformer translates one sequence into another using **attention instead of recurrence**. {cite:p}`vaswani2017attention`

{span .concept-label}`Why:` The source and target have different visibility rules:

- The last French word, *dort*, is available even when predicting the **first** English word.
- When predicting *sleeps*, the model may read *The cat* but must not see the English answer.

{span .concept-label}`How:`

1. The **encoder** reads the entire source $x$ once.
2. The **decoder** uses the encoded source and target prefix $y_{<t}$ to predict $y_t$.
3. Multiply the conditional probabilities for all $m$ target tokens, including the end marker:

$$
P(y\mid x)=\prod_{t=1}^{m}P(y_t\mid y_{<t},x).
$$

The third factor is $P(\text{sleeps}\mid\text{The cat},x)$. The toy examples use one token per word unless a split is shown.

&nbsp;

## Architecture

```{figure} ../images/nlp-transformer/stacks.svg
:alt: Six encoder layers each apply self-attention and a feed-forward network. All six decoder layers read the final encoder memory between masked self-attention and their feed-forward network. Each sub-layer has Add and Norm.
:width: 100%

The arrow between stacks carries the **top encoder output** to every decoder layer. Encoder layer 3 does not feed decoder layer 3 directly.
```

{span .concept-label}`What:` Two stacks of six layers. Each layer keeps **one row per token** and a fixed row width $d$, even when an internal computation changes width.

{span .concept-label}`Why:` How far must information travel from the first token to the last?

- A [recurrent layer](../dl/basics/module.md#rnn) passes it through all intervening states.
- Full self-attention connects the pair in **one layer**, at the cost of scoring every allowed pair.

{span .concept-label}`How:` In the base model, $d=512$. Omit the batch axis and use the four target inputs *start, The, cat, sleeps*.

1. Encode three source tokens into memory $Z\in\mathbb R^{3\times512}$, one row per token.
2. Each decoder [cross-attention](attn.md#cross-attention) head scores four target rows against three source rows. Its $4\times3$ scores produce **four** weighted sums.
3. Project each target row to one score per vocabulary entry. During training, the four rows predict *The, cat, sleeps, end* together.

Two later families keep different parts of this architecture:

- [BERT](models.md#bert) keeps the **bidirectional encoder**.
- [GPT](models.md#gpt) keeps the **causal decoder** but removes the separate source stack and its cross-attention.

:::{dropdown} Table · Original configurations and translation results

| Quantity | Base | Big |
|:--|--:|--:|
| Width $d$ | 512 | 1,024 |
| Feed-forward width $d_{\rm ff}$ | 2,048 | 4,096 |
| Heads × width per head | 8 × 64 | 16 × 64 |
| Dropout, English–German | 0.1 | 0.3 |
| Updates | 100,000 | 300,000 |
| Training on 8 P100s | 12 h | 3.5 days |
| Reported parameters | 65 M | 213 M |
| WMT14 English–German, BLEU | 27.3 | 28.4 |
| WMT14 English–French, BLEU | 38.1 | 41.8 |

BLEU measures overlap with reference translations. The English–French big model used dropout 0.1. Its score is 41.8 in Table 2 and the abstract, but 41.0 in the results prose. {cite:p}`vaswani2017attention`
:::

:::{dropdown} Table · How far information travels in a sequence of length $n$

| Mixing operation | Work per layer | Longest path |
|:--|:--|:--|
| Full attention | $O(n^2d)$ | $O(1)$ |
| Recurrent update | $O(nd^2)$ | $O(n)$ |
| Dense convolution, width $k$ | $O(knd^2)$ | $O(n/k)$ |
| Local attention, radius $r$ | $O(nrd)$ | $O(n/r)$ |

Only the recurrent update requires $n$ successive position updates within the layer. The convolution assumes contiguous kernels of width $k\ge2$; exponentially increasing dilation can reduce its path to $O(\log_k n)$. Attention costs here exclude projections.
:::

:::{dropdown} Table · What changes in a Llama 3–style decoder?

| Component | 2017 base | Llama 3 style |
|:--|:--|:--|
| Normalization | Post-LayerNorm | Pre-[RMSNorm](../dl/basics/module.md#rmsnorm) |
| Order | Add sinusoids at input | Rotate queries and keys with [RoPE](pos.md#rope) |
| Attention | Separate keys and values per head | [Grouped queries](attn.md#head-sharing) |
| Feed-forward | Two matrices, ReLU | Three matrices, [SwiGLU](models.md#swiglu) |
| Vocabulary | Three uses of one table | Separate input and output weights |

Three gated matrices of inner width $8d/3$ cost as much as two of width $4d$. This is a **budget comparison**, not a rule for choosing the actual width. {cite:p}`grattafiori2024llama,shazeer2020glu`
:::

:::{note} Q&A
:class: dropdown

**Is attention cheaper than recurrence whenever $n<d$?**

Only the **mixing** comparison gives $n^2d<nd^2$. Full self-attention also projects queries, keys, values and outputs. Counting multiply–accumulates gives approximately

$$
4nd^2+2n^2d.
$$

The pairwise products overtake the attention projections at $n>2d$. The comparison with recurrence depends on the cell: a simple width-$d$ RNN with width-$d$ inputs spends about $2nd^2$ multiply–accumulates on its input and recurrent projections.

- [FlashAttention](attn.md#flashattention) changes how those products move through memory.
- [Sparse attention](attn.md#sparse-attention) changes which products are computed.

**The source length doubles but the target length stays fixed. Which attention costs grow fourfold?**

At fixed width, count query–key pairs per head for $n$ source and $m$ target tokens:

- Encoder self-attention: $n^2\to4n^2$.
- Cross-attention: $mn\to2mn$.
- Causal decoder self-attention: $m(m+1)/2$, unchanged.

This is a count of pairs, not a prediction of total runtime. Projections and feed-forward layers scale linearly with their input length.
:::

:::{tip} Derivation · Where the base model spends its parameters
:class: dropdown

Count weight matrices only. Let $V$ be the vocabulary size.

1. **One attention module.** Across all heads, each query, key and value projection maps $d$ features to $d$. The output projection does the same:

   $$
   A=3d^2+d^2=4d^2=1{,}048{,}576.
   $$

2. **One feed-forward network.** Expand and project back:

   $$
   F=2dd_{\rm ff}=8d^2=2{,}097{,}152.
   $$

   The FFN owns $F/(A+F)=2/3$ of an encoder layer's matrix weights.

3. **Two stacks.** The decoder has one extra attention module per layer:

   $$
   6(A+F)+6(2A+F)=44{,}040{,}192.
   $$

4. **One shared vocabulary matrix.** For $V=37{,}000$,

   $$
   44{,}040{,}192+Vd=62{,}984{,}192.
   $$

   This estimate uses an approximate vocabulary and omits biases and normalization parameters. It is not an exact reconstruction of the reported 65 M.
:::

&nbsp;

## Input

```{figure} ../images/nlp-transformer/input-sum.svg
:alt: At zero-based position 1 the four scaled token features for chat are 1, 0, minus 1, 1. Adding the position features gives 1.84, 0.54, minus 0.99, 2.00 before dropout.
:width: 100%

Token identity and position share the same four coordinates here. Adding them keeps the row width at four.
```

{span .concept-label}`What:` The bottom of each stack converts a sequence of token IDs into a matrix of **position-dependent vectors**.

{span .concept-label}`Why:` Two occurrences of *chat* share a vocabulary ID. The ID tells the model **which** token it received, but not **where** it appeared.

{span .concept-label}`How:` Let $u_i$ be the ID at zero-based position $i$, $E_{u_i}$ its learned row of width $d$, and $p_i$ the position vector. Both stacks start with

$$
H^{(0)}_i=\operatorname{Dropout}\big(\sqrt d\,E_{u_i}+p_i\big).
$$

- The encoder receives the source as written: *Le, chat, dort*.
- The decoder receives a **shifted** target: *start, The, cat, sleeps*.

&nbsp;

### Tokenization

{span .concept-label}`What:` [Tokenization](token.md#pipeline) segments text and assigns each piece an integer from a fixed vocabulary.

{span .concept-label}`Why:` Subwords can represent a word missing from the vocabulary if the tokenizer can encode all its pieces.

{span .concept-label}`How:` Suppose *chat* is ID 2 and the suffix *s* is ID 4.

- *chat* occupies one position: $(2)$.
- *chats* occupies two: $(2,4)$. One extra letter adds an attention position without adding an embedding row.

The English–German model shared about 37,000 [BPE](token.md#bpe) entries, enabling [three-way weight tying](#weight-tying). English–French used 32,000 [WordPiece](token.md#wordpiece) entries. {cite:p}`vaswani2017attention,sennrich2016neural`

:::{note} Q&A
:class: dropdown

**A new tokenizer reduces the token count by 20% but doubles the vocabulary. Is inference cheaper?**

- For the same text, dense prefill attention has roughly $0.8^2=0.64$ times as many pairs. Per-token work in the stack runs on 20% fewer positions.
- A full vocabulary projection now scores twice as many entries per output position.
- Measure latency on the same text and generation task. Tokens per second alone compares different units.
:::

&nbsp;

### Token Embedding

```{figure} ../images/nlp-transformer/lookup.svg
:alt: ID 2 selects the chat row, 0.5, 0, minus 0.5, 0.5. Scaling by the square root of four gives 1, 0, minus 1, 1.
:width: 100%

Changing the ID selects a different row. It does not multiply the features by the ID.
```

{span .concept-label}`What:` A learned [embedding](../dl/basics/module.md#embedding) gives each token a row in $E\in\mathbb R^{V\times d}$, with $V$ entries and $d$ features per entry.

{span .concept-label}`Why:` IDs are arbitrary. Token 2 need not resemble token 3 any more than token 900. Learned vectors can express similarity.

{span .concept-label}`How:` For token ID $u$, a lookup is equivalent to multiplying by its one-hot column $e_u$ transposed:

$$
x=\sqrt d\,e_u^\top E=\sqrt d\,E_u.
$$

1. Select row $E_u$ without materializing the one-hot vector.
2. Multiply by $\sqrt d$. If entries start with standard deviation $1/\sqrt d$, this brings it to 1, comparable to the bounded position signal.

The 2017 model uses this scale on **input**. Other initializations need not use it.

&nbsp;

#### Weight Tying

```{figure} ../images/nlp-transformer/tying.svg
:alt: Source chat and target cat look up rows in one table. At output, the state 2, 0, 1, 0 scores the sleeps row 0.5, 0, 1, 0 by dot product, giving 2.
:width: 100%

On input, an ID selects one row. On output, every row competes to match the decoder state.
```

{span .concept-label}`What:` **Weight tying** reuses the same parameters for the source lookup, target lookup and final vocabulary projection. {cite:p}`press2017using,vaswani2017attention`

{span .concept-label}`Why:` Each untied matrix stores $Vd$ numbers for vocabulary size $V$ and width $d$.

- Sharing all three saves $2Vd$, or **37.9 million** weights at $V=37{,}000$, $d=512$.
- The three roles can no longer specialize independently. All three contribute gradients to the same matrix.

{span .concept-label}`How:` The same matrix $E$ serves two roles:

- **Input.** Both the encoder and decoder look up a token row and multiply it by $\sqrt d$.
- **Output.** A decoder row $h$ scores candidate $v$ by $z_v=hE_v^\top$, **without** the input factor $\sqrt d$. For *sleeps* the dot product is $2(0.5)+1(1)=2$.

:::{note} Q&A
:class: dropdown

**The source and target vocabularies have the same size but different IDs. Which weights can you tie?**

Tie the target lookup to the output if the target rows align and widths match. Sharing with the source by row index would couple unrelated tokens. Align the IDs first or keep a separate source table.

**Can a token absent from a batch still get a gradient?**

Yes. For a hard target $y$, the output contribution to row $v$ is $(p_v-\mathbf 1[v=y])h$. Even an unused input row gets a contribution $p_vh$ through the full softmax when it is not the target.
:::

&nbsp;

### Positional Encoding

```{figure} ../images/nlp-transformer/position.svg
:alt: For positions 0, 1 and 2 the first sinusoidal pair turns by one radian per token. A second pair for width four turns by only 0.01 radians per token.
:width: 100%

Each pair is a clock. One token advances the fast clock by one radian and the slow clock by 0.01 radians in this four-feature example.
```

{span .concept-label}`What:` A [sinusoidal encoding](pos.md#sinusoidal) assigns each position a fixed vector of sines and cosines at different frequencies.

{span .concept-label}`Why:` Without a position signal, swapping two words in a bidirectional encoder just swaps their output rows. The decoder could not distinguish *dog bites man* from *man bites dog* by reading those rows.

{span .concept-label}`How:` For even width $d$, position $i$ and pair index $j=0,\ldots,d/2-1$, set $\omega_j=10000^{-2j/d}$:

$$
(p_{i,2j},p_{i,2j+1})=(\sin(i\omega_j),\cos(i\omega_j)).
$$

At $d=4$, *chat* at position 1 gets $(\sin 1,\cos 1,\sin 0.01,\cos 0.01)$. Adding its scaled embedding gives the [input row](#input).

- A learned position table gave similar English–German development BLEU (25.7 vs. 25.8).
- Fixed sinusoids are defined beyond the training range. That alone does not guarantee good extrapolation.

:::{tip} Derivation · A fixed shift is a linear map
:class: dropdown

1. **Isolate a pair.** Write $\theta=i\omega_j$ and $\delta=k\omega_j$ for a shift of $k$ positions.

2. **Expand the shifted angles.**

   $$
   \begin{aligned}
   \sin(\theta+\delta)&=\sin\theta\cos\delta+\cos\theta\sin\delta,\\
   \cos(\theta+\delta)&=\cos\theta\cos\delta-\sin\theta\sin\delta.
   \end{aligned}
   $$

3. **Collect the coefficients.**

   $$
   \begin{bmatrix}\sin(\theta+\delta)\\\cos(\theta+\delta)\end{bmatrix}
   =
   \begin{bmatrix}\cos\delta&\sin\delta\\-\sin\delta&\cos\delta\end{bmatrix}
   \begin{bmatrix}\sin\theta\\\cos\theta\end{bmatrix}.
   $$

   The matrix depends on the offset and frequency, **not** the starting position. Stacking the pairwise maps gives a block-diagonal map for the full vector.
:::

&nbsp;

## Sub-Layers

```{figure} ../images/nlp-transformer/mixing.svg
:alt: On a three-token feature grid an attention update to chat reads rows from Le, chat and dort. The feed-forward update reads only features in the chat row. A residual adds corresponding cells.
:width: 100%

Attention can bring information from *dort* into *chat*. The feed-forward network can transform what arrived, but cannot fetch another row.
```

{span .concept-label}`What:` A Transformer layer alternates **communication between positions** and **computation within each position**. A residual connection surrounds each operation separately.

{span .concept-label}`Why:` A source word may change the meaning of another word. After the words exchange information, the model also needs a nonlinear function to combine the features now present at each word.

{span .concept-label}`How:` For $n$ token rows of width $d$, both operations return an $n\times d$ matrix. They differ in which inputs can affect output row $i$:

- **Attention:** $\sum_j a_{ij}v_j$, where $a_{ij}$ weights the value vector $v_j$ at each accessible position $j$.
- **Feed-forward:** $f(h_i)$, where the same nonlinear function acts on each row $h_i$ separately.
- **Residual:** add each update to its matching input row, then normalize. The width must match even if the operation uses a wider internal representation.

&nbsp;

### Multi-Head Attention

```{figure} ../images/nlp-transformer/heads.svg
:alt: At the same target position two illustrative cross-attention heads allocate 10, 20, 70 percent and 10, 80, 10 percent to Le, chat and dort respectively.
:width: 100%

One head reads mostly the verb; another reads mostly the subject. Their outputs stay separate until the output projection.
```

{span .concept-label}`What:` [Multi-head attention](attn.md#multi-head-attention) computes several independently weighted combinations of token values for the same query position.

{span .concept-label}`Why:` One head uses one set of weights for all its value coordinates. Separate heads can read the subject and verb differently without a fixed grammatical assignment.

{span .concept-label}`How:` Each head $r$ uses three $512\times64$ projections in the base model:

- The requesting rows $H$ supply queries $Q_r=HW^Q_r$.
- The rows available to read, $S$, supply keys $K_r=SW^K_r$ and values $V_r=SW^V_r$.

$$
\begin{aligned}
A_r&=\operatorname{softmax}_{\rm row}
\left(\frac{Q_rK_r^\top}{\sqrt{64}}+M\right),\\
B_r&=A_rV_r,\\
\operatorname{MHA}(H,S)&=[B_1\,\cdots\,B_8]W^O.
\end{aligned}
$$

1. [Scale](attn.md#scaled-dot-product-attention) the dot products to control their variance. The mask $M$ adds $0$ to legal scores and $-\infty$ to blocked ones, including padding keys.
2. Normalize each row and use its weights to mix the values.
3. Concatenate eight 64-feature outputs. $W^O\in\mathbb R^{512\times512}$ mixes the resulting 512 features.

:::{dropdown} Table · The same operation in three places

| Use | Query rows | Keys and values |
|:--|:--|:--|
| Encoder self-attention | Source | All source rows |
| Decoder self-attention | Target | Current and earlier **input** rows |
| Decoder cross-attention | Target after self-attention | All encoder memory rows |

Holding the total head width fixed, the paper reports development BLEU of 24.9, 25.8 and 25.4 for 1, 8 and 32 heads. More heads also mean narrower heads. {cite:p}`vaswani2017attention`
:::

&nbsp;

### Position-wise FFN

```{figure} ../images/nlp-transformer/ffn.svg
:alt: The rows for Le, chat and dort each expand from 512 to 2048 features, pass through ReLU and contract to 512. No arrows cross rows.
:width: 100%

The middle of the network is four times wider, not four times longer. Three tokens enter and three leave.
```

{span .concept-label}`What:` A **feed-forward network** (FFN) is a two-layer perceptron shared across positions within a layer. Different layers have different parameters.

{span .concept-label}`Why:` The FFN can activate a feature for a particular combination of context clues. Without a nonlinearity, the two affine maps would reduce to one.

{span .concept-label}`How:` For one row $h\in\mathbb R^d$, the original FFN uses [ReLU](../dl/basics/activation.md#relu):

$$
\operatorname{FFN}(h)=\max(0,hW_1+b_1)W_2+b_2.
$$

1. Expand $512\to2048$ with $W_1$ and add $b_1$.
2. Set negative activations to zero.
3. Project $2048\to512$ with $W_2$ and add $b_2$ so the result fits the residual stream.

:::{note} Q&A
:class: dropdown

**Can two convolutions replace the FFN without changing the result?**

Yes. Use two width-one convolutions with the same channel weights and biases, and a ReLU between them. A wider kernel would mix neighboring positions.

**What does doubling the inner width buy and cost?**

- Both matrix sizes and the intermediate activation count double. The output width stays fixed.
- The paper reports 25.4, 25.8 and 26.2 development BLEU for widths 1,024, 2,048 and 4,096. The factor of four was an empirical choice. {cite:p}`vaswani2017attention`
:::

&nbsp;

### Add & Norm

```{figure} ../images/nlp-transformer/residual.svg
:alt: An input row 1, 2, 1, 0 bypasses the sub-layer. Adding the update 2, 1, 0, 1 gives 3, 3, 1, 1. Post-layer normalization yields approximately 1, 1, minus 1, minus 1.
:width: 100%

The shortcut bypasses the sub-layer, **not** the normalization. Both branches contribute to the mean and variance of the sum.
```

{span .concept-label}`What:` In the original **Post-LN** block, add the sub-layer update to its input, then apply [LayerNorm](../dl/basics/module.md#layernorm).

{span .concept-label}`Why:` The two operations solve different problems:

- **Add.** A [residual connection](../dl/basics/module.md#residual-connection) lets a sub-layer modify a representation instead of rebuilding it.
- **Norm.** LayerNorm controls scale using the features of one token, without pooling statistics from unrelated sentences or padding.

{span .concept-label}`How:` Write $D$ for dropout, $F$ for a sub-layer and $H$ for its input. The ordering changes the path taken by the original signal:

$$
\begin{aligned}
\text{Post-LN: }&\operatorname{LN}\big(H+D(F(H))\big),\\
\text{Pre-LN: }&H+D\big(F(\operatorname{LN}(H))\big).
\end{aligned}
$$

In the figure the sum has mean 2 and variance 1. With unit gain, zero bias and negligible numerical stabilizer, subtracting 2 and dividing by 1 gives $(1,1,-1,-1)$.

:::{note} Q&A
:class: dropdown

**Why does normalization placement affect warmup?**

Ignoring dropout, let $J_F$ and $J_{\rm LN}$ denote the local Jacobians.

- Post-LN gives $J_{\rm LN}(I+J_F)$. Even the shortcut passes through normalization.
- [Pre-LN](models.md#pre-norm) gives $I+J_FJ_{\rm LN}$ and keeps a direct identity term.

{cite:t}`xiong2020layer` found large expected gradients near the output at initialization for Post-LN. Their Pre-LN models trained without [warmup](#lr-schedule). Other models may still need it.

**Would changing the batch size change the normalization of a fixed token vector?**

No. LayerNorm takes the mean and variance across that vector's features. A different batch can change the input to LayerNorm, but not its output for identical input and parameters.
:::

&nbsp;

## Encoder

```{figure} ../images/nlp-transformer/encoder.svg
:alt: Each of the three source tokens can attend to all three source tokens. Six layers retain three vectors, one each for Le, chat and dort, each with width 512.
:width: 100%

*Chat* starts as a vocabulary lookup. Its memory row can now contain information from both *Le* and *dort*.
```

{span .concept-label}`What:` The encoder maps $n$ source tokens to $n$ context-dependent vectors. **Bidirectional** means each source position may use both earlier and later source tokens.

{span .concept-label}`Why:` Different target words need different parts of the source. Keeping a row for each source position lets the decoder choose where to read at each step.

{span .concept-label}`How:` Start with the [input matrix](#input) $H$. Write $R(H,U)=\operatorname{LN}(H+\operatorname{Dropout}(U))$ for [Add & Norm](#add-norm). Each use has its own normalization parameters.

$$
\begin{aligned}
B&=R(H,\operatorname{MHA}(H,H)),\\
H'&=R(B,\operatorname{FFN}(B)).
\end{aligned}
$$

1. Gather source context into $B$ with full self-attention.
2. Transform each row of $B$ and pass $H'$ to the next layer.
3. After six layers, keep the output as **memory** $Z\in\mathbb R^{n\times d}$. All target positions and decoder layers read it.

:::{tip} Derivation · Why source order disappears without positions
:class: dropdown

Assume no positional signal, no padding and no dropout. Let $P$ permute the source rows.

1. **Permute the attention inputs.** Row-wise projections turn $PH$ into $PQ,PK,PV$. For scaled scores $L=QK^\top/\sqrt{d_k}$, where $d_k$ is the key width, the new scores are $PLP^\top$.

2. **Permute both axes.** Row softmax reorders with the rows and columns, and $P^\top P=I$:

   $$
   \operatorname{softmax}(PLP^\top)PV
   =P\operatorname{softmax}(L)V.
   $$

   Every other encoder operation acts row by row. Thus the full encoder is [permutation-equivariant](pos.md#permutation-equivariance): $Z$ becomes $PZ$.

3. **Hold the target queries fixed.** Cross-attention permutes only the **columns** of its score matrix $C$ and the rows of its source values $V_Z$:

   $$
   \operatorname{softmax}(CP^\top)PV_Z
   =\operatorname{softmax}(C)V_Z.
   $$

   The decoder therefore receives exactly the same readout. This argument does not apply to a causal self-attention mask that fixes an order.
:::

&nbsp;

## Decoder

```{figure} ../images/nlp-transformer/decoder.svg
:alt: The third prediction, sleeps, can read start, The and cat in the shifted input. The fourth input sleeps is blocked. All three French memory rows are visible.
:width: 100%

At the row predicting *sleeps*, the current input is *cat*. The correct answer sits one column to the right, behind the mask.
```

{span .concept-label}`What:` Each decoder layer combines a **causal** target representation with **unrestricted access to the source**.

{span .concept-label}`Why:` After *The cat*, the decoder can look up *dort* in the source memory. It must infer the English verb without copying it from the training labels.

{span .concept-label}`How:` For targets $y_1,\ldots,y_m$, feed $(\mathrm{start},y_1,\ldots,y_{m-1})$. Each layer updates the target rows $H$ using [Add & Norm](#add-norm), written $R$.

1. $B=R(H,\operatorname{MHA}_{\rm causal}(H,H))$. The [causal mask](attn.md#causal) lets row $t$ read target inputs $j\le t$.
2. $C=R(B,\operatorname{MHA}(B,Z))$. The updated target supplies queries. Each layer projects its own keys and values from encoder memory $Z$.
3. $H'=R(C,\operatorname{FFN}(C))$. Transform each row. Repeat with fresh weights through six layers.

{span .critical}`Shifting the labels and masking future inputs prevent different leaks.`

- **Mask only:** the answer $y_t$ is already in row $t$, including its residual path.
- **Shift only:** row $t$ can read $y_t$ from input row $t+1$ whenever that row exists.

:::{note} Q&A
:class: dropdown

**Training loss is almost zero, but generation fails. How would you test for target leakage?**

1. Disable dropout. Hold the source, sequence length and target prefix $y_{<t}$ fixed.
2. Replace $y_t$ and later tokens in the reference. Rebuild the decoder inputs and compare the logits predicting $y_t$.
3. A change beyond numerical noise means future labels affect the prediction. Inspect the shift and the mask at every layer. An unchanged result on one input does not prove the implementation correct.

**Could you remove the shift by masking the diagonal too?**

No. Masking attention cannot stop an unshifted answer from reaching its own prediction through the residual connection.
:::

&nbsp;

## Output

```{figure} ../images/nlp-transformer/readout.svg
:alt: In a three-choice example sleeps, runs and purrs have logits 2, 1 and 0. Softmax assigns them about 66.5, 24.5 and 9.0 percent.
:width: 100%

The score gap from *sleeps* to *runs* is one. Their probability ratio is therefore $e$, not two.
```

{span .concept-label}`What:` A vocabulary projection and [softmax](../dl/basics/activation.md#softmax) turn each final decoder state into a **distribution**, not a selected token.

{span .concept-label}`Why:` A width-512 row describes the context. It has no dedicated coordinate for *sleeps*. The projection compares that context with **every candidate** in a common space.

{span .concept-label}`How:` For row $h_t$ and [tied weights](#weight-tying) $E$, compute the logits $z=h_tE^\top$. Then

$$
P(y_t=v\mid y_{<t},x)=\frac{\exp z_v}{\sum_u\exp z_u}.
$$

With only three candidates, $P(\text{sleeps})=e^2/(e^2+e+1)\approx0.665$. A real vocabulary has many more terms in the denominator.

- [Training](#training) scores the known answer.
- [Decoding](infer/dec.md#greedy-search) selects a continuation.

:::{note} Q&A
:class: dropdown

**When can you skip softmax at inference?**

- For a greedy choice, $\arg\max_v z_v=\arg\max_v p_v$. Apply any masks or penalties first.
- For beam search, different prefixes have different normalizers. Comparing raw logits across prefixes can rank extensions incorrectly. Use log probabilities.
:::

&nbsp;

## Training

```{figure} ../images/nlp-transformer/parallel.svg
:alt: A single decoder pass takes start, The, cat and sleeps, aligned with the four labels The, cat, sleeps and end. The label for one column becomes the next column's input.
:width: 100%

All four correct prefixes are available before the pass starts. The model can make a mistake on *cat* and still train on *The cat*.
```

{span .concept-label}`What:` **Teacher forcing** supplies the reference prefix at each target position, rather than feeding back the model's choices.

{span .concept-label}`Why:` The chain rule requires conditional probabilities, not a sequence of sampled guesses. With the reference translation in hand, every conditional can be evaluated in parallel within a layer.

{span .concept-label}`How:` Group examples of similar lengths to limit padding. The original batches contained roughly 25,000 source and 25,000 target tokens. {cite:p}`vaswani2017attention`

1. Encode the sources and run the [shifted, masked decoder](#decoder) on the reference translations.
2. Compare every non-padding prediction with its target. Aggregate the losses and backpropagate through **both** stacks.
3. Update the parameters with [Adam](../dl/train/optim.md#adam-adaptive-moment-estimation). The schedule changes the step size; dropout changes the activations during training.

At inference, the next prefix includes the model's own mistakes. Training on correct prefixes alone leaves this **exposure bias**, also relevant to [supervised fine-tuning](post/sft.md#sft).

:::{note} Q&A
:class: dropdown

**Two workers average losses over 100 and 900 valid target tokens. How should their gradients combine?**

For a global token mean, weight the local mean gradients by $0.1$ and $0.9$. An unweighted mean gives each token on the first worker nine times the weight of one on the second.

**Why does masking padding in the loss not suffice?**

- Ignoring padded labels removes their direct loss terms. It does not stop real queries from reading padding keys.
- Mask those keys in encoder self-attention and cross-attention. With left padding, decoder self-attention can also see padding inside its causal window.
:::

&nbsp;

### Objective

```{figure} ../images/nlp-transformer/smoothing.svg
:alt: On sleeps, runs and purrs, the hard target is 100, 0, 0 percent. Smoothing gives 90, 5, 5 percent. The model currently predicts 66.5, 24.5, 9 percent.
:width: 100%

Smoothing changes the **training target**, not the model's current prediction. The correct answer still receives most of the mass.
```

{span .concept-label}`What:` Minimize token [cross-entropy](../ml/obj.md#cross-entropy) with **label smoothing**. The original Transformer used smoothing strength $\epsilon=0.1$.

{span .concept-label}`Why:` A hard target keeps rewarding a larger correct-class logit even when it already dominates. A smoothed target has a finite optimum for the logit differences.

{span .concept-label}`How:` Write $p_{t,v}$ for the predicted probability of token $v$ at position $t$. One convention spreads $\epsilon$ over the $V-1$ **other** tokens:

$$
\begin{aligned}
q_{t,v}&=\begin{cases}
1-\epsilon & v=y_t,\\
\epsilon/(V-1)&v\ne y_t,
\end{cases}\\
\mathcal L&=-\sum_{t\ \mathrm{not\ padding}}\sum_v q_{t,v}\log p_{t,v}.
\end{aligned}
$$

For the three [output logits](#output), the alternatives trail *sleeps* by 1 and 2.

- A hard target gives loss $-\log p_{\rm sleeps}\approx0.408$ nats.
- Moving $0.05$ mass to each alternative adds its share of the logit gap: $0.408+0.05(1)+0.05(2)\approx0.558$ nats.

The paper specifies the smoothing strength, not the redistribution formula.

:::{note} Q&A
:class: dropdown

**How can perplexity worsen while translation improves?**

- Perplexity rewards a high probability on the exact reference tokens. Smoothing can reduce that probability without changing the top token.
- BLEU evaluates the selected translation. Better sequence choices elsewhere can improve BLEU despite worse perplexity.

On English–German development data, smoothing changed per-subword perplexity from 4.67 to 4.92 and BLEU from 25.3 to 25.8. {cite:p}`vaswani2017attention`

**Two libraries use smoothing 0.1 but disagree on three classes. Which targets would you check?**

- Spreading mass over wrong classes gives $(0.9,0.05,0.05)$.
- [Mixing with a uniform distribution](../ml/obj.md#label-smoothing) gives the correct class $1-\epsilon+\epsilon/V\approx0.933$ and the others about $0.033$ each. The difference is tiny for 37,000 classes.
:::

&nbsp;

### LR Schedule

```{figure} ../images/nlp-transformer/schedule.svg
:alt: At width 512 the learning rate rises linearly to 0.000699 at step 4000 and falls to half that value at step 16000. It also passes half height at step 2000.
:width: 100%

Half the peak occurs twice: halfway through warmup and at **four times** the warmup length.
```

{span .concept-label}`What:` The original learning rate rises linearly for 4,000 updates and then decays as the inverse square root of the step number.

{span .concept-label}`Why:` [Warmup](../dl/train/schedule.md#warmup) limits early updates when a [Post-LN](#add-norm) stack can have large gradients. Later decay reduces the step size without requiring a fixed end date.

{span .concept-label}`How:` For model width $d$, step $s\ge1$ and warmup length $w=4000$, [Adam](../dl/train/optim.md#adam-adaptive-moment-estimation) uses $(\beta_1,\beta_2,\epsilon)=(0.9,0.98,10^{-9})$ and

$$
\eta_s=d^{-1/2}\min(s\,w^{-3/2},s^{-1/2}).
$$

- At $s=w$ the two terms meet. The peak is $\eta_w=1/\sqrt{dw}\approx6.99\times10^{-4}$ for width 512.
- After warmup, $\eta_s/\eta_w=\sqrt{w/s}$. Quadrupling the step number halves the rate.
- Doubling the width divides the entire curve by $\sqrt2$.

:::{note} Q&A
:class: dropdown

**You accumulate gradients over eight microbatches. What happens if the scheduler advances on every microbatch?**

It reaches step 4,000 after only 500 optimizer updates. If the schedule is defined in updates, increment its counter only when the optimizer takes a step.
:::

&nbsp;

### Residual Dropout

```{figure} ../images/nlp-transformer/dropout.svg
:alt: Training drops the third coordinate of an update and divides the survivors by 0.9. The update becomes 2, 1, 0, 1. The skip path still contributes 1 at the dropped coordinate.
:width: 100%

Dropping the third update does not erase the third input feature. The shortcut carries it into the sum.
```

{span .concept-label}`What:` Apply [dropout](../dl/basics/module.md#dropout) to the **update branch** before residual addition. The original model also drops features of the token-plus-position sum at both stack inputs.

{span .concept-label}`Why:` Varying which features are available discourages reliance on a particular combination. In the original English–German development ablation, removing dropout lowered BLEU from 25.8 to 24.6. {cite:p}`vaswani2017attention`

{span .concept-label}`How:` For one update coordinate $u$, draw a keep indicator $b\sim\operatorname{Bernoulli}(1-p)$ during training. Inverted dropout gives

$$
D(u)=\frac{bu}{1-p},\qquad \mathbb E[D(u)\mid u]=u.
$$

- During training with $p=0.1$, a retained $1.8$ becomes $2$ and a dropped $-0.9$ becomes $0$. The vector enters [Add & Norm](#add-norm).
- At inference, use $D(u)=u$ without rescaling.

&nbsp;

## Inference

```{figure} ../images/nlp-transformer/reuse.svg
:alt: One set of source keys and values is reused for four predictions. The target cache grows from start alone to start, The, cat and sleeps.
:width: 100%

The source never changes. On each live target path only one new input row needs a new key and value per self-attention layer.
```

{span .concept-label}`What:` Inference uses the model's own prefix to generate a translation. The encoder runs once; the decoder runs again for each new prediction along a path.

{span .concept-label}`Why:` Unlike [teacher forcing](#training), generation cannot supply *The cat* before choosing *cat*. But choosing it does not change what the earlier causal rows could see.

{span .concept-label}`How:` Cache the two kinds of [keys and values](infer/cache.md#kv-cache) separately for each decoder layer:

- **Cross-attention:** project the encoder memory $Z$ once. Its $n$ source rows remain fixed.
- **Self-attention:** append the new target input's key and value. At step $t$, including the start marker, the cache holds $t$ rows per active path.

The current query still reads the relevant past keys and values. {span .critical}`Caching removes repeated projections of old rows, not the dependence on previous tokens.`

:::{note} Q&A
:class: dropdown

**Two beams exchange rank. Which state follows the beam, and which can stay shared?**

- Reindex each layer's target cache by the selected **parent** beam. If two children share a parent, both need its history before their new tokens diverge.
- The source memory and projected cross-attention keys and values can stay shared for beams translating the same source.

**How would you catch a cache index error without relying on the generated sentence?**

Replay a fixed prefix in evaluation mode with and without caching. Compare the next-token logits at every step, including after a beam reorder. Equal greedy tokens can hide different logits.
:::

&nbsp;

### Autoregressive Decoding

```{figure} ../images/nlp-transformer/branches.svg
:alt: Two illustrative continuations of The cat have raw log scores minus 1.20 for sleeps end and minus 1.25 for is asleep end. Length normalization reverses their ranking.
:width: 100%

The shorter translation has higher probability. With a length penalty, the longer translation can have the better search score.
```

{span .concept-label}`What:` **Autoregressive decoding** extends a target prefix one token at a time. [Beam search](infer/dec.md#beam-search) keeps several candidate prefixes alive.

{span .concept-label}`Why:` A high-probability next token can lead to poor continuations. Raw sequence log probabilities also accumulate nonpositive terms, which can favor early stopping.

{span .concept-label}`How:` The original Transformer used beam width 4 and a GNMT-style length penalty with $\alpha=0.6$. {cite:p}`vaswani2017attention,wu2016google`

1. Begin with a start marker and extend the live prefixes.
2. Retain the best prefixes under the search rule. Set aside completed candidates when they emit the end token.
3. Stop by source length plus 50 tokens. Rank completed translations by

$$
\operatorname{score}(y)=
\frac{\log P(y\mid x)}{((5+|y|)/6)^\alpha}.
$$

Count the end marker but not the start:

- *The cat sleeps end* scores $-1.20/1.5^{0.6}\approx-0.941$.
- *The cat is asleep end* scores $-1.25/(10/6)^{0.6}\approx-0.920$.

**Less negative wins.** The penalty changes the ranking, not the model's probabilities.

&nbsp;

### Checkpoint Averaging

{span .concept-label}`What:` **Checkpoint averaging** takes the elementwise mean of corresponding parameters from multiple snapshots of one training run.

{span .concept-label}`Why:` Neighboring checkpoints can fluctuate around a good solution. Averaging can reduce that variation without paying the inference cost of an ensemble.

{span .concept-label}`How:` For the final $K$ snapshots, deploy $\bar\theta=K^{-1}\sum_{k=1}^K\theta_k$.

- A weight with values $(0.8,1.1,0.9,1.2,1.0)$ becomes a single weight of $1.0$.
- The paper averaged the last five base checkpoints saved ten minutes apart, or the last twenty for the big model. {cite:p}`vaswani2017attention`

:::{note} Q&A
:class: dropdown

**Is the averaged model equivalent to an ensemble?**

No. A nonlinear model generally satisfies

$$
P_{\bar\theta}(y\mid x)\ne
\frac1K\sum_{k=1}^K P_{\theta_k}(y\mid x).
$$

**Two runs score equally well. Why might their average fail?**

Two networks can permute hidden units without changing predictions. Coordinatewise averaging can then mix unrelated features. Nearby snapshots from one run reduce this risk.
:::
