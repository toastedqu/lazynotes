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
# Decoding

:::{div}
:class: decoding-index

[Temperature](#temperature) · [Penalty](#penalty) · [Search](#greedy-search) · [Sampling](#sampling) · [Pipeline](#sampler-pipeline) · [Speculation](#speculative-decoding) · [Constraints](#constrained-decoding) · [Test-time search](#test-time-search)
:::

```{figure} ../../images/nlp-decoding/decoding.svg
:alt: After The cat, the five possible next tokens are sat 40%, slept 25%, ran 20%, hid 10% and ate 5%. Selecting sat extends the prefix to The cat sat.
:width: 100%

Each word represents one token. Selecting *sat* changes the context for the next prediction.
```

{span .concept-label}`What:` Decoding turns the model's **next-token scores** into an **output sequence**, one decision at a time.

{span .concept-label}`Why:` A language model assigns probabilities. The decoder determines what to do with them:

- [Greedy search](#greedy-search) takes the most likely **next token**.
- [Beam search](#beam-search) compares the probabilities of **sequences**.
- [Sampling](#sampling) draws a continuation, so the same prompt can yield different outputs.

{span .concept-label}`How:` Given prompt $X$ and output prefix $Y_{<t}$, the model produces one score, or **logit**, $z_i$ per token $v_i$. Softmax converts these scores to probabilities:

$$
p_i=P(y_t=v_i\mid X,Y_{<t})
=\frac{e^{z_i}}{\sum_j e^{z_j}}.
$$

1. Select $y_t$ and append it to the prefix.
2. Predict again with the extended prefix. Stop at an end-of-sequence token (EOS) or a stopping limit.

The model probability of a sequence of $T$ tokens follows the **chain rule**:

$$
P(Y\mid X)=\prod_{t=1}^{T}P(y_t\mid X,Y_{<t}).
$$

Maximizing this product is one possible objective. The first two controls below change the probabilities **before** a token is selected.

&nbsp;

(temperature)=
## Temperature

```{figure} ../../images/nlp-decoding/temperature.svg
:alt: With the same logits, sat has about 58% at temperature 0.5, 40% at 1 and 30% at 2. Its rank stays first.
:width: 100%

Lower temperature magnifies the lead of *sat*. Higher temperature spreads probability across alternatives.
```

{span .concept-label}`What:` A positive temperature $\tau$ changes the **concentration** of the next-token distribution without changing token rank.

{span .concept-label}`Why:` The same lead in score can become a near certainty or a slight preference. Temperature controls that difference during sampling. **It cannot change a unique greedy winner.**

{span .concept-label}`How:` Divide every logit by $\tau$ before softmax. The odds between any two tokens expose the effect directly:

$$
\begin{aligned}
p_i(\tau)&=\frac{e^{z_i/\tau}}{\sum_j e^{z_j/\tau}},\\
\frac{p_i(\tau)}{p_j(\tau)}&=e^{(z_i-z_j)/\tau}.
\end{aligned}
$$

At $\tau=1$, *sat* is twice as likely as *ran*: $0.40/0.20=2$.

- **Colder** ($0<\tau<1$): at $\tau=0.5$ the odds become $2^2=4$. As $\tau\to0^+$, mass concentrates on the highest logits.
- **Hotter** ($\tau>1$): at $\tau=2$ the odds fall to $\sqrt{2}$. As $\tau\to\infty$, the distribution becomes uniform over tokens with finite logits.

In APIs that accept $\tau=0$, it usually requests greedy selection, not division by zero.

:::{note} Q&A
:class: dropdown

**An API returns probabilities instead of logits. Can you still apply temperature?**

Yes, given the full distribution at unit temperature. Raise each probability to $1/\tau$ and renormalize. The unknown softmax denominator cancels.

**What if the API returns only the top five?**

You can recover the new odds **among those five**. You generally cannot recover their full-distribution probabilities: the missing tail also changes with temperature.
:::

:::{tip} Derivation · From Boltzmann weights to temperature scaling
:class: dropdown

1. **Match the signs.** The Boltzmann probability of a state with energy $E_i$ is

   $$
   P_i=\frac{e^{-E_i/(k_BT)}}{\sum_j e^{-E_j/(k_BT)}}.
   $$

   Lower energy means higher probability. A higher logit does the same, so set $E_i=-z_i$ and $k_BT=\tau$.

2. **Recover the logits up to a constant.** Let $Z=\sum_j e^{z_j}$. At unit temperature,

   $$
   p_i(1)=e^{z_i}/Z
   \quad\Rightarrow\quad e^{z_i}=Zp_i(1).
   $$

3. **Cancel the common factor** $Z^{1/\tau}$:

   $$
   \begin{aligned}
   p_i(\tau)
   &=\frac{(Zp_i(1))^{1/\tau}}{\sum_j (Zp_j(1))^{1/\tau}}\\
   &=\frac{p_i(1)^{1/\tau}}{\sum_j p_j(1)^{1/\tau}}.
   \end{aligned}
   $$

4. **Take the ratio.** The normalizer cancels, giving

   $$
   \frac{p_i(\tau)}{p_j(\tau)}
   =\left(\frac{p_i(1)}{p_j(1)}\right)^{1/\tau}.
   $$

   Halving the temperature squares the odds.
:::

&nbsp;

(penalty)=
## Penalty

```{figure} ../../images/nlp-decoding/penalty.svg
:alt: For a token with logit 2, frequency penalty 0.5 lowers the logit to 1.5 after one occurrence and 0.5 after three. Presence penalty 0.5 holds it at 1.5. Repetition factor 2 holds it at 1.
:width: 100%

Only the frequency penalty grows with every occurrence. The other two depend on whether the token has appeared at all.
```

{span .concept-label}`What:` Penalize tokens that appeared earlier. Unlike temperature, a penalty **can change the ranking**.

{span .concept-label}`Why:` A generated phrase becomes part of the next input. If that context favors the same phrase again, the model can get stuck in a **repetition loop**.

{span .concept-label}`How:` Adjust logits **before** temperature scaling. In [vLLM's convention](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/model_executor/layers/utils.py), the penalties use different parts of the history:

- A **frequency** penalty charges for every occurrence in the output.
- A **presence** penalty charges once if the output count $n_i>0$.
- A **repetition** penalty checks the prompt and output. For a seen token, divide a positive logit by $\rho$ and multiply a negative one by $\rho$.

For $\rho>1$, both positive and negative logits must decrease. Dividing $-2$ by 2 would **reward** repetition by raising it to $-1$. Multiplying instead gives $-4$.

:::{dropdown} Table · Penalty types

| Penalty | Adjusted logit | Effect |
|:--|:--|:--|
| Frequency | $z_i-\alpha n_i$ | Every repeat costs another $\alpha$. |
| Presence | $z_i-\beta\,\mathbf 1[n_i>0]$ | One fixed cost $\beta$ for any count above zero. |
| Repetition | $z_i/\rho$ if positive, $\rho z_i$ otherwise | Applies once to each seen token; unseen logits stay unchanged. |
:::

:::{note} Q&A
:class: dropdown

**A summarizer stops copying names from the source. Which penalty would you investigate first?**

Check whether the repetition penalty includes prompt tokens. It can suppress a name before its first appearance in the summary. Compare the name's logits with that penalty disabled, holding the prefix fixed.

**Does raising a penalty always improve repetition metrics without harming correctness?**

No. A penalty cannot distinguish a loop from required repetition of a name, keyword or punctuation mark. Measure both loop frequency and task accuracy.
:::

&nbsp;

(greedy-search)=
## Greedy Search

```{figure} ../../images/nlp-decoding/greedy.svg
:alt: Greedy chooses sat at 0.40 over slept at 0.25. The next best token after sat is down at 0.50. The resulting two-token probability is 0.20.
:width: 100%

The first choice discards *slept* before its continuations are scored.
```

{span .concept-label}`What:` Select the **highest-scoring token** at every step. Keep only that prefix.

{span .concept-label}`Why:`

- Only one prefix stays active. Fixed scores and tie-breaking give a deterministic choice.
- Each decision is irreversible. A discarded token may have better continuations.

{span .concept-label}`How:` Choose $y_t=v_{i^*}$ where $i^*=\arg\max_i p_i$. In the example, *sat down* has probability $0.40\times0.50=0.20$.

{span .critical}`The most likely next token need not start the most likely sequence.`

&nbsp;

(beam-search)=
## Beam Search

```{figure} ../../images/nlp-decoding/beam.svg
:alt: Width two retains sat and slept. Sat down scores 0.40 times 0.50, or 0.20. Slept soundly scores 0.25 times 0.90, or 0.225, overtaking sat down.
:width: 100%

Same first step as greedy search. At a two-token horizon, *slept soundly* wins despite its weaker start.
```

{span .concept-label}`What:` Keep up to $b$ **partial sequences**, called beams, instead of committing to one.

{span .concept-label}`Why:` A weaker start can have a stronger continuation. *Slept soundly* scores $0.25\times0.90=0.225$, beating the greedy choice of *sat down* at $0.20$.

{span .concept-label}`How:` Approximate $Y^*=\arg\max_Y P(Y\mid X)$ without enumerating every sequence.

1. **Expand.** From the prompt, keep the best $b$ first tokens. At later steps, extend each live prefix by each eligible token.
2. **Score.** Add the new log probability to the parent's score:

   $$
   \begin{aligned}
   S_t &= S_{t-1}+\log P(y_t\mid X,Y_{<t})\\
       &= \sum_{j=1}^t\log P(y_j\mid X,Y_{<j}),
   \end{aligned}
   $$

   with $S_0=0$.

3. **Prune.** Rank extensions **across all parents**. Keep the best $b$ live prefixes and track completed ones separately.
4. **Stop** at the length limit or when no surviving prefix can beat the best completion under the scoring rule.

Width one with greedy stopping recovers greedy search. Even a wider beam can prune the eventual optimum.

:::{note} Q&A
:class: dropdown

**Why can beam search favor short answers?**

Every additional token contributes $\log p\le0$. A longer continuation can never improve its own prefix's raw score.

**Length normalization** changes how completed sequences compete:

$$
S_\alpha(Y)=\frac{\log P(Y\mid X)}{T^\alpha}.
$$

For $\alpha=1$, this is the mean log probability per token.

- On the raw sum, a two-token answer scoring $-1.2$ beats a four-token answer scoring $-2.0$.
- On the mean, $-0.6$ loses to $-0.5$. Equal-length answers keep their ranking.

**Can you stop as soon as the best finished score beats every live prefix?**

- With raw log probabilities, yes: extending a prefix cannot raise its score.
- With length normalization, not in general. A prefix at $-1.2$ after two tokens has mean $-0.6$. Adding two log probabilities of $-0.1$ raises the mean to $-0.35$. Stopping needs an upper bound on each prefix's best possible final score.
:::

&nbsp;

(sampling)=
## Sampling

```{figure} ../../images/nlp-decoding/sampling.svg
:alt: The same prefix The cat produces sat, ran or slept on three independent draws. The next-token distribution depends on the chosen branch.
:width: 100%

Each draw commits to one continuation. Unlike beams, these alternatives do not compete on a joint score.
```

{span .concept-label}`What:` Draw the next token **in proportion to its probability**, rather than always taking the maximum.

{span .concept-label}`Why:` Many completions can be reasonable. {cite:p}`holtzman2020curious`

- Always maximizing likelihood can produce generic or repetitive text.
- Sampling permits variation, but also gives implausible tokens a chance. Filtering limits that risk.

{span .concept-label}`How:` The samplers below differ in **which tokens survive**.

1. Choose a set $A$ of eligible token indices with positive total mass.
2. **Renormalize** the surviving probabilities and draw $y_t\sim P_A$:

$$
P_A(v_i)=\frac{p_i\,\mathbf 1[i\in A]}{\sum_{j\in A}p_j}.
$$

For any two survivors, the odds stay the same: $P_A(v_i)/P_A(v_j)=p_i/p_j$ when $p_j>0$.

&nbsp;

(multinomial)=
### Multinomial

```{figure} ../../images/nlp-decoding/multinomial.svg
:alt: Probability intervals for sat, slept, ran, hid and ate span zero to one. A uniform draw of 0.72 falls between 0.65 and 0.85, selecting ran.
:width: 100%

The interval for *ran* occupies 20% of the line. A uniform draw lands there 20% of the time.
```

{span .concept-label}`What:` Sample from the **full vocabulary**. Repeating this one-token draw at each step is also called ancestral sampling.

{span .concept-label}`Why:` With unmodified logits, $\tau=1$ and no filtering, draws follow the model distribution. Many unlikely tokens can still carry substantial mass together in the **long tail**.

{span .concept-label}`How:` Draw $u\sim\mathrm{Uniform}[0,1)$ and select the first token whose cumulative probability exceeds $u$:

$$
i^*=\min\left\{i:\sum_{j=1}^{i}p_j>u\right\}.
$$

1. *sat* and *slept* account for the first $0.40+0.25=0.65$ of the interval.
2. *ran* occupies the next $0.20$, so $u=0.72$ falls in $[0.65,0.85)$ and selects *ran*.

&nbsp;

(top-k)=
### Top-k

```{figure} ../../images/nlp-decoding/top-k.svg
:alt: Top-k with k equal to 2 retains sat and slept, totaling 65%. Their new probabilities are 61.5% and 38.5%.
:width: 100%

Two slots, regardless of how much probability those slots contain.
```

{span .concept-label}`What:` Keep a fixed **count** of the most probable tokens. {cite:p}`fan2018hierarchical`

{span .concept-label}`Why:` A hard limit excludes the long tail. The same $k$ can admit poor choices when the model is confident or remove good ones when it is uncertain.

{span .concept-label}`How:` Sort $p_{(1)}\ge\dots\ge p_{(V)}$. Keep ranks $1$ through $k$, renormalize, then sample.

- **$k=1$:** greedy selection with fixed tie-breaking.
- **$k=2$:** *sat* and *slept* survive. The new probability of *sat* is $0.40/0.65\approx0.615$.

:::{note} Q&A
:class: dropdown

**Why might a top-2 implementation return three candidates?**

With logits $(5,4,4,1)$, masking only values **below** the second-largest score retains both 4s. To guarantee exactly two survivors, select indices and define how ties are broken.

**Must you sort the entire vocabulary?**

No. A size-$k$ min-heap finds the top $k$ in $O(V\log k)$ time for $k\ge2$ and $O(k)$ extra space. For $k=1$, a single maximum suffices. A parallel selection kernel can be faster on a GPU.
:::

&nbsp;

(top-p-nucleus)=
### Top-p (Nucleus)

```{figure} ../../images/nlp-decoding/top-p.svg
:alt: The first two tokens reach 65%, below the 80% target. Including ran reaches 85%, so three tokens survive.
:width: 100%

The token crossing the threshold stays. The nucleus contains 85%, not exactly 80%.
```

{span .concept-label}`What:` Keep the shortest ranked prefix containing at least a specified **cumulative probability** $p$. That prefix is the nucleus. {cite:p}`holtzman2020curious`

{span .concept-label}`Why:` Unlike [top-k](#top-k), the number of survivors adapts to the distribution.

- One confident prediction may cover the entire target mass.
- A flat distribution may require most of the vocabulary.

{span .concept-label}`How:` Sort in descending order and find

$$
m=\min\left\{r:\sum_{j=1}^{r}p_{(j)}\ge p\right\}.
$$

For $p=0.80$, the cumulative masses are $0.40,\ 0.65,\ 0.85$. **The third token stays** because the first two fall short. Renormalize those three and sample.

&nbsp;

(min-p)=
### Min-p

```{figure} ../../images/nlp-decoding/min-p.svg
:alt: A 20% relative cutoff times the leading 40% probability gives an 8% floor. Hid at 10% stays. Ate at 5% is removed.
:width: 100%

Min-p of 0.20 means 20% of the leader, not a 20% absolute minimum.
```

{span .concept-label}`What:` Keep tokens whose probability reaches a fixed **fraction of the leading probability**. {cite:p}`nguyen2024turning`

{span .concept-label}`Why:` The threshold follows the model's confidence.

- A strong leader sets a high floor and filters out weak alternatives.
- A weak leader lowers the floor. A nearly uniform distribution may pass every token.

{span .concept-label}`How:` For $0\le r\le1$, keep the set

$$
A=\{i:p_i\ge r\max_j p_j\}.
$$

Renormalize and sample. **The leader always survives** because $r\le1$, so min-p alone cannot change a unique greedy choice.

:::{dropdown} Table · Three ways to cut the same tail

| Rule | Fixed quantity | Survivors | Mass kept |
|:--|:--|:--|--:|
| Top-k, $k=2$ | Count | sat, slept | 65% |
| Top-p, $p=0.80$ | Cumulative mass target | sat, slept, ran | 85% |
| Min-p, $r=0.20$ | Ratio to leader | sat, slept, ran, hid | 95% |
:::

&nbsp;

(sampler-pipeline)=
## Sampler Pipeline

```{figure} ../../images/nlp-decoding/pipeline.svg
:alt: With top-p 0.80 and temperature 0.5, filtering first keeps sat, slept and ran. Applying temperature first gives the first two tokens 80.9% together, removing ran.
:width: 100%

Same logits and settings. Reversing two operations changes whether *ran* can be sampled.
```

{span .concept-label}`What:` The **order** in which a decoder modifies scores, filters candidates, and draws a token.

{span .concept-label}`Why:` Temperature preserves **rank**, but top-p measures **mass**.

- At $\tau=1$, the first two tokens carry 65%. Reaching 80% requires *ran*.
- At $\tau=0.5$, the five squared probabilities sum to $0.275$. The first two alone cross the threshold:

$$
\frac{0.40^2+0.25^2}{0.275}\approx 0.809.
$$

{span .concept-label}`How:`

1. **Adjust logits** for [penalties](#penalty) and [hard constraints](#constrained-decoding).
2. **Scale** by temperature: $z_i\leftarrow z_i/\tau$.
3. **Filter** the current candidates. Each cumulative cutoff uses the probability mass remaining after earlier filters.
4. **Renormalize and sample** one token.

{span .critical}`Matching the settings is not enough. Filter order can change the output distribution.`

:::{dropdown} Table · Sampling order in two implementations

| Stage | [Transformers 4.55.4](https://github.com/huggingface/transformers/blob/v4.55.4/src/transformers/generation/utils.py) | [vLLM V1 0.10.2](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/sample/sampler.py) |
|:--|:--|:--|
| Before filtering | Penalties, then temperature | Penalties, then temperature |
| First | Top-k | Min-p |
| Second | Top-p | Top-k |
| Third | Min-p | Top-p |
| Last | Sample | Sample |
:::

:::{note} Q&A
:class: dropdown

**Can two engines disagree even at temperature 1?**

Yes. Disable top-k and use top-p $p=0.75$ and min-p $r=0.30$. The relative floor is $0.30\times0.40=0.12$.

- **Min-p first:** three tokens survive with mass $0.85$. The top two now cover $0.65/0.85\approx76.5\%$, enough for top-p. **Two remain.**
- **Top-p first:** the top two cover only 65%, so *ran* joins the nucleus. All three clear the relative floor. **Three remain.**

**Two servers use the same seed and settings but produce different tokens. How would you isolate the cause?**

1. Replay the first divergent step with identical token IDs. Compare the raw logits.
2. Compare the scores and surviving IDs after each operation. Positive temperature alone preserves the top-$k$ ranking, but rounding or a tie at the cutoff can matter.
3. If the final distributions agree, compare random draws and the mapping from draws to tokens. Equal seeds need not imply equal random streams or sampling algorithms.
:::

&nbsp;

(speculative-decoding)=
## Speculative Decoding

```{figure} ../../images/nlp-decoding/speculation.svg
:alt: A draft proposes sat, by, the. The target accepts sat, rejects by, and discards the dependent third guess. A residual draw supplies on. If all guesses pass, the target supplies a bonus token.
:width: 100%

Verification is parallel. Acceptance is a prefix: the first rejection makes every later guess depend on the wrong history.
```

{span .concept-label}`What:` A cheap model drafts several tokens. The target **checks them in parallel** while preserving its [sampling distribution](#sampler-pipeline) under exact verification. {cite:p}`leviathan2023fast,chen2023accelerating`

{span .concept-label}`Why:` At small batches, [ordinary decode](cache.md#decode) often spends more time moving weights than doing arithmetic. Checking several proposed positions together lets them share one weight load.

{span .concept-label}`How:` At a shared prefix, $q$ is the draft distribution and $p$ is the desired target distribution, including sampler settings.

1. **Draft** $\gamma$ tokens sequentially from $q$.
2. **Verify** all $\gamma$ positions and one bonus position in a single target pass.
3. **Accept** proposals from left to right. For token $v$, the acceptance probability is $\min(1,p(v)/q(v))$.
4. **On the first rejection**, discard that token and the rest of the draft. Draw one replacement from the normalized positive difference, where $[x]_+=\max(x,0)$:

   $$
   r(v)=\frac{[p(v)-q(v)]_+}{\sum_u[p(u)-q(u)]_+}.
   $$

5. **If all proposals pass**, draw one bonus token from $p$. EOS and the length limit still apply.

Verification depends on the target's decoding rule:

- **Greedy:** accept exactly when the proposal matches the target's argmax.
- **Sampling:** on rejection, {span .critical}`resample from the residual, not the full target distribution.`

The **acceptance rate** is the overlap between the two distributions. At a fixed prefix,

$$
\begin{aligned}
\alpha&=\sum_v\min(p(v),q(v))\\
      &=1-\tfrac12\sum_v|p(v)-q(v)|\\
      &=1-D_{\mathrm{TV}}(p,q).
\end{aligned}
$$

- Smaller total variation distance $D_{\mathrm{TV}}$ means fewer rejections.
- A costly draft or a device already at full utilization can still erase the gain.

The following variants change **where proposals come from**. Exactness depends on how the target verifies them.

:::{note} Q&A
:class: dropdown

**Your acceptance rate rose, but latency got worse. What do you measure?**

Compare **time per emitted token** at the same batch size and context lengths. Include draft time, verification, rejected work and cache maintenance. A slower draft can win on acceptance but lose on total time.

**The first two guesses pass and the third fails. Which cache entries remain valid?**

Keep the shared prefix and accepted guesses. Ignore or discard the rejected token's entries and every dependent entry. The replacement must enter the next context with its own keys and values.

**What if the draft assigns zero probability to a token the target can emit?**

The token is never proposed, so the acceptance test never divides by zero for it. Its target mass enters the positive residual and can be sampled after a rejection.
:::

:::{tip} Derivation · Why the target distribution is preserved
:class: dropdown

1. **Accepted mass.** Let $a_v$ be the probability of proposing and accepting $v$. For $q(v)>0$,

   $$
   \begin{aligned}
   a_v&=q(v)\min\left(1,\frac{p(v)}{q(v)}\right)\\
      &=\min(p(v),q(v)).
   \end{aligned}
   $$

   For $q(v)=0$, the same minimum gives $a_v=0$.

2. **Rejection probability.** The target mass missing at $v$ is $d_v=p(v)-a_v=[p(v)-q(v)]_+$. Summing over the vocabulary gives

   $$
   \begin{aligned}
   R&=1-\sum_v a_v\\
    &=\sum_v\big(p(v)-a_v\big)=\sum_v d_v.
   \end{aligned}
   $$

3. **Replacement mass.** If $R>0$, the residual distribution is $r(v)=d_v/R$. The total probability of emitting $v$ is

   $$
   \begin{aligned}
   P(\text{emit }v)&=a_v+R\,r(v)\\
                   &=a_v+d_v=p(v).
   \end{aligned}
   $$

   If $R=0$, all proposals pass and no residual draw is needed. The identity holds at every prefix, so the chain rule gives the same sequence distribution.

4. **Numerical check.** For $p=(0.4,0.6)$ and $q=(0.7,0.3)$, accepted mass is $(0.4,0.3)$ and $R=0.3$.

   $$
   \begin{aligned}
   a+Rr&=(0.4,0.3)+0.3(0,1)\\
       &=(0.4,0.6),\\
   a+Rp&=(0.52,0.48)\ne p.
   \end{aligned}
   $$
:::

:::{tip} Derivation · Tokens per pass and idealized speedup
:class: dropdown

Assume independent acceptances with constant probability $\alpha$, no early stop, and $\gamma$ proposed tokens. Let $L$ count the tokens emitted in one iteration.

1. **Reach the next token.** A replacement or bonus guarantees at least one output. Emitting at least $j+1$ tokens requires the first $j$ proposals to pass:

   $$
   P(L\ge j+1)=\alpha^j,\quad 0\le j\le\gamma.
   $$

2. **Sum the tail probabilities.** Each extra output contributes one to $L$:

   $$
   \begin{aligned}
   L&=\sum_{j=0}^{\gamma}\mathbf 1[L\ge j+1],\\
   S=\mathbb E[L]&=\sum_{j=0}^{\gamma}\alpha^j.
   \end{aligned}
   $$

3. **Evaluate the geometric sum.** Subtract $\alpha S$ from $S$:

   $$
   \begin{aligned}
   S-\alpha S&=1-\alpha^{\gamma+1},\\
   S&=\frac{1-\alpha^{\gamma+1}}{1-\alpha}
   \quad(\alpha<1).
   \end{aligned}
   $$

   At $\alpha=1$, every term is one, so $S=\gamma+1$.

4. **Compare costs.** In units of one ordinary target step, let verification cost 1 and each draft step cost $c$. Then

   $$
   \text{speedup}\approx\frac{S}{1+\gamma c}.
   $$

   For $\alpha<1$ and $c>0$, $S\le1/(1-\alpha)$ while draft cost grows linearly. Longer drafts eventually hurt.
:::

&nbsp;

(medusa)=
### Medusa

```{figure} ../../images/nlp-decoding/medusa.svg
:alt: The same hidden state after cat feeds the ordinary next-token head and two extra heads. They propose alternatives for one, two and three positions ahead.
:width: 100%

All heads see the same state. The head predicting the second word does not yet know which first word will win.
```

{span .concept-label}`What:` **Extra prediction heads** on the target model propose tokens at several future positions in parallel. {cite:p}`cai2024medusa`

{span .concept-label}`Why:` No separate draft model is required. Independent guesses can disagree, so committing to each head's top prediction can produce an unlikely sequence.

{span .concept-label}`How:`

1. **Predict.** From hidden state $h_t$, the original head predicts position $t+1$. Extra head $k$ predicts $t+k+1$.
2. **Branch.** Combine candidates from different heads into a tree of continuations.
3. **Verify.** The target checks the tree in one pass. Each node attends to the shared prefix, its own ancestors and itself, never a sibling branch.

On the same Vicuna-7B baseline, the authors report these generation speedups in Table 2: {cite:p}`cai2024medusa`

- **Medusa-1:** train the heads with a frozen backbone, $2.18\times$.
- **Medusa-2:** train the backbone and heads jointly, $2.83\times$.

:::{note} Q&A
:class: dropdown

**Does a frozen backbone guarantee identical sampling?**

No. Freezing the backbone preserves the target logits, not the verification rule.

- Exact verification preserves the target distribution.
- **Typical acceptance** can accept a plausible proposal more often, trading distributional fidelity for speed.

**What breaks if you verify the tree using a plain causal mask on flattened nodes?**

A later branch can read an earlier sibling. Its logits then condition on tokens outside its own prefix. Compare each branch's logits with a separate forward pass on just that path.
:::

&nbsp;

(eagle)=
### EAGLE

```{figure} ../../images/nlp-decoding/eagle.svg
:alt: The feature at cat plus the selected token sat predict a new feature. The language model head uses that feature to propose on. Choosing slept instead conditions the next feature on a different token.
:width: 100%

Unlike independent future heads, the next feature depends on the token actually selected.
```

{span .concept-label}`What:` EAGLE (Extrapolation Algorithm for Greater Language-model Efficiency) drafts a **hidden representation** before scoring the next token. {cite:p}`li2024eagle`

{span .concept-label}`Why:` A single hidden state can lead to several sampled tokens. Predicting a future feature from that state alone leaves the chosen branch ambiguous.

{span .concept-label}`How:` Let $x_1,\ldots,x_t$ include the prompt and output so far. In original EAGLE, $h_i$ is the second-to-top-layer feature after reading $x_i$.

1. Pair each feature $h_i$ with the selected token $x_{i+1}$, **one step ahead**.
2. Predict the next feature with the draft module $f$.
3. Apply the shared output projection $W$ and softmax to obtain the next draft distribution:

$$
\begin{aligned}
\hat h_{t+1}&=f(h_{1:t},x_{2:t+1}),\\
q_{t+2}&=\operatorname{softmax}(W\hat h_{t+1}).
\end{aligned}
$$

- The target still verifies the proposal. The gain depends on the model, workload and verification cost.
- On LLaMA2-Chat 70B the authors report a $2.7$–$3.5\times$ latency speedup and double the throughput.

&nbsp;

(prompt-lookup)=
### Prompt Lookup

```{figure} ../../images/nlp-decoding/prompt-lookup.svg
:alt: The current suffix cat sat matches an earlier cat sat in the prompt. The following tokens on the mat become a proposed continuation.
:width: 100%

The matching phrase locates the draft. Only the words after the match are proposed.
```

{span .concept-label}`What:` Draft by **copying** the continuation of an earlier occurrence of the current token suffix. {cite:p}`saxena2023prompt`

{span .concept-label}`Why:` Extractive summaries, retrieval and document edits often reuse long spans verbatim. A matching span supplies a draft without training or serving another model.

{span .concept-label}`How:`

1. Match the last $n$ tokens against earlier context. Here $n=2$: *cat sat*.
2. Copy the tokens **after** the match: *on the mat*.
3. Verify the draft with the target. Without a useful match, fall back to ordinary decoding.

&nbsp;

(constrained-decoding)=
## Constrained Decoding

```{figure} ../../images/nlp-decoding/constraints.svg
:alt: With a required answer of yes or no, the model assigns 50% to maybe, 30% to yes and 20% to no. Masking maybe leaves yes at 60% and no at 40%.
:width: 100%

The most likely token can be illegal. The remaining tokens keep their relative odds.
```

{span .concept-label}`What:` Restrict the next token to continuations allowed by a grammar. Unlike exact speculation, this deliberately changes the output distribution. {cite:p}`willard2023efficient`

{span .concept-label}`Why:` A prompt requests a format; a parser enforces it. One stray token can invalidate an entire structured response. **Valid syntax does not guarantee a true answer.**

{span .concept-label}`How:` Track the grammar state $s$. A token belongs to the legal set $A(s)$ only if consuming it in full leaves a path to a valid completion. Before sampling, mask each invalid logit:

$$
z'_i=\begin{cases}
z_i & v_i\in A(s),\\
-\infty & \text{otherwise}.
\end{cases}
$$

1. Advance the parser through the **entire token**. A single token can span multiple characters and grammar rules.
2. Allow EOS only in an accepting state. A length limit can still interrupt an unfinished structure.

:::{note} Q&A
:class: dropdown

**Is masking equivalent to conditioning on a valid final answer?**

No. Let $G$ mean that the completed sequence is valid. At a fixed prefix, masking keeps any token $v$ that can still lead to a valid completion:

$$
p_{\text{mask}}(v)\propto p(v)\,\mathbf 1[v\in A(s)].
$$

Conditioning also weights each token by the probability that the **unmasked model** finishes legally after $v$:

$$
P(v\mid G)\propto p(v)P(G\mid v).
$$

For two equally likely legal tokens with completion probabilities $0.9$ and $0.1$, masking gives **50:50**. Conditioning gives **90:10**.

**A valid grammar sometimes leaves the sampler with no candidates. Where would you look?**

1. Check whether top-$k$ ran first. All $k$ candidates could be illegal. Mask first, then rank the legal tokens.
2. If no finite legal score remains, check the tokenizer–grammar mapping and the current parser state.

**Can you precompute the legal tokens for every parser state?**

- A finite-state index works for regular languages. Nested structures may require a stack with unbounded depth.
- XGrammar prechecks context-independent tokens and reserves runtime work for the rest. {cite:p}`dong2024xgrammar`
:::

&nbsp;

(test-time-search)=
## Test-Time Search

```{figure} ../../images/nlp-decoding/test-time.svg
:alt: Five solutions to three times four produce answers 12, 10, 12, 10 and 12. The highest verifier score belongs to a solution answering 10. The most frequent answer is 12.
:width: 100%

One candidate pool, two selection rules. The best-scored solution and the most common answer can disagree.
```

{span .concept-label}`What:` Generate $N$ **complete candidates**, then select a completion or aggregate their answers.

{span .concept-label}`Why:` A [grammar](#constrained-decoding) can reject a malformed answer but cannot tell whether a valid one is correct. Sampling multiple solutions gives a verifier or a vote alternatives to compare without retraining.

{span .concept-label}`How:` Draw independent attempts using the [sampler pipeline](#sampler-pipeline).

- [Best-of-N](#best-of-n) scores **individual solutions**.
- [Self-consistency](#self-consistency) counts **final answers**. Repeated samples count as separate votes.

&nbsp;

(best-of-n)=
### Best-of-N

```{figure} ../../images/nlp-decoding/best-of-n.svg
:alt: Five verifier scores are 0.65, 0.91, 0.80, 0.41 and 0.74. The largest is 0.91 for solution B, whose answer 10 is incorrect.
:width: 100%

The verifier selects B. A higher proxy score need not mean a better answer.
```

{span .concept-label}`What:` Return the highest-scoring of $N$ sampled completions according to a verifier or reward model. {cite:p}`cobbe2021training`

{span .concept-label}`Why:` Checking a proposed solution can be easier than generating one. If each independent attempt succeeds with probability $s$, a perfect verifier succeeds unless every attempt fails:

$$
P(\text{success})=1-(1-s)^N.
$$

{span .concept-label}`How:` Draw $Y_1,\ldots,Y_N$ independently from the sampling policy $\pi(\cdot\mid X)$. For a verifier score $R$, return $Y_{i^*}$ with

$$
i^*=\arg\max_{1\le i\le N}R(X,Y_i).
$$

A learned verifier is a **proxy**. Increasing $N$ has two effects:

- The pool is more likely to contain a correct answer.
- More wrong answers get a chance to exploit errors in the scoring rule.

For a fixed prompt, the selected policy's divergence from the sampling policy has an **upper bound**, not a general equality: {cite:p}`beirami2024theoretical`

$$
D_{\mathrm{KL}}(\pi_{\mathrm{BoN}}\Vert\pi)
\le \log N-\frac{N-1}{N}.
$$

:::{note} Q&A
:class: dropdown

**Pass@16 improves but the selected answer gets worse. How do you separate generation from ranking failures?**

Use the same labeled candidate pools. Let $H$ mean at least one candidate passes and $S$ mean the selected candidate passes. Since $S$ implies $H$,

$$
P(S)=P(H)P(S\mid H).
$$

Track both factors. If coverage rises while selected accuracy falls, the verifier's success on solvable pools fell enough to offset the gain.

**How could you reduce the cost of repeated reranking?**

Use verified winners as supervised training examples. This can transfer some benefit into the model weights, but it can also reinforce systematic verifier errors.
:::

&nbsp;

(self-consistency)=
### Self-Consistency

```{figure} ../../images/nlp-decoding/self-consistency.svg
:alt: Solutions A, C and E answer 12. B and D answer 10. Grouping by answer gives 12 three votes against two for 10.
:width: 100%

Different solutions count toward the same answer. Here 12 wins despite B having the highest individual score.
```

{span .concept-label}`What:` Return the most frequent final answer across independently sampled solutions. No learned verifier is required. {cite:p}`wang2022self`

{span .concept-label}`Why:` The probability of one answer can be spread across many different solutions. Even the most likely individual solution need not contain the most likely answer.

{span .concept-label}`How:` Extract a comparable answer $a(Y_i)$ from each solution and normalize equivalent forms. For answer $a$, the vote fraction estimates the total probability of all solutions that produce it:

$$
\begin{aligned}
\hat P_N(a)&=\frac1N\sum_{i=1}^{N}\mathbf 1[a(Y_i)=a],\\
P_\pi(a)&=\sum_{Y:\,a(Y)=a}\pi(Y\mid X),\\
\hat a&=\arg\max_a\hat P_N(a).
\end{aligned}
$$

- Here $\hat P_5(12)=3/5$ and $\hat P_5(10)=2/5$. **A plurality suffices**; ties need a rule.
- Votes reflect the **chosen sampler** $\pi$, not necessarily the raw model.
- Voting works best for discrete answers. More samples cannot fix a wrong answer that dominates the sampler's distribution.
