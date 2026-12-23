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
  outline_maxdepth: 3
---
# Decoding

Decoding turns next-token scores into an output sequence, one choice at a time.

Notations:

- $X$: input prompt.
- $Y=(y_1,\ldots,y_T)$: output of length $T$, including the end-of-sequence token (EOS) if generated.
- $Y_{<t}$: output before step $t$.
- $\mathcal V$: vocabulary of $V$ tokens $v_1,\ldots,v_V$.
- $z_i$: logit of $v_i$ at the current step.
- $p_i$: probability of $v_i$ given $X$ and $Y_{<t}$.
- $p_{(i)}$ and $q_{(i)}$: probabilities before and after filtering for the token originally at rank $i$.
- $\mathbf 1[B]$: 1 if condition $B$ holds, 0 otherwise.
- $\tau$: temperature; $\tau=1$ leaves the logits unchanged.
- $N$: number of sampled solutions in test-time search.

:::{div}
:class: decoding-index

[Temperature](#temperature) · [Penalty](#penalty) · [Search](#greedy-search) · [Sampling](#sampling) · [Pipeline](#sampler-pipeline) · [Speculation](#speculative-decoding) · [Constraints](#constrained-decoding) · [Test-time search](#test-time-search)
:::

&nbsp;

(temperature)=
## Temperature

::::{tab-set}
:::{tab-item} Insight
**What**: Temperature controls randomness by changing the **gaps** between logits without changing their rank.

**Why**: The same favorite can be a near certainty or just slightly more likely than the alternatives.

**How**: Divide logits by $\tau$ → softmax → sample.

- $0<\tau<1$ → gaps ↑ → sharper preferences.
- $\tau=1$ → original probabilities.
- $\tau>1$ → gaps ↓ → flatter probabilities.
:::
:::{tab-item} Math
Temperature changes how strongly a logit difference favors one token over another.

**Notations**

- $p_i(\tau)$: probability of $v_i$ at temperature $\tau$.
- $Z(\tau)$: sum of the token weights at that temperature.

**Definitions**

- **Pairwise odds** compare two probabilities. Odds of 2:1 mean the first token is twice as likely as the second.

**Assumptions**

- Use $\tau>0$ and hold the logits fixed.
- Compare tokens with finite logits. Masked tokens have zero probability.

**Equations**

[Temperature scaling](https://arxiv.org/abs/1503.02531) divides each logit by $\tau$ before softmax.
Softmax exponentiates each scaled logit to get a positive weight, then divides by the sum of all weights:

$$
Z(\tau)=\sum_j e^{z_j/\tau},
\qquad p_i(\tau)=\frac{e^{z_i/\tau}}{Z(\tau)}.
$$

The common denominator cancels when we compare two tokens:

$$
\frac{p_i(\tau)}{p_j(\tau)}=e^{(z_i-z_j)/\tau}.
$$

Halving the temperature **squares the odds**. A lead of 2:1 becomes 4:1 without changing the winner.

**Derivations**

If only the original probabilities are available, recover the new distribution without the logits:

1. At $\tau=1$, rearrange the softmax equation to get $e^{z_i}=Z(1)p_i(1)$.
2. Raise both sides to $1/\tau$ to obtain the new weight $e^{z_i/\tau}$.
3. Divide by the sum of all new weights. The common factor $Z(1)^{1/\tau}$ cancels:

$$
p_i(\tau)=\frac{p_i(1)^{1/\tau}}{\sum_j p_j(1)^{1/\tau}}.
$$

**Limits**

- As $\tau\to0^+$, only the highest logits retain probability. Tied winners share it equally.
- As $\tau\to\infty$, all finite logits give equal weights. Masked tokens stay excluded.
:::
:::{tab-item} Q&A
**Pros**

- One control for concentration across the entire vocabulary.

**Cons**

- High $\tau$ can give implausible tokens too much probability.
- No rank change → can't dislodge a repetitive greedy winner.

*Does setting $\tau=0$ divide by zero?*

The formula is undefined at zero. Systems that support zero typically switch to greedy selection instead.

*Can I rescale just the five probabilities returned by an API?*

You can recover their new **odds**; exact probabilities need the omitted tail's contribution to the normalizer.

*Why call it temperature?*

The Boltzmann distribution gives a physical state with energy $E_i$ a weight of $e^{-E_i/(k_B T_{\mathrm{phys}})}$.
Here $k_B$ is the Boltzmann constant and $T_{\mathrm{phys}}$ is absolute temperature.

- Replace energy with the negative logit $-z_i$ and $k_B T_{\mathrm{phys}}$ with $\tau$.
- The weight becomes $e^{z_i/\tau}$. Higher temperature reduces the advantage of low energy in physics and high logits in decoding.

**Related topics**

- [Multinomial sampling](#multinomial)
- [Sampler pipeline](#sampler-pipeline)
:::
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/temperature.svg
:alt: With the same logits, sat has about 58% at temperature 0.5, 40% at 1 and 30% at 2. Its rank stays first.
:width: 100%

Lower temperature magnifies the lead of *sat*. Higher temperature spreads probability across alternatives.
```

1. After *The cat*, the model gives *sat* 40%, *slept* 25%, *ran* 20%, *hid* 10%, and *ate* 5% at temperature 1.
2. At this setting, *sat* is twice as likely as *ran*. Keep the prompt and scores fixed to isolate the effect of temperature.
3. At **0.5**, square each probability. The five weights now sum to 0.275, so divide each weight by 0.275.
4. The chance of *sat* rises to $0.40^2/0.275\approx58.2\%$. It is now **four times** as likely as *ran*.
5. At **2**, take square roots of the original probabilities instead and divide by their sum.
6. The chance of *sat* falls to about 30%. It still ranks first, but a sample is more likely to give an alternative than before.
:::
::::

&nbsp;

(penalty)=
## Penalty

::::{tab-set}
:::{tab-item} Insight
**What**: A penalty lowers the logits of previously seen tokens.

**Why**:

1. A likely phrase gets picked → it becomes part of the context.
2. New context still favors the same phrase → pick it again → **repetition loop**.

**How**: Adjust logits before temperature scaling.

- **Frequency** → subtract for every occurrence.
- **Presence** → subtract once if seen.
- **Repetition** → scale each seen logit toward a lower score.
:::
:::{tab-item} Math
Each rule changes a token's score according to a different property of its history.

**Notations**

- $n_i$: count of $v_i$ in the output so far.
- $H$: tokens seen in the prompt **or** output.
- $\alpha,\beta\ge0$: frequency and presence costs, respectively.
- $\rho>1$: repetition factor.

**Assumptions**

- Use the [vLLM history convention](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/model_executor/layers/utils.py). Only the repetition rule includes the prompt.
- Apply each rule separately to the original logit.

**Equations**

The adjusted logit determines how the token ranks against unchanged alternatives.

| Penalty | New logit |
|:--|:--|
| Frequency | $z_i-\alpha n_i$ |
| Presence | $z_i-\beta\,\mathbf 1[n_i>0]$ |
| Repetition | $z_i/\rho$ if $v_i\in H$ and $z_i>0$ |
| | $\rho z_i$ if $v_i\in H$ and $z_i\le0$ |
| | $z_i$ if $v_i\notin H$ |

**Why the sign matters**

- Positive: $2/2=1$ → less likely relative to an unchanged token.
- Negative: $-2\times2=-4$ → dividing instead would **reward** the repeat.
:::
:::{tab-item} Q&A
**Pros**

- Can change the winner without flattening the whole distribution.
- Frequency targets persistent repeats more strongly than a single occurrence.

**Cons**

- Counts can't distinguish loops from required names, keywords or punctuation.
- Prompt-inclusive penalties can suppress a source term before its first output occurrence.

*Why does subtracting the same amount from every logit have no effect?*

Softmax depends on differences: subtracting the same constant from every logit leaves all pairwise odds unchanged.

**Related topics**

- [Temperature](#temperature)
- [Sampler pipeline](#sampler-pipeline)
:::
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/penalty.svg
:alt: For a token with logit 2, frequency penalty 0.5 lowers the logit to 1.5 after one occurrence and 0.5 after three. Presence penalty 0.5 holds it at 1.5. Repetition factor 2 holds it at 1.
:width: 100%

Only the frequency penalty grows with every occurrence. The other two depend on whether the token has appeared at all.
```

1. The model must choose between *sat* and *slept*. Their logits are 2 and 1.2, so *sat* initially leads.
2. The output already contains *sat* three times. Neither the prompt nor the output contains *slept*, so its score stays at 1.2.
3. Start from the original scores for each comparison:
    - **Frequency:** Subtract 0.5 for each of the three occurrences. The score for *sat* falls to 0.5, below *slept*.
    - **Presence:** Subtract 0.5 only once. The score for *sat* stays ahead at 1.5.
    - **Repetition:** Divide the positive score by 2. The score for *sat* falls to 1, below *slept*.
4. A greedy decoder chooses **slept** with the frequency or repetition penalty. Only the presence penalty leaves **sat** ahead here.
:::
::::

&nbsp;

(greedy-search)=
## Greedy Search

::::{tab-set}
:::{tab-item} Insight
**What**: Always take the most probable token at each step.

**Why**: It's the simplest way to turn a ranking into one continuation.

**How**: Pick the maximum → append it → discard alternatives → repeat until EOS or a limit.
:::
:::{tab-item} Math
Greedy search maximizes the probability of the **next token**, not the probability of the **whole sequence**.

**Notations**

- $Y_*$: a most probable sequence among the allowed outputs.

**Assumptions**

- Compare outputs under the same prompt, stopping rule, and length limit.
- Break ties consistently.

**Equations**

At step $t$, choose the token with the highest probability after the current prefix:

$$
y_t=\arg\max_{v\in\mathcal V}P(v\mid X,Y_{<t}).
$$

Softmax preserves rank, so the largest allowed logit gives the same choice.

In contrast, a search for the most probable output must compare complete sequences:

$$
Y_*=\arg\max_Y P(Y\mid X).
$$

**Derivations**

1. Split the joint probability into the first token's probability and the probability of the remaining tokens given that choice.
2. Repeat this split for each remaining token. The probability chain rule gives:

$$
P(Y\mid X)=\prod_{t=1}^{T}P(y_t\mid X,Y_{<t}).
$$

Changing the first token changes the later factors. A smaller first factor can therefore give a larger product.
:::
:::{tab-item} Q&A
**Pros**

- One active prefix; no random draw or branching.

**Cons**

- Local optimum ≠ global optimum.
- No recovery once a choice triggers a loop.

*Why not reuse the first distribution for the second token?*

That would score *down* after *The cat*, not after *The cat sat*: the two predictions condition on different prefixes.

*Can two greedy runs disagree without any sampling?*

Yes: near-tied logits can swap order under different rounding, and exact ties can be broken differently.

*Does sampling also search for the most likely sequence?*

No. Sampling aims to reproduce a distribution, not just its most probable outcome.

**Related topics**

- [Beam search](#beam-search)
- [Penalty](#penalty)
- [Prefill](cache.md#prefill) → [decode](cache.md#decode)
:::
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/greedy.svg
:alt: Greedy chooses sat at 0.40 over slept at 0.25. The next best token after sat is down at 0.50. The resulting two-token probability is 0.20.
:width: 100%

The first choice discards *slept* before its continuations are scored.
```

1. Complete *The cat* with two tokens. The most likely first token is *sat* at 40%, followed by *slept* at 25%.
2. Greedy search commits to *sat*. It never asks the model what would follow *slept*.
3. After *The cat sat*, the most likely next token is *down* at 50%.
4. The decoder returns **The cat sat down**. The model assigns this continuation a probability of $0.40\times0.50=20\%$.
5. For comparison, *soundly* has a 90% chance after *The cat slept*. That gives *slept soundly* a higher probability of $0.25\times0.90=22.5\%$.
:::
::::

&nbsp;

(beam-search)=
## Beam Search

::::{tab-set}
:::{tab-item} Insight
**What**: Beam search keeps up to $k$ competing output prefixes (**beams**) at each step.

**Why**: Best next token ≠ start of the best sequence.

**How**:

1. Initialize $k$ beams with the top $k$ first tokens.
2. Extend each live beam by every possible next token.
3. Score the **whole** candidate → keep the top $k$ across all parents.
4. Stop extending beams that reach EOS.
5. All beams finished or length limit reached → return the highest-scoring result.
:::
:::{tab-item} Math
Beam search compares entire prefixes so that a strong continuation can compensate for a weaker start.

**Notations**

- $Y_t=(y_1,\ldots,y_t)$: a length-$t$ prefix.
- $k\ge1$: beam width, an integer.
- $S(Y_t)$: cumulative log probability of the prefix.
- $\alpha\ge0$: strength of length normalization.

**Definitions**

- A **live** prefix can accept another token. Each live prefix contributes up to $V$ extensions.
- A **finished** prefix ends in EOS. In this variant, it keeps its score and competes for one of the $k$ slots.

**Equations**

Start with score zero for the empty prefix. Add the next token's log probability to score each extension:

$$
S(Y_t)=S(Y_{t-1})+\log P(y_t\mid X,Y_{<t}).
$$

Each added term is nonpositive, so raw scores can favor short outputs. For $t\ge1$, divide by $t^\alpha$ to adjust for length:

- $\alpha=0$ keeps the raw sum.
- $\alpha=1$ gives the mean log probability per token.
- [Google's neural machine translation system](https://arxiv.org/abs/1609.08144) instead divides by $((5+t)/6)^\alpha$ and adds a separate coverage penalty.

**Derivations**

1. Use the probability chain rule to express the prefix probability as a product.
2. Take the logarithm. It preserves the ranking of positive probabilities and turns multiplication into addition:

$$
S(Y_t)=\log P(Y_t\mid X)
=\sum_{i=1}^t\log P(y_i\mid X,Y_{<i}).
$$

All but the last term already belong to the parent score. Only the last term is new.
:::
:::{tab-item} Q&A
**Pros**

- A weaker start can recover without exploring the entire sequence tree.

**Cons**

- More beams → more forward work and cached state.
- Pruned prefixes can't recover; even a wide beam can miss the optimum.

*Why does length normalization leave the ranking unchanged for equal lengths?*

Every candidate score has the same positive divisor.

*Can both surviving beams come from the same parent?*

Yes: pruning is global, not one winner per parent.

**Related topics**

- [Greedy search](#greedy-search)
- [KV cache](cache.md#kv-cache)
:::
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/beam.svg
:alt: Width two retains sat and slept. Sat down scores 0.40 times 0.50, or 0.20. Slept soundly scores 0.25 times 0.90, or 0.225, overtaking sat down.
:width: 100%

Same first step as greedy search. At a two-token horizon, *slept soundly* wins despite its weaker start.
```

1. Complete *The cat* with two tokens. A beam width of 2 keeps both *sat* (40%) and *slept* (25%).
2. Ask the model for the next token after each prefix. The two prefixes give different predictions:
    - After *The cat sat*, *down* leads at 50%. The pair *sat down* has probability $0.40\times0.50=20\%$.
    - After *The cat slept*, *soundly* leads at 90%. The pair *slept soundly* has probability $0.25\times0.90=22.5\%$.
3. Compare all extensions by their two-token probabilities. Neither prefix has a stronger continuation than the one shown.
4. At the two-token limit, return **The cat slept soundly**. Keeping the second choice let its stronger continuation change the result.
:::
::::

&nbsp;

(sampling)=
## Sampling

Sampling draws the next token from a probability distribution, so one prompt can yield different continuations.

&nbsp;

(multinomial)=
### Multinomial

::::{tab-set}
:::{tab-item} Insight
**What**: Pure (ancestral) sampling draws from the **full vocabulary** at each step.

**Why**: No truncation or search → the output follows the model distribution when logits are unmodified.

**How**: Softmax → draw one token → append it → repeat.
:::
:::{tab-item} Math
Assign each token an interval whose width equals its probability. A single random number then selects the token.

**Notations**

- $C_i$: cumulative probability through token $i$, with $C_0=0$.
- $u$: a fresh uniform draw from $[0,1)$.

**Assumptions**

- Use any fixed token order for this draw. The probabilities sum to 1.
- For full model sampling, use the unmodified distribution at each prefix.

**Equations**

Add probabilities to locate the interval endpoints. Select the token whose interval contains $u$:

$$
C_i=\sum_{j=1}^i p_j,\qquad
y_t=v_i\ \text{if}\ C_{i-1}\le u<C_i.
$$

**Derivations**

1. A uniform draw hits an interval with probability equal to its width, $C_i-C_{i-1}=p_i$.
2. After each draw, update the prefix and recompute the probabilities.
3. Multiply the conditional probabilities by the chain rule. This gives the model's probability for the resulting sequence.
:::
:::{tab-item} Q&A
**Pros**

- No cutoff excludes rare but valid words.

**Cons**

- A vocabulary of $10^5$ tokens can have a large **total** tail mass even if each tail token is unlikely.
- One bad draw → changed context → subsequent predictions can compound the mistake.

*If a token has 40% probability, must it appear four times in ten runs?*

No: four is the expected count, not a quota; even zero has probability $0.6^{10}\approx0.6\%$ for independent runs.

*Why call it multinomial if only one token is drawn?*

One categorical draw is a multinomial trial with count 1.
Counts across independent draws follow a multinomial distribution when the probabilities stay fixed.

**Related topics**

- [Temperature](#temperature) → temperature sampling
- [Top-k](#top-k) → truncated sampling
:::
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/multinomial.svg
:alt: Probability intervals for sat, slept, ran, hid and ate span zero to one. A uniform draw of 0.72 falls between 0.65 and 0.85, selecting ran.
:width: 100%

The interval for *ran* occupies 20% of the line. A uniform draw lands there 20% of the time.
```

1. After *The cat*, the model gives *sat* 40%, *slept* 25%, *ran* 20%, *hid* 10%, and *ate* 5%.
2. Divide the line from 0 to 1 into five intervals in that order. More likely tokens get wider intervals.
3. The first two tokens cover 65% of the line. The next 20% belongs to *ran*, from 0.65 up to 0.85.
4. Suppose a uniform draw gives 0.72. It falls inside the interval for *ran*, even though *sat* has the widest interval.
5. The new prefix is **The cat ran**. The model uses this prefix to assign probabilities for the next draw.
:::
::::

&nbsp;

(top-k)=
### Top-k

::::{tab-set}
:::{tab-item} Insight
**What**: Sample from the $k$ most probable tokens.

**Why**: High temperature can give too much weight to unlikely tokens → cap the number of choices.

**How**:

1. Rank tokens by probability.
2. Keep the first $k$ → discard the rest.
3. Renormalize → sample.
:::
:::{tab-item} Math
Top-k fixes the number of candidates, but their combined probability determines how much each surviving probability increases.

**Notations**

- $k\in\{1,\ldots,V\}$: number of tokens to retain.
- $M_k$: total probability of the retained tokens before filtering.

**Assumptions**

- Rank tokens from highest to lowest probability. Break ties consistently to retain exactly $k$ tokens.

**Equations**

The top $k$ tokens have mass $M_k=\sum_{j=1}^k p_{(j)}$. Divide by this mass so their new probabilities sum to 1:

$$
q_{(i)}=\begin{cases}
p_{(i)}/M_k&i\le k,\\
0&i>k.
\end{cases}
$$

With $k=1$, the first token gets all the probability. With $k=V$, nothing changes.
:::
:::{tab-item} Q&A
**Pros**

- Fixed candidate budget independent of vocabulary size.

**Cons**

- Peaked distribution + large $k$ → weak alternatives survive.
- Flat distribution + small $k$ → many plausible alternatives disappear.

*Why did an implementation keep more than $k$ tokens?*

Masking scores **below** the $k$th score keeps every tie at the boundary; selecting exactly $k$ indices does not.

**Related topics**

- [Top-p](#top-p-nucleus)
- [Min-p](#min-p)
:::
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/top-k.svg
:alt: Top-k with k equal to 2 retains sat and slept, totaling 65%. Their new probabilities are 61.5% and 38.5%.
:width: 100%

The two highest-ranked tokens retain 65% of the original probability. They share the entire draw after filtering.
```

1. After *The cat*, allow only the two most likely tokens. These are *sat* at 40% and *slept* at 25%.
2. The decoder excludes *ran*, *hid*, and *ate*. Together they accounted for 35% of the original probability.
3. Divide each remaining probability by the 65% that survived. This preserves the preference for *sat* over *slept*.
4. Now *sat* covers the first $40/65\approx61.5\%$ of the draw range. *Slept* covers the remaining 38.5%.
5. A uniform draw of 0.72 falls in the second interval. The decoder returns **The cat slept** instead of the unfiltered result, *The cat ran*.
:::
::::

&nbsp;

(top-p-nucleus)=
### Top-p (Nucleus)

::::{tab-set}
:::{tab-item} Insight
**What**: Sample from the shortest list of top tokens covering at least $p$ of the probability mass (the **nucleus**).

**Why**: A fixed number of choices can be:

- Too many when one token dominates → admit weak alternatives.
- Too few when many tokens are plausible → lose variety.

**How**:

1. Sort tokens by decreasing probability.
2. Add tokens until the running total is **at least** $p$.
3. Keep the crossing token → renormalize → sample.
:::
:::{tab-item} Math
[Nucleus sampling](https://arxiv.org/abs/1904.09751) determines how many tokens are needed to reach a target probability.

**Notations**

- $p\in(0,1]$: target probability mass, not an individual token's probability.
- $C_r$: combined probability of the first $r$ tokens, with $C_0=0$.
- $m$: number of tokens retained.

**Definitions**

- The **nucleus** is the shortest prefix of the ranked list with total probability at least $p$.

**Assumptions**

- Rank tokens from highest to lowest probability. Break ties consistently.

**Equations**

Find the first rank at which the cumulative probability reaches the target:

$$
C_r=\sum_{j=1}^r p_{(j)},\qquad
m=\min\{r:C_r\ge p\}.
$$

The last token can take the total above the target: $C_{m-1}<p\le C_m$.
Divide by the **actual total** $C_m$, not the target $p$, so the probabilities sum to 1:

$$
q_{(i)}=\begin{cases}p_{(i)}/C_m&i\le m,\\0&i>m.\end{cases}
$$

:::
:::{tab-item} Q&A
**Pros**

- Same target, adaptive count: at 80%, one 90% favorite suffices; five equal tokens need four.

**Cons**

- A flat distribution can keep a long tail.
- A dominant token can turn sampling into a deterministic choice.

*What changes when the target moves from 65% to 66%?*

Suppose the first three tokens have probabilities of 40%, 25%, and 20%.

- At 65%, the first two meet the target exactly. The third gets no probability.
- At 66%, the first two fall short. The third now gets $20/85\approx23.5\%$.

**Related topics**

- [Top-k](#top-k) → fixed count
- [Min-p](#min-p) → relative floor
- [Sampler pipeline](#sampler-pipeline) → temperature before vs. after filtering
:::
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/top-p.svg
:alt: The first two tokens reach 65%, below the 80% target. Including ran reaches 85%, so three tokens survive.
:width: 100%

The token crossing the threshold stays. The nucleus contains 85%, not exactly 80%.
```

1. After *The cat*, keep enough of the most likely tokens to cover at least **80%** of the probability.
2. The first two tokens, *sat* (40%) and *slept* (25%), cover only 65%. The decoder needs another token.
3. Adding *ran* (20%) brings the total to 85%. The decoder keeps all of *ran* and excludes *hid* and *ate*.
4. Divide by 85% to redistribute the draw range. Together, *sat* and *slept* now cover the first $65/85\approx76.5\%$.
5. The remaining 23.5% belongs to *ran*. A uniform draw of 0.90 lands there, giving **The cat ran**.
:::
::::

&nbsp;

(min-p)=
### Min-p

::::{tab-set}
:::{tab-item} Insight
**What**: Sample from tokens with probability ≥ a fixed **fraction of the leader's probability**.

**Why**: A fixed count or cumulative mass doesn't tell us how weak a candidate is relative to the favorite.

**How**:

1. Find the highest probability.
2. Floor ← fraction × highest probability.
3. Keep tokens at or above the floor → renormalize → sample.
:::
:::{tab-item} Math
Min-p can compare each token with the leader using either probabilities or logits.

**Notations**

- $p_{\max}=\max_j p_j$: probability of the leader.
- $p_{\mathrm{base}}\in[0,1]$: minimum ratio to the leader.
- $s_i=z_i/\tau$: score after temperature scaling, with $\tau>0$.
- $s_{\max}=\max_j s_j$: largest scaled score.

**Definitions**

- The **floor** is the lowest probability that qualifies: $p_{\mathrm{base}}\,p_{\max}$.

**Equations**

Keep each token whose probability reaches the floor, including ties:

$$
\mathcal V_{\text{min-p}}=\{v_i:p_i\ge p_{\mathrm{base}}\,p_{\max}\}.
$$

Divide the retained probabilities by their sum before sampling.

**Derivations**

To apply the cutoff before softmax, compare scaled scores directly:

1. Divide each softmax probability by the largest one. The denominator cancels, giving $p_i/p_{\max}=\exp(s_i-s_{\max})$.
2. For $p_{\mathrm{base}}>0$, take logarithms. The logarithm preserves the inequality, so the token qualifies when $s_i\ge s_{\max}+\log p_{\mathrm{base}}$.

At zero, skip filtering instead of taking $\log 0$. At one, only the leaders survive.
:::
:::{tab-item} Q&A
**Pros**

- Strong leader → higher floor; weak leader → more room for alternatives.
- [Nguyen et al.](https://arxiv.org/abs/2407.01082) report gains in quality and diversity, especially at high temperatures:
    - Tasks: GPQA, GSM8K, AlpacaEval Creative Writing.
    - Models: Mistral and Llama 3 families, 1B–123B parameters.

**Cons**

- No count bound → a near-uniform distribution can pass almost everything.
- Combining cutoffs can remove more diversity than intended.

*Can min-p change the greedy winner?*

No. The floor cannot exceed the highest probability, so every tied leader survives. A fixed tie-breaking rule gives the same winner.

*Does renormalizing the survivors change which of them pass the same relative cutoff again?*

No: each surviving probability and the maximum scale by the same factor → their ratios stay fixed.

**Related topics**

- [Top-k](#top-k) → 2 slots → 65% kept
- [Top-p](#top-p-nucleus) → 80% target → 85% kept
- [Sampler pipeline](#sampler-pipeline) → combining filters
:::
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/min-p.svg
:alt: A 20% relative cutoff times the leading 40% probability gives an 8% floor. Hid at 10% stays. Ate at 5% is removed.
:width: 100%

Min-p of 0.20 means 20% of the leader, not a 20% absolute minimum.
```

1. After *The cat*, *sat* leads at 40%. Require each alternative to be at least one fifth as likely as *sat*.
2. One fifth of 40% is **8%**. This is why *hid* qualifies at 10%, even though its probability is below 20%.
3. Only *ate* falls below the cutoff at 5%. The other four tokens retain 95% of the original probability.
4. Divide by 95% and keep the tokens in descending order. *Hid* now covers the last $10/95\approx10.5\%$ of the draw range.
5. A uniform draw of 0.94 lands in that last interval. The decoder returns **The cat hid**.
:::
::::

&nbsp;

(sampler-pipeline)=
## Sampler Pipeline

::::{tab-set}
:::{tab-item} Insight
**What**: The sampler pipeline specifies the order of logit adjustments, filters and the final draw.

**Why**: Same settings + different order → different probabilities, even different eligible tokens.

- Temperature changes **mass**, not rank.
- Top-p measures cumulative mass; min-p measures ratios.

**How**:

1. Raw logits → penalties, biases and hard masks.
2. Divide by temperature.
3. Apply filters in order, measuring each cutoff on the current distribution.
4. Renormalize → sample.
:::
:::{tab-item} Math
Changing the order of temperature scaling and filtering matters when it changes which tokens survive.

**Notations**

- $A$: set of tokens kept by a filter.
- $M=\sum_{v_j\in A}p_j$: probability of that set before filtering.
- $q_i$: probability of $v_i$ after filtering.
- $T_\tau$: temperature scaling of the incoming probabilities.
- $F$: a filter that selects tokens and divides their probabilities by the retained mass.

**Assumptions**

- Use $\tau>0$ and $M>0$. Break ties consistently.
- Start both orders with the same probabilities at temperature 1.

**Equations**

Filtering removes tokens outside $A$ and makes the remaining probabilities sum to 1:

$$
q_i=\begin{cases}p_i/M&v_i\in A,\\0&v_i\notin A.\end{cases}
$$

Temperature scaling changes the ratios between probabilities:

$$
T_\tau(p)_i=\frac{p_i^{1/\tau}}{\sum_j p_j^{1/\tau}}.
$$

Draw one token from the final distribution, either $F(T_\tau(p))$ or $T_\tau(F(p))$.

**Derivations**

Suppose both orders retain the same set $A$.

1. **Filter first:** Raising $p_i/M$ to $1/\tau$ introduces the same factor $M^{-1/\tau}$ for every survivor.
2. **Scale first:** The softmax normalization also gives every survivor a common factor.
3. Dividing by the sum over $A$ cancels either factor. Both orders give each survivor $p_i^{1/\tau}/\sum_{v_j\in A}p_j^{1/\tau}$.

Top-k preserves the set because temperature preserves rank. Top-p and min-p can change the set because they use cumulative probabilities or ratios.
:::
:::{tab-item} Q&A
*Can engines disagree even at temperature 1?*

Start with 40%, 25%, 20%, 10%, 5%. Disable top-k; set top-p to 75% and min-p to 30% of the leader.

- [vLLM V1 0.10.2](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/sample/sampler.py): min-p first → floor 12% → three survive → $65/85\approx76.5\%$ → top-p keeps **two**.
- [Transformers 4.55.4](https://github.com/huggingface/transformers/blob/v4.55.4/src/transformers/generation/utils.py): top-p first → 65% falls short → keep three → all clear the relative floor → **three**.

*How do you isolate a mismatch with the same seed?*

1. Replay the first divergent prefix → compare token IDs and raw logits.
2. Compare scores and surviving IDs after each operation.
3. Same final probabilities → compare random streams and token order.

**Related topics**

- [Penalty](#penalty) → [temperature](#temperature)
- [Top-k](#top-k), [top-p](#top-p-nucleus), [min-p](#min-p)
:::
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/pipeline.svg
:alt: With top-p 0.80 and temperature 0.5, filtering first keeps sat, slept and ran. Applying temperature first gives the first two tokens 80.9% together, removing ran.
:width: 100%

Same logits and settings. Reversing two operations changes whether *ran* can be sampled.
```

1. After *The cat*, the model gives *sat* 40%, *slept* 25%, *ran* 20%, *hid* 10%, and *ate* 5%.
2. Set top-p to 80% and temperature to 0.5. Compare whether *ran* can still appear when only the order changes.
3. **Filter first:** The first two tokens cover only 65%, so the filter also keeps *ran*. Together they cover 85%.
4. The temperature step squares the three probabilities and rescales them. The chance of *ran* becomes $0.20^2/0.2625\approx15.2\%$.
5. **Temperature first:** Start again and square all five probabilities. The two largest now account for $(0.40^2+0.25^2)/0.275\approx80.9\%$ of the total.
6. The first two tokens already meet the target. The filter removes *ran*, so its chance falls to **zero**.
:::
::::

&nbsp;

(speculative-decoding)=
## Speculative Decoding

A cheap draft proposes several tokens for the target model to check in parallel.
One target pass can then emit multiple tokens.

&nbsp;

(exact-verification)=
### Exact Verification

::::{tab-set}
:::{tab-item} Insight
**What**: Exact verification accepts or corrects draft tokens while preserving the target distribution.

**Why**: Keeping every plausible guess would overproduce tokens the draft favors more than the target.

**How**:

1. Draft a block of $\gamma$ tokens sequentially.
2. Target scores all proposals + one bonus position in parallel.
3. Check proposals **left to right**, accepting the probability mass shared by draft and target.
4. First rejection → discard that token and everything after it → draw a replacement from the target's missing mass.
5. All accepted → draw a bonus token from the target, unless already at EOS or a limit.
:::
:::{tab-item} Math
The overlap between draft and target probabilities determines how often the verifier can keep a guess without changing the target distribution.

**Notations**

- $\gamma\ge1$: integer number of proposals in a block.
- $\tilde y_i$: proposal at position $i$ in the block, for $1\le i\le\gamma$.
- $q(v)$ and $p(v)$: draft and target probabilities of token $v$ at the same prefix.
- $a_v$: probability that the draft proposes $v$ **and** the verifier accepts it.
- $d_v$: target probability still missing for $v$ after acceptance.
- $R$: probability of rejecting a proposal at this prefix.
- $r(v)$: probability of choosing $v$ as the replacement, given rejection.

**Definitions**

- The **residual** distributes the missing probability among tokens the draft underrepresents.
- The positive part $[x]_+=\max(x,0)$ excludes tokens with no missing probability.

**Assumptions**

- Use the actual distributions after all sampling adjustments, over the same vocabulary.
- Draw each proposal $\tilde y_i$ from $q$ given the prompt, the committed output, and all earlier proposals in the block.
- Compare it with $p$ at that exact prefix. One causal target pass scores the $\gamma$ proposals and the bonus position.

**Equations**

For a proposed token $v$, the [acceptance rule](https://arxiv.org/abs/2211.17192) keeps all proposals that the draft does not overproduce:

$$
P(\text{accept}\mid v)=\min\left(1,\frac{p(v)}{q(v)}\right),\qquad q(v)>0.
$$

At the first rejection, discard the rest of the block. Draw one replacement from the residual:

$$
d_v=[p(v)-q(v)]_+,\qquad
r(v)=\frac{d_v}{\sum_u d_u}.
$$

If every proposal passes, draw the bonus token from the target unless generation has stopped.

**Derivations**

**Output probability.** A token can reach the output through acceptance or replacement.

1. Multiply the proposal probability by its acceptance probability. This gives $a_v=\min(p(v),q(v))$, including $a_v=0$ when $q(v)=0$.
2. Subtract the accepted mass from the target: $p(v)-a_v=d_v$.
3. Sum over tokens. Since the target probabilities sum to 1, $R=1-\sum_v a_v=\sum_v d_v$.
4. If $R=0$, every proposal passes. Otherwise, combine the two ways to emit $v$:

$$
P(\text{emit }v)=a_v+R\,r(v)=a_v+d_v=p(v).
$$

This holds at each accepted prefix. The chain rule therefore gives the target sequence distribution.

**Acceptance probability.** Let $\alpha$ be the probability of accepting a proposal at this prefix.

1. Sum $a_v$ over tokens. No method preserving both distributions can match more than the smaller probability for each token.
2. Substitute $\min(a,b)=(a+b-|a-b|)/2$. Both distributions sum to 1, so:

$$
\begin{aligned}
\alpha&=\sum_v\min(p(v),q(v))\\
&=1-\tfrac12\sum_v|p(v)-q(v)|\\
&=1-D_{\mathrm{TV}}(p,q).
\end{aligned}
$$

The total variation distance $D_{\mathrm{TV}}$ measures the unmatched mass. Identical distributions give $\alpha=1$.

**Idealized speedup.** Let $L$ count emitted tokens per iteration and $c$ be the time per draft token in target-step units.

- **Assumptions:** Use independent acceptance decisions with constant probability $\alpha$ and no early stop.
- Charge one target step for parallel verification. Ignore other overhead.

1. A replacement or bonus guarantees one token. Emitting at least $j+1$ tokens requires the first $j$ proposals to pass.
2. Thus $P(L\ge j+1)=\alpha^j$ for $0\le j\le\gamma$. Sum these probabilities to get $\mathbb E[L]=\sum_{j=0}^{\gamma}\alpha^j$.
3. Subtract $\alpha$ times the sum to cancel the middle terms. For $\alpha=1$, count the terms directly.
4. Divide the expected output by the iteration time to compare with ordinary decoding:

$$
\begin{aligned}
\mathbb E[L]&=\begin{cases}
(1-\alpha^{\gamma+1})/(1-\alpha)&\alpha<1,\\
\gamma+1&\alpha=1,
\end{cases}\\
\text{speedup}&\approx\frac{\mathbb E[L]}{1+\gamma c}.
\end{aligned}
$$
:::
:::{tab-item} Q&A
**Pros**

- Exact verification preserves the target distribution even with an inaccurate draft.
- Small batches are often limited by memory bandwidth → checking several positions together shares the cost of loading weights.

**Cons**

- First rejection invalidates the remaining guesses and their cached state.
- Low acceptance, an expensive draft or a compute-bound batch can erase the speedup.

*Why not draw the replacement from the target itself?*

For (*by*, *on*), the draft assigns $(0.7,0.3)$ and the target assigns $(0.4,0.6)$.
Accepted mass is $(0.4,0.3)$ → rejection probability $0.3$.

- Residual draw → $(0.4,0.3)+0.3(0,1)=(0.4,0.6)$.
- Target draw → $(0.4,0.3)+0.3(0.4,0.6)=(0.52,0.48)$ → too much *by*.

*What changes for a greedy target?*

Accept iff the proposal matches the target's chosen maximum; otherwise emit that maximum and stop the block.

*Why not make $\gamma$ huge?*

For $\alpha<1$, yield is bounded by $1/(1-\alpha)$ while draft cost grows linearly → compare **time per emitted token**, including cache handling.

**Related topics**

- [Decode](cache.md#decode) and [KV cache](cache.md#kv-cache)
- [Medusa](#medusa) → extra heads
- [EAGLE](#eagle) → predicted features
- [Prompt lookup](#prompt-lookup) → copied tokens
:::
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/speculation.svg
:alt: A draft proposes sat, by, the. The target accepts sat, rejects by, and discards the dependent third guess. A residual draw supplies on. If all guesses pass, the target supplies a bonus token.
:width: 100%

Verification is parallel. Acceptance is a prefix: the first rejection makes every later guess depend on the wrong history.
```

1. After *The cat*, the draft proposes *sat by the*. The target scores all three guesses in one pass.
2. Suppose the verifier accepts *sat*. It now checks *by* after *The cat sat*, where only two tokens are possible:
    - The draft gives *by* 70% and *on* 30%.
    - The target gives *by* 40% and *on* 60%.
3. The draft proposes *by* too often. To keep only 40% of all draws as *by*, accept $40/70\approx57.1\%$ of those proposals.
4. Suppose the uniform draw is 0.80. It exceeds the acceptance probability, so the verifier rejects *by*.
5. Only *on* has missing probability: the target needs 60% but the draft supplies 30%. The replacement must be **on**.
6. Discard *the* because the draft predicted it after *by*, not *on*. The next iteration starts from **The cat sat on**.
:::
::::

&nbsp;

(medusa)=
### Medusa

::::{tab-set}
:::{tab-item} Insight
**What**: Medusa replaces a separate draft model with extra decoding heads on the target's last hidden state.

**Why**: A separate model must be trained or selected, loaded and served alongside the target.

**How**:

1. Ordinary head → choose the next token (**root**).
2. Extra heads → predict later positions in parallel from the same state.
3. Combine candidates into branches below the root.
4. Verify the tree in one pass → keep an accepted prefix.
:::
:::{tab-item} Math
Each extra head predicts a different future position, so its candidates multiply the number of paths to verify.

**Notations**

- $h_t$: hidden state after token $t$.
- $K$: number of extra heads, indexed by $k=1,\ldots,K$.
- $b_k$: number of distinct candidates from head $k$, with $1\le b_k\le V$.

**Definitions**

- The ordinary head uses $h_t$ to select the **root** at position $t+1$.
- Extra head $k$ uses the same $h_t$ to predict position $t+k+1$, without seeing the earlier choices.
- [Tree attention](https://arxiv.org/html/2401.10774v3#S2.F2) lets each node attend only to the shared context, its ancestors, and itself.

**Assumptions**

- Start with one root and keep every combination of head candidates. Count shared prefixes only once.

**Equations**

Count complete paths to measure the number of alternatives. Count nodes to measure the number of token positions to verify:

$$
\begin{aligned}
\text{paths}&=\prod_{k=1}^K b_k,\\
\text{nodes}&=1+\sum_{i=1}^K\prod_{k=1}^i b_k.
\end{aligned}
$$

**Derivations**

1. Each head extends every current path by $b_k$ choices. Multiplication gives the number of paths through that level.
2. Each distinct prefix contributes one node. Sum the counts across levels and add one for the root.

Pruning branches reduces the number of positions the target must verify.
:::
:::{tab-item} Q&A
**Pros**

- Shared backbone → no separate draft model to serve.
- Multiple branches give the verifier alternatives when individual top guesses disagree.

**Cons**

- Later heads don't see which earlier proposal wins.
- More branches → more nodes to score and cache.

*How do Medusa-1 and Medusa-2 differ?*

Reported speedups on Vicuna-7B over the Hugging Face baseline ([Cai et al., §3.1](https://arxiv.org/html/2401.10774v3#S3.SS1)):

- **Medusa-1:** Train the heads with a frozen backbone ($2.18\times$).
- **Medusa-2:** Warm up the heads, then train the backbone and heads jointly ($2.83\times$).

*Does a frozen backbone guarantee lossless sampling?*

No: freezing preserves the original logits, but **typical acceptance** can change the output distribution; exact verification must preserve the chosen target rule.

**Related topics**

- [Exact verification](#exact-verification)
- [EAGLE](#eagle)
:::
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/medusa.svg
:alt: From the state after cat, the ordinary head selects sat as the root. Extra heads 1 and 2 propose on and the at the next two positions.
:width: 100%

All three heads use the state after *cat*. The extra heads predict *on* and *the* before they know the first choice.
```

1. After *The cat*, the ordinary head selects *sat*. Two extra heads use the same state to predict the following two positions in parallel.
2. The first extra head proposes *on* and the second proposes *the*. Together the three heads suggest *sat on the*.
3. Suppose the first extra head also keeps *by*. This adds a second candidate, *sat by the*, without another prediction from the second head.
4. The target checks both paths together. Its greedy choice after *The cat sat* is *on*, so the path through *by* drops out.
5. After *The cat sat on*, the target prefers *the*. The decoder keeps all three tokens and continues from **The cat sat on the**.
:::
::::

&nbsp;

(eagle)=
### EAGLE

::::{tab-set}
:::{tab-item} Insight
**What**: Original EAGLE drafts at the **feature level** using the token just selected.

**Why**:

1. Hidden features can be easier to predict than discrete tokens.
2. One state can yield different sampled tokens → features alone leave the next branch ambiguous.

**How**:

1. Pair features with tokens shifted **one step ahead**.
2. A lightweight autoregressive module predicts the next feature.
3. Reuse the frozen language-model head → draft tokens → verify with the target.
:::
:::{tab-item} Math
EAGLE predicts the feature **after** a chosen token so the model can propose the **following** token.

**Notations**

- $x_i$: token at position $i$ in the combined prompt and continuation.
- $h_i\in\mathbb R^d$: second-to-top-layer feature of width $d$ after $x_i$.
- $\hat h_i\in\mathbb R^d$: estimate of that feature from the draft module $f$.
- $W\in\mathbb R^{V\times d}$: output projection shared with the target.
- $q_{t+2}$: draft distribution over the $V$ tokens at position $t+2$.

**Assumptions**

- Use [original EAGLE](https://arxiv.org/abs/2401.15077). The target has processed tokens through position $t$ and already selected $x_{t+1}$.

**Equations**

Pair each feature $h_i$ with the next token $x_{i+1}$. This shift tells the predictor which continuation to follow:

$$
\hat h_{t+1}=f(h_{1:t},x_{2:t+1}).
$$

The frozen output head converts the predicted feature into one logit per token. Softmax gives the next draft distribution:

$$
q_{t+2}=\operatorname{softmax}(W\hat h_{t+1}).
$$

To extend the draft, pair $\hat h_{t+1}$ with the newly proposed $x_{t+2}$. The target still verifies the proposals.
:::
:::{tab-item} Q&A
**Pros**

- The predicted feature depends on the branch actually taken.
- Exact verification can preserve target sampling despite imperfect features.

**Cons**

- Needs a trained draft module and access to internal model features.
- Feature errors can accumulate as drafts grow.

*What speedup did the original paper measure?*

On LLaMA2-Chat 70B, [Li et al.](https://arxiv.org/abs/2401.15077) report $2.7$–$3.5\times$ latency speedup and roughly doubled throughput; these are workload-specific measurements.

**Related topics**

- [Medusa](#medusa)
- [Exact verification](#exact-verification)
:::
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/eagle.svg
:alt: The feature at cat plus the selected token sat predict a new feature. The language model head uses that feature to propose on. Choosing slept instead conditions the next feature on a different token.
:width: 100%

Unlike independent future heads, the next feature depends on the token actually selected.
```

1. The target processes *The cat*. Its feature after *cat* is the same whether the next draw gives *sat* or *slept*.
2. The draft module receives both the feature and the token actually selected. Compare two possible draws:
    - With *sat*, the module predicts the feature after *The cat sat*. The output head uses that prediction to propose *on*.
    - With *slept*, it predicts the feature after *The cat slept* instead. The same output head now proposes *soundly*.
3. Suppose the target selected *slept*. The verifier checks *soundly* against the target distribution after *The cat slept*.
4. If the proposal passes, the decoder continues from **The cat slept soundly**. It never needs to draft the *sat* branch in this run.
:::
::::

&nbsp;

(prompt-lookup)=
### Prompt Lookup

::::{tab-set}
:::{tab-item} Insight
**What**: Draft by copying the continuation of an earlier matching token sequence.

**Why**: Extractive tasks often repeat the input verbatim → the context already contains useful guesses.

**How**:

1. Match the last $n$ tokens against earlier context.
2. Hit → copy the next few tokens **after** the match → verify.
3. Miss → fall back to ordinary decoding.
:::
:::{tab-item} Math
Verification determines how often to keep a copied token so its output probability matches the target.

**Notations**

- $n\ge1$: integer length of the matching suffix in tokens.
- $c$: next token copied from the earlier match.
- $p(v)$ and $q(v)$: target and draft probabilities of token $v$ at the current prefix.
- $r(v)$: probability of replacing the rejected token with $v$.

**Assumptions**

- [Prompt lookup](https://github.com/apoorvumang/prompt-lookup-decoding) finds an earlier match with a continuation. Resolve ties deterministically, so $q(c)=1$.
- Use [exact verification](#exact-verification) at each position reached in the copied span.

**Equations**

The acceptance probability equals the target's probability of the copied token:

$$
P(\text{accept}\mid c)=\min(1,p(c)/q(c))=p(c).
$$

If $p(c)=1$, always accept. Otherwise, a rejection requires a different token:

$$
r(v)=
\begin{cases}
0 & v=c,\\
p(v)/(1-p(c)) & v\ne c.
\end{cases}
$$

**Derivations**

1. Acceptance already supplies all the target probability for $c$. The replacement must give it zero probability.
2. The remaining tokens have total probability $1-p(c)$. Divide by this total to preserve their relative odds.
:::
:::{tab-item} Q&A
**Pros**

- No extra draft weights or training.
- Useful for retrieval, summarization and edits with long copied spans.

**Cons**

- Little verbatim overlap → few matches, but lookup still costs time.
- A repeated phrase can have several different continuations.

*Why not always use the longest possible suffix?*

Long matches can narrow down the intended continuation but are rarer → shorten the suffix on a miss or skip drafting.

**Related topics**

- [Exact verification](#exact-verification)
- [Greedy search](#greedy-search)
:::
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/prompt-lookup.svg
:alt: The current suffix cat sat matches an earlier cat sat in the prompt. The following tokens on the mat become a proposed continuation.
:width: 100%

The matching phrase locates the draft. Only the words after the match are proposed.
```

1. The prompt contains *The cat sat on the mat*. Later, the generated text ends with *The cat sat*.
2. Look for the last two tokens, *cat sat*, earlier in the prompt. The match locates a possible continuation.
3. Copy the next three tokens, *on the mat*, as a draft. The matching words already appear in the output.
4. Suppose the target's greedy choices agree with *on* and *the*. After *The cat sat on the*, it prefers *rug* to *mat*.
5. Keep the two confirmed tokens and replace *mat* with *rug*. The output now ends with **The cat sat on the rug**.
:::
::::

&nbsp;

(constrained-decoding)=
## Constrained Decoding

::::{tab-set}
:::{tab-item} Insight
**What**: Mask every token that would make the output incompatible with a formal grammar.

**Why**: A prompt requests valid JSON or a tool call; one stray token can still break the parser.

**How**:

1. Compile the supported schema or grammar into a parser.
2. Current parser state → allowed next tokens.
3. Illegal logits → $-\infty$ → renormalize → select a legal token.
4. Advance through the **entire token** → permit EOS only in an accepting state.
:::
:::{tab-item} Math
Masking checks whether a valid completion **exists**, not how **likely** the model is to produce one.

**Notations**

- $s$: parser state after the current prefix.
- $A(s)$: set of tokens that still permit a valid completion.
- $p(v)$ and $p_{\mathrm{mask}}(v)$: probabilities of token $v$ before and after masking.
- $Z_s$: total probability of the allowed tokens before masking.
- $G$: event that the unmasked model finishes with a valid sequence.

**Assumptions**

- Fix the same prefix for all probabilities. Require $Z_s>0$ to sample after masking.
- For comparison with conditioning on $G$, require $P(G)>0$.

**Equations**

The local mask sets illegal probabilities to zero. Divide the rest by $Z_s=\sum_{u\in A(s)}p(u)$:

$$
p_{\mathrm{mask}}(v)=\frac{p(v)\,\mathbf 1[v\in A(s)]}{Z_s}.
$$

[Conditioning on a valid result](https://arxiv.org/abs/2405.21047) instead weights each token by the chance of finishing successfully after it:

$$
P(v\mid G)=\frac{p(v)P(G\mid v)}{P(G)}.
$$

**Derivations**

1. Multiply $p(v)$ by $P(G\mid v)$ to get the joint probability of choosing $v$ and finishing with a valid sequence.
2. Divide by $P(G)$ to restrict the comparison to successful sequences. This is Bayes' rule.

Suppose two equally likely legal tokens have completion probabilities of 0.9 and 0.1.
Masking gives **50:50** odds between them, but conditioning gives **90:10**.
:::
:::{tab-item} Q&A
**Pros**

- Enforces supported syntax at inference time without retraining.
- A finite-state index can avoid scanning the vocabulary at each step.

**Cons**

- Valid syntax ≠ correct answer; a length limit can still interrupt the structure.
- Masking changes the model distribution and can force unlikely tokens.
- Nested structures may require a stack rather than a finite-state machine.

*Why does a character-level check sometimes let invalid text through?*

One token can cross a grammar boundary → check every character or byte in its decoded form, not just the first.

*What if no allowed token has a finite logit?*

1. Check whether a prior cutoff removed every legal option → apply the grammar mask first.
2. Check tokenizer alignment and parser state → handle failure explicitly instead of normalizing zero mass.

*Which checks can be precomputed?*

- Regular expressions → index allowed token IDs by finite state.
- [XGrammar](https://arxiv.org/abs/2411.15100) → precheck context-independent tokens; use a persistent stack for context-dependent checks.
    - The authors report up to $100\times$ faster grammar processing, **not** $100\times$ faster generation.
    - Overlap grammar processing with GPU execution → near-zero added latency in their end-to-end tests.

**Related topics**

- [Sampler pipeline](#sampler-pipeline)
- [Test-time search](#test-time-search)
:::
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/constraints.svg
:alt: With a required answer of yes or no, the model assigns 50% to maybe, 30% to yes and 20% to no. Masking maybe leaves yes at 60% and no at 40%.
:width: 100%

The most likely token can be illegal. The remaining tokens keep their relative odds.
```

1. A form accepts exactly *yes* or *no*. Assume each answer takes one token.
2. The model favors *maybe* at 50%. It assigns 30% to *yes* and 20% to *no*.
3. No continuation can turn *maybe* into a valid answer. The decoder removes it before sampling.
4. The legal answers hold only 50% of the original probability. Dividing by that total gives *yes* 60% and *no* 40%.
5. Put *yes* first in the draw range. A uniform draw of 0.42 falls inside its first 60%, so the decoder emits **yes**.
6. The form permits no more text. The only legal next token ends the sequence.
:::
::::

&nbsp;

(test-time-search)=
## Test-Time Search

Test-time search compares complete solutions by [scoring each one](#best-of-n) or [counting final answers](#self-consistency).
Extra attempts can uncover a correct answer without retraining.

&nbsp;

(best-of-n)=
### Best-of-N

::::{tab-set}
:::{tab-item} Insight
**What**: Best-of-N returns the highest-scoring of $N$ sampled completions.

**Why**: Checking a proposed solution can be easier than generating one.

**How**:

1. Sample $N$ independent completions from the same policy.
2. Score each with a programmatic verifier or a learned reward model.
3. Rerank → return the maximum.
:::
:::{tab-item} Math
Best-of-N needs two things to succeed: a correct solution in the pool and a verifier that selects one.

**Notations**

- $\pi_{\mathrm{ref}}$: distribution that generates each candidate for the fixed prompt $X$.
- $Y^{(i)}$: candidate $i$, for $1\le i\le N$.
- $R(X,Y^{(i)})$: verifier score for candidate $i$.
- $s\in[0,1]$: probability that one candidate is correct.
- $H$: event that the pool contains a correct solution.
- $S$: event that the selected solution is correct.
- $\pi_{\mathrm{BoN}}$: distribution of the selected solution across repeated pools.

**Definitions**

- **Coverage** $P(H)$ measures how often at least one candidate is correct.
- **Selection accuracy given coverage** $P(S\mid H)$ measures how often the verifier succeeds when a correct choice exists.

**Assumptions**

- Draw $N\ge1$ candidates independently from the same distribution.
- Use a fixed scoring rule and a fixed ranking to break ties. Return a candidate without editing it.

**Equations**

The verifier returns $Y^{(i^*)}$, the candidate with the highest score:

$$
i^*=\arg\max_{1\le i\le N}R(X,Y^{(i)}).
$$

For $P(H)>0$, separate the chance of finding a correct candidate from the chance of selecting one:

$$
P(H)=1-(1-s)^N,\qquad
P(S)=P(H)P(S\mid H).
$$

The [Kullback–Leibler (KL) divergence](../../math/info.md#kl-divergence) measures how far reranking moves the output distribution from the original one.
With natural logarithms, [Beirami et al.](https://arxiv.org/abs/2401.01879) give this upper bound in nats:

$$
D_{\mathrm{KL}}(\pi_{\mathrm{BoN}}\Vert\pi_{\mathrm{ref}})
\le\log N-\frac{N-1}{N}.
$$

The bound grows at most logarithmically. It is not the actual divergence in general. With one candidate, both sides are zero.

**Derivations**

1. One candidate fails with probability $1-s$. Independence gives probability $(1-s)^N$ that all candidates fail.
2. Subtract this probability from 1 to get coverage. If coverage is zero, selection cannot succeed.
3. A correct selection requires a correct candidate. Thus $P(S)=P(S\cap H)$, which factors into coverage and conditional selection accuracy.
:::
:::{tab-item} Q&A
**Pros**

- A perfect verifier succeeds whenever the pool contains a correct solution.
- No generator update; the verifier can be swapped independently.

**Cons**

- Pay generation and scoring costs on **every** query.
- Learned reward is a proxy → larger pools can surface wrong answers that exploit scoring errors.

*When does doubling the sample budget buy almost nothing?*

Suppose each attempt succeeds half the time. With 10 independent attempts, $1-2^{-10}\approx99.9\%$ of pools contain a correct solution.
Even a perfect verifier gains less than 0.1 percentage point from 10 more attempts.

*Why can selected accuracy fall while more pools contain a correct answer?*

Inspect only pools containing a correct answer: if the verifier increasingly ranks a false positive first, ranking errors can outweigh the coverage gain.

*How can the search cost be moved into training?*

Use checked winners as supervised fine-tuning data (**rejection sampling fine-tuning**) → the model can learn better responses, but also inherit unchecked verifier errors.

*How should a trained policy be compared with reranking?*

Compare reward at the same KL divergence from the base policy. Then compare costs: training updates weights up front, while reranking needs $N$ samples per request.

**Related topics**

- [Reward hacking](../rh.md)
- [RLHF](../post/rl.md#rlhf) and [supervised fine-tuning](../post/sft.md#sft)
- [Self-consistency](#self-consistency)
:::
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/best-of-n.svg
:alt: Five verifier scores are 0.65, 0.91, 0.80, 0.41 and 0.74. The largest is 0.91 for solution B, whose answer 10 is incorrect.
:width: 100%

The verifier selects B. A higher proxy score need not mean a better answer.
```

1. Ask the model to solve $3\times4$ five times. Solutions A, C, and E give 12, while B and D give 10.
2. A learned verifier scores each complete solution. It does not check the multiplication directly.
3. B scores 0.91, higher than any other solution. Even C, the highest-scoring correct solution, scores only 0.80.
4. Best-of-N returns B's answer, **10**. The other solutions do not vote, so three correct answers cannot overrule B.
5. The correct answer, **12**, was in the pool. The failure occurred during selection, not generation.
:::
::::

&nbsp;

(self-consistency)=
### Self-Consistency

::::{tab-set}
:::{tab-item} Insight
**What**: Self-consistency returns the most frequent **final answer** across sampled reasoning paths.

**Why**: Different correct paths can converge on one answer even when no single path dominates.

**How**:

1. Sample $N$ independent solutions with varied reasoning.
2. Extract each final answer → normalize equivalent forms.
3. Count one vote per sample → return the most frequent answer.
:::
:::{tab-item} Math
[Self-consistency](https://arxiv.org/abs/2203.11171) estimates the probability of an answer by combining every reasoning path that leads to it.

**Notations**

- $Y^{(i)}$: sampled solution $i$, for $1\le i\le N$.
- $g(Y)$: normalized final answer extracted from solution $Y$.
- $a$: a possible answer; $\hat a$: the answer selected by voting.
- $\hat P(a\mid X)$: fraction of sampled solutions that give $a$.

**Definitions**

- The **answer probability** combines the probabilities of all solutions with that answer.
- The **mode** is an answer with the highest probability or vote count.

**Assumptions**

- Draw $N\ge1$ solutions independently from the same distribution for a fixed prompt.
- Assign each solution one answer. Use a consistent rule for equivalent forms and a fixed rule for ties.

**Equations**

Sum over solutions, not just the most likely path:

$$
P(a\mid X)=\sum_{Y:g(Y)=a}P(Y\mid X).
$$

Enumerating every solution is usually impractical. Estimate each probability with its vote share and select the largest:

$$
\begin{aligned}
\hat P(a\mid X)&=\frac1N\sum_{i=1}^N\mathbf 1[g(Y^{(i)})=a],\\
\hat a&=\arg\max_a\hat P(a\mid X).
\end{aligned}
$$

**Derivations**

1. Each indicator equals 1 when the solution gives $a$ and 0 otherwise. Its expected value is $P(a\mid X)$.
2. Averaging the indicators preserves that expectation. The vote share estimates the answer probability, not the probability that the answer is correct.
3. Every answer has the same denominator $N$. Comparing counts therefore gives the same winner as comparing shares.
:::
:::{tab-item} Q&A
**Pros**

- No learned verifier, reward model or extra training.
- Agreement can survive an isolated reasoning mistake.

**Cons**

- Needs extractable, comparable answers → difficult for open-ended text.
- More samples cost more and can reinforce a consistent error.

*Does the winner need more than half the votes?*

No: counts 4, 3, 3 give a unique mode with only 40%; a tie for first needs a separate rule.

*Why normalize before counting?*

For an exact numeric task, $1/2$, $0.5$ and $50\%$ are one answer → counting raw strings splits three votes.

**Related topics**

- [Test-time search](#test-time-search)
- [Best-of-N](#best-of-n)
:::
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/self-consistency.svg
:alt: Solutions A, C and E answer 12. B and D answer 10. Grouping by answer gives 12 three votes against two for 10.
:width: 100%

Different solutions count toward the same answer. Here 12 wins despite B having the highest individual score.
```

1. Ask the model to solve $3\times4$ five times. Read the final answer from each solution, regardless of its verifier score.
2. Suppose A adds $4+4+4$ and C adds $3+3+3+3$. Both give 12, so their votes belong together.
3. Count one vote per solution:
    - A, C, and E give **12**, for three votes.
    - B and D give **10**, for two votes.
4. Self-consistency returns **12**. B has the highest individual verifier score, but it still contributes only one vote for 10.
:::
::::
