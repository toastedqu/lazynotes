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

:::{div}
:class: decoding-index

[Temperature](#temperature) · [Penalty](#penalty) · [Search](#greedy-search) · [Sampling](#sampling) · [Pipeline](#sampler-pipeline) · [Speculation](#speculative-decoding) · [Constraints](#constrained-decoding) · [Test-time search](#test-time-search)
:::

::::{tab-set}
:::{tab-item} Insight
- **What**: Decoding turns next-token probabilities into an output sequence.
- **Why**: The model scores the options; it doesn't choose one.
    - One likely continuation → search for a high-probability sequence.
    - Several plausible continuations → sample for variety.
- **How**:
    1. Prompt + output so far → model → one score (**logit**) per token.
    2. Logits → probabilities → select **one** token.
    3. Append it → new context → repeat until end-of-sequence (EOS) or a limit.
:::
:::{tab-item} Math
**Notation**

- $X$: input sequence.
- $Y=(y_1,\ldots,y_T)$: output of length $T$, including EOS if generated.
- $Y_{<t}$: output **before** step $t$.
- $\mathcal V$: vocabulary; $v_i$ is token $i$.
- $z_{ti}$: logit of $v_i$ at step $t$.
- $\tau>0$: temperature; $\tau=1$ gives the model distribution.

**Token probability · softmax**

$$
p_i(\tau)=P_\tau(y_t=v_i\mid X,Y_{<t})
=\frac{\exp(z_{ti}/\tau)}{\sum_{j=1}^{|\mathcal V|}\exp(z_{tj}/\tau)}.
$$

**Sequence probability · chain rule**

$$
P(Y\mid X)=\prod_{t=1}^{T}P(y_t\mid X,Y_{<t}).
$$

**Maximum-probability search**

$$
Y_*=\arg\max_Y P(Y\mid X).
$$

- Each factor depends on earlier choices → maximizing each factor separately need not maximize the product.
- Sampling has a different objective: reproduce a distribution, not just its mode.
:::
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/decoding.svg
:alt: After The cat, the five possible next tokens are sat 40%, slept 25%, ran 20%, hid 10% and ate 5%. Selecting sat extends the prefix to The cat sat.
:width: 100%

Each word represents one token. Selecting *sat* changes the context for the next prediction.
```

1. *The cat* → *sat* 40%, *slept* 25%, *ran* 20%, *hid* 10%, *ate* 5%.
2. Pick the highest probability → *sat* → **The cat sat**.
3. Predict again: suppose *down* now leads at 50% → **The cat sat down**.
4. Stop at a two-token limit → probability of this pair $=0.40\times0.50=20\%$.
:::
:::{tab-item} Q&A
**Why not reuse the first distribution for the second token?**

That would score *down* after *The cat*, not after *The cat sat*: the two predictions condition on different prefixes.
:::
:::{tab-item} Refs
**Related topics**

- [Greedy search](#greedy-search) vs. [beam search](#beam-search)
- [Sampling](#sampling)
- [Prefill](cache.md#prefill) → [decode](cache.md#decode)

**References**

- Transformer decoder and output probabilities · {cite:p}`vaswani2017attention`
:::
::::

&nbsp;

(temperature)=
## Temperature

::::{tab-set}
:::{tab-item} Insight
- **What**: Temperature controls randomness by changing the **gaps** between logits without changing their rank.
- **Why**: The same favorite can be a near certainty or just slightly more likely than the alternatives.
- **How**: Divide logits by $\tau$ → softmax → sample.
    - $0<\tau<1$ → gaps ↑ → sharper preferences.
    - $\tau=1$ → original probabilities.
    - $\tau>1$ → gaps ↓ → flatter probabilities.
:::
:::{tab-item} Math
**Boltzmann distribution**

- State $i$ ↔ token $i$.
- Energy $E_i$ ↔ **negative** logit $-z_i$: low energy and high logit both favor selection.
- Boltzmann constant $k_B$ × absolute temperature $T$ ↔ $\tau$.

$$
p_i\propto e^{-E_i/(k_BT)}
\quad\Rightarrow\quad
p_i(\tau)=\frac{e^{z_i/\tau}}{\sum_j e^{z_j/\tau}}.
$$

**From probabilities instead of logits**

1. At $\tau=1$, let $Z=\sum_j e^{z_j}$ → $e^{z_i}=Zp_i(1)$.
2. Raise to $1/\tau$ → the common factor $Z^{1/\tau}$ cancels on normalization.

$$
p_i(\tau)=\frac{p_i(1)^{1/\tau}}{\sum_j p_j(1)^{1/\tau}},
\qquad
\frac{p_i(\tau)}{p_j(\tau)}=e^{(z_i-z_j)/\tau}.
$$

**Limits**

- $\tau\to0^+$ → uniform over tied maxima, deterministic for a unique maximum.
- $\tau\to\infty$ → uniform over finite logits; masked tokens stay excluded.
:::
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/temperature.svg
:alt: With the same logits, sat has about 58% at temperature 0.5, 40% at 1 and 30% at 2. Its rank stays first.
:width: 100%

Lower temperature magnifies the lead of *sat*. Higher temperature spreads probability across alternatives.
```

1. At $\tau=1$, *sat* vs. *ran* → $40:20=2:1$.
2. Halve $\tau$ → square each probability → divide by their sum, $0.275$.
3. *Sat* rises to $0.40^2/0.275\approx58.2\%$ → odds **4:1**.
4. Double $\tau$ from 1 instead → square roots → *sat* ≈ 30%, odds **$\sqrt2:1$**.
:::
:::{tab-item} Pros & Cons
**Pros**

- One control for concentration across the entire vocabulary.

**Cons**

- High $\tau$ can give implausible tokens too much probability.
- No rank change → can't dislodge a repetitive greedy winner.
:::
:::{tab-item} Q&A
**Does setting $\tau=0$ divide by zero?**

APIs that support zero typically switch to greedy selection instead of evaluating the formula.

**Can I rescale just the five probabilities returned by an API?**

You can recover their new **odds**; exact probabilities need the omitted tail's contribution to the normalizer.
:::
:::{tab-item} Refs
**Related topics**

- [Multinomial sampling](#multinomial)
- [Sampler pipeline](#sampler-pipeline)

**References**

- [Temperature scaling in Transformers](https://huggingface.co/docs/transformers/en/internal/generation_utils#transformers.TemperatureLogitsWarper)
:::
::::

&nbsp;

(penalty)=
## Penalty

::::{tab-set}
:::{tab-item} Insight
- **What**: A penalty lowers the logits of previously seen tokens.
- **Why**:
    1. A likely phrase gets picked → it becomes part of the context.
    2. New context still favors the same phrase → pick it again → **repetition loop**.
- **How**: Adjust logits before temperature scaling.
    - **Frequency** → subtract for every occurrence.
    - **Presence** → subtract once if seen.
    - **Repetition** → scale each seen logit toward a lower score.
:::
:::{tab-item} Math
**History · vLLM convention**

- $z_i$: current logit of token $v_i$.
- $n_i$: count of $v_i$ in the output so far.
- $H$: tokens seen in the prompt **or** output.
- $\alpha,\beta\ge0$: frequency and presence costs; $\rho>1$: repetition factor.

**Adjusted logits · each rule applied separately**

| Penalty | New logit |
|:--|:--|
| Frequency | $z_i-\alpha n_i$ |
| Presence | $z_i-\beta\,\mathbf 1[n_i>0]$ |
| Repetition | $z_i/\rho$ if $v_i\in H$ and $z_i>0$ |
| | $\rho z_i$ if $v_i\in H$ and $z_i\le0$ |
| | $z_i$ if $v_i\notin H$ |

**Sign check**

- Positive: $2/2=1$ → less likely relative to an unchanged token.
- Negative: $-2\times2=-4$ → dividing instead would **reward** the repeat.
:::
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/penalty.svg
:alt: For a token with logit 2, frequency penalty 0.5 lowers the logit to 1.5 after one occurrence and 0.5 after three. Presence penalty 0.5 holds it at 1.5. Repetition factor 2 holds it at 1.
:width: 100%

Only the frequency penalty grows with every occurrence. The other two depend on whether the token has appeared at all.
```

1. Start with logit 2 for *sat* and 1.2 for unseen *slept*.
2. Suppose *sat* appeared three times in the output.
3. Apply one rule at a time:
    - Frequency $0.5$ → $2-3(0.5)=0.5$ → **slept** leads.
    - Presence $0.5$ → $2-0.5=1.5$ → **sat** leads.
    - Repetition factor 2 → $2/2=1$ → **slept** leads.
:::
:::{tab-item} Pros & Cons
**Pros**

- Can change the winner without flattening the whole distribution.
- Frequency targets persistent repeats more strongly than a single occurrence.

**Cons**

- Counts can't distinguish loops from required names, keywords or punctuation.
- Prompt-inclusive penalties can suppress a source term before its first output occurrence.
:::
:::{tab-item} Q&A
**Why does adding the same subtraction to every token have no effect?**

Softmax depends on differences: subtracting the same constant from every logit leaves all pairwise odds unchanged.
:::
:::{tab-item} Refs
**Related topics**

- [Temperature](#temperature)
- [Sampler pipeline](#sampler-pipeline)

**References**

- [vLLM penalty definitions and history masks](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/model_executor/layers/utils.py)
:::
::::

&nbsp;

(greedy-search)=
## Greedy Search

::::{tab-set}
:::{tab-item} Insight
- **What**: Always take the most probable token at each step.
- **Why**: It's the simplest way to turn a ranking into one continuation.
- **How**: Pick the maximum → append it → discard alternatives → repeat until EOS or a limit.
:::
:::{tab-item} Math
**Local objective**

- $X$: prompt; $Y_{<t}$: tokens already chosen.
- $\mathcal V$: vocabulary; $z_{ti}$: logit of token $v_i$.

$$
y_t=\arg\max_{v\in\mathcal V}P(v\mid X,Y_{<t}).
$$

**Shortcut**

- Softmax preserves rank → select the largest allowed logit $z_{ti}$ directly.
- Ties require a tie-breaking rule.
:::
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/greedy.svg
:alt: Greedy chooses sat at 0.40 over slept at 0.25. The next best token after sat is down at 0.50. The resulting two-token probability is 0.20.
:width: 100%

The first choice discards *slept* before its continuations are scored.
```

1. *The cat* → *sat* 40% beats *slept* 25% → discard *slept*.
2. *The cat sat* → *down* leads at 50% → **sat down** scores 20%.
3. The unvisited path *slept soundly* scores $25\%\times90\%=22.5\%$ → the best first token lost over two steps.
:::
:::{tab-item} Pros & Cons
**Pros**

- One active prefix; no random draw or branching.

**Cons**

- Local optimum ≠ global optimum.
- No recovery once a choice triggers a loop.
:::
:::{tab-item} Q&A
**Can two greedy runs disagree without any sampling?**

Yes: near-tied logits can swap order under different rounding, and exact ties can be broken differently.
:::
:::{tab-item} Refs
**Related topics**

- [Beam search](#beam-search)
- [Penalty](#penalty)

**References**

- [Greedy decoding in Transformers](https://huggingface.co/docs/transformers/en/generation_strategies#greedy-search)
:::
::::

&nbsp;

(beam-search)=
## Beam Search

::::{tab-set}
:::{tab-item} Insight
- **What**: Beam search keeps up to $k$ competing output prefixes (**beams**) at each step.
- **Why**: Best next token ≠ start of the best sequence.
- **How**:
    1. Initialize $k$ beams with the top $k$ first tokens.
    2. Extend each live beam by every possible next token.
    3. Score the **whole** candidate → keep the top $k$ across all parents.
    4. Stop extending beams that reach EOS.
    5. All beams finished or length limit reached → return the highest-scoring result.
:::
:::{tab-item} Math
**Candidate pool**

- $X$: prompt; $Y_t=(y_1,\ldots,y_t)$: a length-$t$ prefix.
- $k$ live prefixes × $|\mathcal V|$ vocabulary tokens → $k|\mathcal V|$ extensions.
- In a fixed-width beam, carry finished hypotheses forward without appending tokens or changing their scores.

**Cumulative log probability**

$$
\begin{aligned}
S(Y_t)&=\log P(Y_t\mid X)\\
&=\sum_{i=1}^t\log P(y_i\mid X,Y_{<i})\\
&=S(Y_{t-1})+\log P(y_t\mid X,Y_{<t}).
\end{aligned}
$$

**Length normalization**

- Each added log probability is $\le0$ → raw scores can favor short completions.
- Power normalization: divide $S(Y_t)$ by $t^\alpha$ → $\alpha=0$ gives the raw sum, $\alpha=1$ the mean log probability.
- Google's neural machine translation system (GNMT) instead divides by $((5+t)/6)^\alpha$ and adds a separate coverage penalty.
:::
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/beam.svg
:alt: Width two retains sat and slept. Sat down scores 0.40 times 0.50, or 0.20. Slept soundly scores 0.25 times 0.90, or 0.225, overtaking sat down.
:width: 100%

Same first step as greedy search. At a two-token horizon, *slept soundly* wins despite its weaker start.
```

1. Width 2 after *The cat* → keep *sat* (40%) and *slept* (25%).
2. Compare the strongest child of each:
    - *sat down* → $0.40\times0.50=0.20$.
    - *slept soundly* → $0.25\times0.90=0.225$.
3. Stop after two tokens → **slept soundly** wins despite its weaker start.
:::
:::{tab-item} Pros & Cons
**Pros**

- A weaker start can recover without exploring the entire sequence tree.

**Cons**

- More beams → more forward work and cached state.
- Pruned prefixes can't recover; even a wide beam can miss the optimum.
:::
:::{tab-item} Q&A
**Why didn't length normalization change the ranking at step 2?**

Every candidate had the same length → division by the same positive number preserves the order.

**Can both surviving beams come from the same parent?**

Yes: pruning is global, not one winner per parent.
:::
:::{tab-item} Refs
**Related topics**

- [Greedy search](#greedy-search)
- [KV cache](cache.md#kv-cache)

**References**

- Neural machine translation, beam search and length penalties · {cite:p}`wu2016google`
:::
::::

&nbsp;

(sampling)=
## Sampling

::::{tab-set}
:::{tab-item} Insight
- **What**: Sampling draws the next token at random according to its probability.
- **Why**: Several continuations can make sense → always picking the favorite hides the alternatives.
- **How**:
    1. Choose which tokens remain eligible.
    2. Rescale their probabilities to sum to 1 → draw one token.
    3. Append it → predict the next distribution from the new prefix.
:::
:::{tab-item} Math
**Renormalization**

- $p_i$: probability of token $v_i$ before filtering.
- $A$: retained tokens with total probability $M=\sum_{v_j\in A}p_j>0$.

$$
q_i=\begin{cases}p_i/M&v_i\in A,\\0&v_i\notin A.\end{cases}
$$

**Draw**

- $y_t\sim\operatorname{Categorical}(q)$ → exactly one token at step $t$.
- Surviving odds stay fixed: $q_i/q_j=p_i/p_j$ for positive retained probabilities.
:::
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/sampling.svg
:alt: The same prefix The cat produces sat, ran or slept on three independent draws. The next-token distribution depends on the chosen branch.
:width: 100%

Each draw commits to one continuation. Unlike beams, these alternatives do not compete on a joint score.
```

1. Start three independent runs with *The cat* and the same five probabilities: 40%, 25%, 20%, 10%, 5%.
2. Keep all five → one possible set of draws is *sat*, *ran*, *slept*.
3. Continue each run from **its own** prefix → *sat down*, *ran away*, *slept soundly* are possible endings.
:::
:::{tab-item} Pros & Cons
**Pros**

- Same prompt → multiple possible solutions without changing the weights.

**Cons**

- Greater variety can include low-quality continuations.
- A single run doesn't characterize the output distribution.
:::
:::{tab-item} Q&A
**If *sat* has 40% probability, must it appear four times in ten runs?**

No: four is the expected count, not a quota; even zero has probability $0.6^{10}\approx0.6\%$ for independent runs.
:::
:::{tab-item} Refs
**Related topics**

- [Multinomial](#multinomial) → full vocabulary
- [Top-k](#top-k) → count
- [Top-p](#top-p-nucleus) → cumulative mass
- [Min-p](#min-p) → ratio to the leader

**References**

- Sampling and text degeneration · {cite:p}`holtzman2020curious`
:::
::::

&nbsp;

(multinomial)=
### Multinomial

::::{tab-set}
:::{tab-item} Insight
- **What**: Pure (ancestral) sampling draws from the **full vocabulary** at each step.
- **Why**: No truncation or search → the output follows the model distribution when logits are unmodified.
- **How**: Softmax → draw one token → append it → repeat.
:::
:::{tab-item} Math
**One draw**

- $p_i$: probability of token $v_i$; $C_0=0$.
- Cumulative probability $C_i=\sum_{j=1}^i p_j$ in any fixed token order.
- Draw $u\sim\mathrm{Uniform}[0,1)$ → select $v_i$ if $C_{i-1}\le u<C_i$.

**Why it works**

1. Interval width $C_i-C_{i-1}=p_i$ → selection probability $p_i$.
2. Repeat with each new conditional distribution → the product is the model's sequence probability.
:::
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/multinomial.svg
:alt: Probability intervals for sat, slept, ran, hid and ate span zero to one. A uniform draw of 0.72 falls between 0.65 and 0.85, selecting ran.
:width: 100%

The interval for *ran* occupies 20% of the line. A uniform draw lands there 20% of the time.
```

1. *Sat* covers $[0,0.40)$; *slept* extends coverage to $0.65$.
2. *Ran* gets the next 20% → $[0.65,0.85)$.
3. Draw $u=0.72$ → **The cat ran** → recompute before the next draw.
:::
:::{tab-item} Pros & Cons
**Pros**

- No cutoff excludes rare but valid words.

**Cons**

- A vocabulary of $10^5$ tokens can have a large **total** tail mass even if each tail token is unlikely.
- One bad draw → changed context → subsequent predictions can compound the mistake.
:::
:::{tab-item} Q&A
**Why call it multinomial if only one token is drawn?**

One categorical draw is a multinomial trial with count 1; counts over repeated draws are multinomial only when the probabilities stay fixed and the draws are independent.
:::
:::{tab-item} Refs
**Related topics**

- [Temperature](#temperature) → temperature sampling
- [Top-k](#top-k) → truncated sampling

**References**

- [PyTorch multinomial sampling](https://docs.pytorch.org/docs/stable/generated/torch.multinomial.html)
:::
::::

&nbsp;

(top-k)=
### Top-k

::::{tab-set}
:::{tab-item} Insight
- **What**: Sample from the $k$ most probable tokens.
- **Why**: High temperature can give too much weight to unlikely tokens → cap the number of choices.
- **How**:
    1. Rank tokens by probability.
    2. Keep the first $k$ → discard the rest.
    3. Renormalize → sample.
:::
:::{tab-item} Math
**Rank cutoff**

- $p_{(1)}\ge\cdots\ge p_{(V)}$: ranked probabilities for $V$ tokens.
- $k\in\{1,\ldots,V\}$: retained count, with ties broken by a fixed rule.

**Distribution after filtering**

$$
q_{(i)}=\begin{cases}
p_{(i)}/\sum_{j=1}^k p_{(j)}&i\le k,\\
0&i>k.
\end{cases}
$$

- $k=1$ → greedy; $k=V$ → full distribution.
:::
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/top-k.svg
:alt: Top-k with k equal to 2 retains sat and slept, totaling 65%. Their new probabilities are 61.5% and 38.5%.
:width: 100%

Two slots, regardless of how much probability those slots contain.
```

1. $k=2$ → keep *sat* 40% and *slept* 25% → total **65%**.
2. Drop *ran*, *hid*, *ate* → divide by 65%, not by 2.
3. *Sat* gets $40/65\approx61.5\%$, *slept* gets $25/65\approx38.5\%$.
4. Draw $u=0.72$ in that order → **slept**.
:::
:::{tab-item} Pros & Cons
**Pros**

- Fixed candidate budget independent of vocabulary size.

**Cons**

- Peaked distribution + large $k$ → weak alternatives survive.
- Flat distribution + small $k$ → many plausible alternatives disappear.
:::
:::{tab-item} Q&A
**Why did an implementation keep more than $k$ tokens?**

Masking scores **below** the $k$th score keeps every tie at the boundary; selecting exactly $k$ indices does not.
:::
:::{tab-item} Refs
**Related topics**

- [Top-p](#top-p-nucleus)
- [Min-p](#min-p)

**References**

- Top-k in story generation · {cite:p}`fan2018hierarchical`
:::
::::

&nbsp;

(top-p-nucleus)=
### Top-p (Nucleus)

::::{tab-set}
:::{tab-item} Insight
- **What**: Sample from the shortest list of top tokens covering at least $p$ of the probability mass (the **nucleus**).
- **Why**: A fixed number of choices can be:
    - Too many when one token dominates → admit weak alternatives.
    - Too few when many tokens are plausible → lose variety.
- **How**:
    1. Sort tokens by decreasing probability.
    2. Add tokens until the running total is **at least** $p$.
    3. Keep the crossing token → renormalize → sample.
:::
:::{tab-item} Math
**Stopping rule**

- $p_{(j)}$: probability at rank $j$, largest first.
- $0<p\le1$: target mass; $C_r=\sum_{j=1}^r p_{(j)}$.

$$
m=\min\{r:C_r\ge p\}.
$$

**Distribution after filtering**

$$
q_{(i)}=\begin{cases}p_{(i)}/C_m&i\le m,\\0&i>m.\end{cases}
$$

- $C_{m-1}<p\le C_m$ with $C_0=0$ → divide by the **retained mass** $C_m$, not the target $p$.
:::
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/top-p.svg
:alt: The first two tokens reach 65%, below the 80% target. Including ran reaches 85%, so three tokens survive.
:width: 100%

The token crossing the threshold stays. The nucleus contains 85%, not exactly 80%.
```

1. Target **80%** → *sat* 40% + *slept* 25% = 65% → still short.
2. Add *ran* 20% → **85%** → stop before *hid*.
3. Keep all of *ran* → its new probability is $20/85\approx23.5\%$.
4. Draw $u=0.90$ → past *sat* + *slept* ($65/85\approx76.5\%$) → **The cat ran**.
:::
:::{tab-item} Pros & Cons
**Pros**

- Same target, adaptive count: at 80%, one 90% favorite suffices; five equal tokens need four.

**Cons**

- A flat distribution can keep a long tail.
- A dominant token can turn sampling into a deterministic choice.
:::
:::{tab-item} Q&A
**What changes when the target moves from 65% to 66%?**

- 65% → equality is enough → *ran* excluded.
- 66% → two tokens fall short → *ran* jumps from **0% to 23.5%**.
:::
:::{tab-item} Refs
**Related topics**

- [Top-k](#top-k) → fixed count
- [Min-p](#min-p) → relative floor
- [Sampler pipeline](#sampler-pipeline) → temperature before vs. after filtering

**References**

- Nucleus sampling · {cite:p}`holtzman2020curious`
:::
::::

&nbsp;

(min-p)=
### Min-p

::::{tab-set}
:::{tab-item} Insight
- **What**: Sample from tokens with probability ≥ a fixed **fraction of the leader's probability**.
- **Why**: A fixed count or cumulative mass doesn't tell us how weak a candidate is relative to the favorite.
- **How**:
    1. Find the highest probability.
    2. Floor ← fraction × highest probability.
    3. Keep tokens at or above the floor → renormalize → sample.
:::
:::{tab-item} Math
**Relative floor**

- $p_i$: probability of token $v_i$; $p_{\max}=\max_j p_j$.
- $p_{\mathrm{base}}\in[0,1]$: minimum ratio to the leader.

$$
\mathcal V_{\text{min-p}}=\{v_i:p_i\ge p_{\mathrm{base}}\,p_{\max}\}.
$$

**Equivalent logit cutoff**

1. For logits $z_i$ after temperature scaling, $p_i/p_{\max}=\exp(z_i-\max_j z_j)$.
2. For $p_{\mathrm{base}}>0$, take logs → keep $z_i\ge\max_j z_j+\log p_{\mathrm{base}}$.

At zero, skip filtering.
:::
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/min-p.svg
:alt: A 20% relative cutoff times the leading 40% probability gives an 8% floor. Hid at 10% stays. Ate at 5% is removed.
:width: 100%

Min-p of 0.20 means 20% of the leader, not a 20% absolute minimum.
```

1. *Sat* leads at 40% → $p_{\mathrm{base}}=0.20$ sets an **8%** floor.
2. *Hid* 10% stays; *ate* 5% goes → 95% left.
3. Divide by 95% → *hid* now has $10/95\approx10.5\%$.
4. Draw $u=0.94$ in descending order → beyond the first three ($85/95$) → **hid**.
:::
:::{tab-item} Pros & Cons
**Pros**

- Strong leader → higher floor; weak leader → more room for alternatives.
- The authors report gains in quality and diversity, especially at high temperatures:
    - Tasks: GPQA, GSM8K, AlpacaEval Creative Writing.
    - Models: Mistral and Llama 3 families, 1B–123B parameters.

**Cons**

- No count bound → a near-uniform distribution can pass almost everything.
- Combining cutoffs can remove more diversity than intended.
:::
:::{tab-item} Q&A
**Why is min-p argmax invariant?**

$p_{\mathrm{base}}\le1$ → $p_{\max}\ge p_{\mathrm{base}}p_{\max}$ → every maximum survives, so greedy selection with fixed tie-breaking is unchanged.

**Does renormalizing the survivors change which of them pass the same floor again?**

No: each surviving probability and the maximum scale by the same factor → their ratios stay fixed.
:::
:::{tab-item} Refs
**Related topics**

- [Top-k](#top-k) → 2 slots → 65% kept
- [Top-p](#top-p-nucleus) → 80% target → 85% kept
- [Sampler pipeline](#sampler-pipeline) → combining filters

**References**

- Min-p experiments and implementation · {cite:p}`nguyen2024turning`
- [Transformers](https://huggingface.co/docs/transformers/en/internal/generation_utils#transformers.MinPLogitsWarper) and [vLLM](https://docs.vllm.ai/en/latest/api/vllm/sampling_params/) sampling options
:::
::::

&nbsp;

(sampler-pipeline)=
## Sampler Pipeline

::::{tab-set}
:::{tab-item} Insight
- **What**: The sampler pipeline specifies the order of logit adjustments, filters and the final draw.
- **Why**: Same settings + different order → different probabilities, even different eligible tokens.
    - Temperature changes **mass**, not rank.
    - Top-p measures cumulative mass; min-p measures ratios.
- **How**:
    1. Raw logits → penalties, biases and hard masks.
    2. Divide by temperature.
    3. Apply filters in order, measuring each cutoff on the current distribution.
    4. Renormalize → sample.
:::
:::{tab-item} Math
**Temperature vs. truncation**

- $p_i$: token probability before temperature scaling.
- $T_\tau(p)_i=p_i^{1/\tau}/\sum_j p_j^{1/\tau}$ for $\tau>0$.
- $F$: remove tokens outside a selected set, then renormalize.

**When does order matter?**

- Fixed set $A$: both orders give $p_i^{1/\tau}/\sum_{j\in A}p_j^{1/\tau}$ on $A$.
- Top-k: rank unchanged → same set under consistent tie-breaking.
- Top-p or min-p: the set itself can change → $F(T_\tau(p))\ne T_\tau(F(p))$ in general.
:::
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/pipeline.svg
:alt: With top-p 0.80 and temperature 0.5, filtering first keeps sat, slept and ran. Applying temperature first gives the first two tokens 80.9% together, removing ran.
:width: 100%

Same logits and settings. Reversing two operations changes whether *ran* can be sampled.
```

1. Start with *sat*, *slept*, *ran*, *hid*, *ate* → 40%, 25%, 20%, 10%, 5%.
2. Set top-p to 80% and temperature to 0.5.
3. Compare:
    - **Filter first** → 65% falls short → keep three → square and rescale → *ran* gets $0.20^2/0.2625\approx15.2\%$.
    - **Temperature first** → square all five → top two cover $(0.40^2+0.25^2)/0.275\approx80.9\%$ → stop at two.
4. **Same settings** → *ran* can be sampled in the first order but not the second.
:::
:::{tab-item} Q&A
**Can engines disagree even at temperature 1?**

Disable top-k; set top-p to 75% and min-p to 30% of the 40% leader.

- Min-p first → floor 12% → three survive → $65/85\approx76.5\%$ → top-p keeps **two**.
- Top-p first → 65% falls short → keep three → all clear the relative floor → **three**.

**How do you isolate a mismatch with the same seed?**

1. Replay the first divergent prefix → compare token IDs and raw logits.
2. Compare scores and surviving IDs after each operation.
3. Same final probabilities → compare random streams and token order.
:::
:::{tab-item} Refs
**Related topics**

- [Penalty](#penalty) → [temperature](#temperature)
- [Top-k](#top-k), [top-p](#top-p-nucleus), [min-p](#min-p)

**References**

- [Transformers 4.55.4](https://github.com/huggingface/transformers/blob/v4.55.4/src/transformers/generation/utils.py) → top-k → top-p → min-p
- [vLLM V1 0.10.2](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/sample/sampler.py) → min-p → top-k → top-p
:::
::::

&nbsp;

(speculative-decoding)=
## Speculative Decoding

::::{tab-set}
:::{tab-item} Insight
- **What**: A cheap draft proposes several tokens → the target model verifies them in **one forward pass**.
- **Why**:
    1. Small batches → decoding often spends more time moving weights than computing.
    2. Verify several positions together → share the weight load → potentially emit several tokens per target pass.
- **How**:
    1. Draft $\gamma$ tokens sequentially.
    2. Target scores all proposals + one bonus position in parallel.
    3. Check proposals **left to right**, accepting the probability mass shared by draft and target.
    4. First rejection → discard that token and everything after it → draw a replacement from the target's missing mass.
    5. All accepted → draw a bonus token from the target, unless already at EOS or a limit.
:::
:::{tab-item} Math
**At each shared prefix**

- $q$: actual draft distribution; $p$: desired target distribution, including sampler settings.
- $\tilde y_i\sim q(\cdot\mid X,Y_{<t},\tilde y_{<i})$: proposal $i$ after prompt $X$, output prefix $Y_{<t}$ and earlier proposals.
- One causal target pass computes $p$ at positions $1,\ldots,\gamma+1$ of this block.

**Exact verification**

1. For a proposed token $v$ with $q(v)>0$, accept with probability $\min(1,p(v)/q(v))$.
2. On rejection, sample once from the **residual**, not from $p$ and not by retrying $q$:

$$
r(v)=\frac{[p(v)-q(v)]_+}{\sum_u[p(u)-q(u)]_+},
\qquad [x]_+=\max(x,0).
$$

**Why the output law is exactly $p$**

1. Accepted mass $a_v=q(v)\min(1,p(v)/q(v))=\min(p(v),q(v))$ for $q(v)>0$; otherwise $a_v=0$.
2. Missing mass $d_v=p(v)-a_v=[p(v)-q(v)]_+$.
3. Rejection probability $R=1-\sum_v a_v=\sum_v d_v$.
4. For $R>0$, $P(\text{emit }v)=a_v+R\,r(v)=a_v+d_v=p(v)$.
5. For $R=0$, all proposals pass → no residual draw.

This holds at every prefix → same sequence distribution by the chain rule.

**Acceptance rate · maximal coupling**

$$
\begin{aligned}
\alpha&=\sum_v\min(p(v),q(v))\\
&=1-\tfrac12\sum_v|p(v)-q(v)|\\
&=1-D_{\mathrm{TV}}(p,q).
\end{aligned}
$$

- $D_{\mathrm{TV}}$: total variation distance at this prefix.
- Average over prefixes for the mean acceptance rate.

**Tokens per iteration → idealized speedup**

Assume independent acceptances with constant probability $\alpha$, no early stop, and $L$ emitted tokens.

1. A replacement or bonus guarantees one output → $P(L\ge j+1)=\alpha^j$ for $0\le j\le\gamma$.
2. Sum the tail probabilities → $\mathbb E[L]=\sum_{j=0}^{\gamma}\alpha^j$.
3. Subtract $\alpha$ times the sum → $(1-\alpha)\mathbb E[L]=1-\alpha^{\gamma+1}$.
4. Charge one target step for verification and $c$ target steps per draft token:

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
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/speculation.svg
:alt: A draft proposes sat, by, the. The target accepts sat, rejects by, and discards the dependent third guess. A residual draw supplies on. If all guesses pass, the target supplies a bonus token.
:width: 100%

Verification is parallel. Acceptance is a prefix: the first rejection makes every later guess depend on the wrong history.
```

1. After *The cat*, draft **sat by the** → score all three guesses together.
2. Accept *sat* → check *by* after *The cat sat*.
3. Suppose the only options are *by* and *on*:
    - Draft: 70% / 30%.
    - Target: 40% / 60%.
4. Accept *by* with probability $40/70$ → suppose the draw rejects it.
5. Missing mass: *by* 0%, *on* 30% → replacement **on** with certainty.
6. Discard *the*: it was scored after *by*, not *on* → resume from **The cat sat on**.
:::
:::{tab-item} Pros & Cons
**Pros**

- Exact verification preserves the target distribution even with an inaccurate draft.
- Several accepted tokens can share one expensive pass.

**Cons**

- First rejection invalidates the remaining guesses and their cached state.
- Low acceptance, an expensive draft or a compute-bound batch can erase the speedup.
:::
:::{tab-item} Q&A
**Why not draw the replacement from the target itself?**

In the example, accepted mass is $(0.4,0.3)$ and rejection probability is $0.3$.

- Residual draw → $(0.4,0.3)+0.3(0,1)=(0.4,0.6)$.
- Target draw → $(0.4,0.3)+0.3(0.4,0.6)=(0.52,0.48)$ → too much *by*.

**What changes for a greedy target?**

Accept iff the proposal matches the target's chosen maximum; otherwise emit that maximum and stop the block.

**Why not make $\gamma$ huge?**

For $\alpha<1$, yield is bounded by $1/(1-\alpha)$ while draft cost grows linearly → compare **time per emitted token**, including cache handling.
:::
:::{tab-item} Refs
**Related topics**

- [Decode](cache.md#decode) and [KV cache](cache.md#kv-cache)
- [Medusa](#medusa) → extra heads
- [EAGLE](#eagle) → predicted features
- [Prompt lookup](#prompt-lookup) → copied tokens

**References**

- Exact verification and expected speedup · {cite:p}`leviathan2023fast`
- Speculative sampling · {cite:p}`chen2023accelerating`
:::
::::

&nbsp;

(medusa)=
### Medusa

::::{tab-set}
:::{tab-item} Insight
- **What**: Medusa replaces a separate draft model with extra decoding heads on the target's last hidden state.
- **Why**: A separate model must be trained or selected, loaded and served alongside the target.
- **How**:
    1. Ordinary head → choose the next token (**root**).
    2. Extra heads → predict later positions in parallel from the same state.
    3. Combine candidates into branches below the root.
    4. Verify the tree in one pass → keep an accepted prefix.
:::
:::{tab-item} Math
**Position indices**

- $h_t$: hidden state after token $t$.
- Ordinary head on $h_t$ → position $t+1$.
- Extra head $k$ on $h_t$ → position $t+k+1$, for $1\le k\le K$.

**Tree size**

- $b_k$: candidates from head $k$.
- Full Cartesian product → $\prod_{k=1}^K b_k$ paths below **one** root.
- Shared prefixes → $1+\sum_{i=1}^K\prod_{k=1}^i b_k$ nodes including the root.
- Pruning branches reduces verification work.

**Tree attention**

Each node attends to the shared context, its ancestors and itself → siblings never leak into its prediction.
:::
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/medusa.svg
:alt: From the state after cat, the ordinary head selects sat as the root. Extra heads 1 and 2 propose on and the at the next two positions.
:width: 100%

One state → one root (*sat*) and two predictions (*on*, *the*) made without seeing that choice.
```

1. After *cat*, the ordinary head selects **sat**.
2. Extra head 1 proposes *on*; head 2 proposes *the* → candidate **sat on the**.
3. Suppose we also retain *by* from head 1 → two paths, *sat on the* and *sat by the*.
4. Greedy verification favors *on* after *sat*, then *the* after *sat on* → keep **sat on the**.
:::
:::{tab-item} Pros & Cons
**Pros**

- Shared backbone → no separate draft model to serve.
- Multiple branches give the verifier alternatives when individual top guesses disagree.

**Cons**

- Later heads don't see which earlier proposal wins.
- More branches → more nodes to score and cache.
:::
:::{tab-item} Q&A
**How do Medusa-1 and Medusa-2 differ?**

Reported speedups on Vicuna-7B in Table 2:

- **Medusa-1** → frozen backbone, train heads → $2.18\times$.
- **Medusa-2** → train backbone and heads jointly → $2.83\times$.

**Does a frozen backbone guarantee lossless sampling?**

No: freezing preserves the original logits, but **typical acceptance** can change the output distribution; exact verification must preserve the chosen target rule.
:::
:::{tab-item} Refs
**Related topics**

- [Speculative decoding](#speculative-decoding)
- [EAGLE](#eagle)

**References**

- Multi-head proposals and tree verification · {cite:p}`cai2024medusa`
:::
::::

&nbsp;

(eagle)=
### EAGLE

::::{tab-set}
:::{tab-item} Insight
- **What**: Original EAGLE drafts at the **feature level** using the token just selected.
- **Why**:
    1. Hidden features can be easier to predict than discrete tokens.
    2. One state can yield different sampled tokens → features alone leave the next branch ambiguous.
- **How**:
    1. Pair features with tokens shifted **one step ahead**.
    2. A lightweight autoregressive module predicts the next feature.
    3. Reuse the frozen language-model head → draft tokens → verify with the target.
:::
:::{tab-item} Math
**Alignment**

- $x_i$: token at position $i$; $h_i\in\mathbb R^d$: second-to-top-layer feature after $x_i$.
- $f$: draft module; $W\in\mathbb R^{|\mathcal V|\times d}$: shared output projection.

**One draft step**

$$
\begin{aligned}
\hat h_{t+1}&=f(h_{1:t},x_{2:t+1}),\\
q_{t+2}&=\operatorname{softmax}(W\hat h_{t+1}).
\end{aligned}
$$

- $x_{t+1}$ is **already chosen** → the predicted feature scores position $t+2$.
- Reuse the predicted feature and next draft token to extend the draft.
:::
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/eagle.svg
:alt: The feature at cat plus the selected token sat predict a new feature. The language model head uses that feature to propose on. Choosing slept instead conditions the next feature on a different token.
:width: 100%

Unlike independent future heads, the next feature depends on the token actually selected.
```

1. Same feature after *The cat* → two possible next tokens.
2. Feed the actual choice back into the predictor:
    - *sat* → predict the feature after *sat* → propose *on*.
    - *slept* → predict the feature after *slept* → propose *soundly*.
3. Suppose *slept* was chosen and *soundly* passes verification → **The cat slept soundly**.
:::
:::{tab-item} Pros & Cons
**Pros**

- The predicted feature depends on the branch actually taken.
- Exact verification can preserve target sampling despite imperfect features.

**Cons**

- Needs a trained draft module and access to internal model features.
- Feature errors can accumulate as drafts grow.
:::
:::{tab-item} Q&A
**What speedup did the original paper measure?**

On LLaMA2-Chat 70B the authors report $2.7$–$3.5\times$ latency speedup and roughly doubled throughput; these are workload-specific measurements.
:::
:::{tab-item} Refs
**Related topics**

- [Medusa](#medusa)
- [Speculative decoding](#speculative-decoding)

**References**

- EAGLE: Extrapolation Algorithm for Greater Language-model Efficiency · {cite:p}`li2024eagle`
:::
::::

&nbsp;

(prompt-lookup)=
### Prompt Lookup

::::{tab-set}
:::{tab-item} Insight
- **What**: Draft by copying the continuation of an earlier matching token sequence.
- **Why**: Extractive tasks often repeat the input verbatim → the context already contains useful guesses.
- **How**:
    1. Match the last $n$ tokens against earlier context.
    2. Hit → copy the next few tokens **after** the match → verify.
    3. Miss → fall back to ordinary decoding.
:::
:::{tab-item} Math
**Deterministic proposal**

- Let $c$ be the copied token at the current position, with ties between matches resolved deterministically.
- Draft probability $q(c)=1$ → acceptance probability $\min(1,p(c)/q(c))=p(c)$ for target distribution $p$.

**On rejection**

- $p(c)<1$ → draw $v\ne c$ with probability $p(v)/(1-p(c))$.
- $p(c)=1$ → always accept.
:::
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/prompt-lookup.svg
:alt: The current suffix cat sat matches an earlier cat sat in the prompt. The following tokens on the mat become a proposed continuation.
:width: 100%

The matching phrase locates the draft. Only the words after the match are proposed.
```

1. Earlier context: *The cat sat on the mat*.
2. Current suffix: *cat sat* → $n=2$ match.
3. Copy **on the mat**, not *cat sat*.
4. Suppose the greedy target agrees on *on the* but prefers *rug* → emit **on the rug**.
:::
:::{tab-item} Pros & Cons
**Pros**

- No extra draft weights or training.
- Useful for retrieval, summarization and edits with long copied spans.

**Cons**

- Little verbatim overlap → few matches, but lookup still costs time.
- A repeated phrase can have several different continuations.
:::
:::{tab-item} Q&A
**Why not always use the longest possible suffix?**

Long matches can narrow down the intended continuation but are rarer → shorten the suffix on a miss or skip drafting.
:::
:::{tab-item} Refs
**Related topics**

- [Speculative decoding](#speculative-decoding)
- [Greedy search](#greedy-search)

**References**

- Prompt Lookup Decoding · {cite:p}`saxena2023prompt`
:::
::::

&nbsp;

(constrained-decoding)=
## Constrained Decoding

::::{tab-set}
:::{tab-item} Insight
- **What**: Mask every token that would make the output incompatible with a formal grammar.
- **Why**: A prompt requests valid JSON or a tool call; one stray token can still break the parser.
- **How**:
    1. Compile the supported schema or grammar into a parser.
    2. Current parser state → allowed next tokens.
    3. Illegal logits → $-\infty$ → renormalize → select a legal token.
    4. Advance through the **entire token** → permit EOS only in an accepting state.
:::
:::{tab-item} Math
**Local mask**

- $s$: parser state; $A(s)$: tokens that still allow a valid completion.
- $p(v)$: probability before masking; $Z_s=\sum_{u\in A(s)}p(u)>0$.

$$
p_{\mathrm{mask}}(v)=\frac{p(v)\,\mathbf 1[v\in A(s)]}{Z_s}.
$$

**Local validity ≠ global conditioning**

- $G$: the unmasked model finishes with a valid sequence.
- Bayes' rule at the current prefix: $P(v\mid G)\propto p(v)P(G\mid v)$.
- Two equally likely legal tokens with completion probabilities 0.9 and 0.1 → masking gives **50:50**; conditioning gives **90:10**.
:::
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/constraints.svg
:alt: With a required answer of yes or no, the model assigns 50% to maybe, 30% to yes and 20% to no. Masking maybe leaves yes at 60% and no at 40%.
:width: 100%

The most likely token can be illegal. The remaining tokens keep their relative odds.
```

1. Required answer: exactly *yes* or *no*, each a single token.
2. Model: *maybe* 50%, *yes* 30%, *no* 20% → mask *maybe*.
3. Remaining mass 50% → *yes* $30/50=60\%$, *no* $20/50=40\%$.
4. Draw $u=0.42$ with *yes* first → **yes** → allow only EOS.
:::
:::{tab-item} Pros & Cons
**Pros**

- Enforces supported syntax at inference time without retraining.
- A finite-state index can avoid scanning the vocabulary at each step.

**Cons**

- Valid syntax ≠ correct answer; a length limit can still interrupt the structure.
- Masking changes the model distribution and can force unlikely tokens.
- Nested structures may require a stack rather than a finite-state machine.
:::
:::{tab-item} Q&A
**Why does a character-level check sometimes let invalid text through?**

One token can cross a grammar boundary → check every character or byte in its decoded form, not just the first.

**What if no allowed token has a finite logit?**

1. Check whether a prior cutoff removed every legal option → apply the grammar mask first.
2. Check tokenizer alignment and parser state → handle failure explicitly instead of normalizing zero mass.

**Which checks can be precomputed?**

- Regular expressions → index allowed token IDs by finite state.
- XGrammar → precheck context-independent tokens; use a persistent stack for context-dependent checks.
    - The authors report up to $100\times$ faster grammar processing, **not** $100\times$ faster generation.
    - Overlap grammar processing with GPU execution → near-zero added latency in their end-to-end tests.
:::
:::{tab-item} Refs
**Related topics**

- [Sampler pipeline](#sampler-pipeline)
- [Test-time search](#test-time-search)

**References**

- Outlines and indexed guided generation · {cite:p}`willard2023efficient`
- XGrammar · {cite:p}`dong2024xgrammar`
:::
::::

&nbsp;

(test-time-search)=
## Test-Time Search

::::{tab-set}
:::{tab-item} Insight
- **What**: Sample $N$ complete solutions → select one solution or aggregate their answers.
- **Why**: One draw can miss a correct solution → trade extra inference compute for another chance without retraining.
- **How**:
    1. Generate independent attempts at the same problem.
    2. Compare **whole solutions**, not next tokens:
        - Score each solution → keep the highest score.
        - Count each final answer → keep the most frequent answer.
:::
:::{tab-item} Math
**Coverage**

- $s$: probability that one attempt succeeds.
- $N$: independent attempts with the same success probability.

$$
P(\text{at least one correct})=1-(1-s)^N.
$$

**Selection**

- $H$: the pool contains a correct answer; $S$: the selected answer is correct.
- When choosing from the pool, $S\Rightarrow H$ → $P(S)=P(H)P(S\mid H)$ for $P(H)>0$.
- More coverage helps only if selection can identify a correct answer.
:::
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/test-time.svg
:alt: Five solutions to three times four produce answers 12, 10, 12, 10 and 12. The highest verifier score belongs to a solution answering 10. The most frequent answer is 12.
:width: 100%

One candidate pool, two selection rules. The best-scored solution and the most common answer can disagree.
```

1. Ask $3\times4$ five times → **12, 10, 12, 10, 12**.
2. Compare the same five attempts:
    - Highest verifier score → second solution → **10**.
    - Most votes → three of five → **12**.
3. Check against $3\times4=12$ → generation found the answer, but one selection rule missed it.
:::
:::{tab-item} Pros & Cons
**Pros**

- No weight update; independent attempts can run in parallel.

**Cons**

- More attempts cost more tokens and memory.
- Shared mistakes or poor ranking can defeat the extra work.
:::
:::{tab-item} Q&A
**When does doubling the sample budget buy almost nothing?**

If one attempt succeeds half the time, 10 independent attempts already cover $1-2^{-10}\approx99.9\%$ of such pools → even perfect selection gains less than 0.1 percentage point from 10 more.
:::
:::{tab-item} Refs
**Related topics**

- [Best-of-N](#best-of-n)
- [Self-consistency](#self-consistency)

**References**

- Verification and answer aggregation · {cite:p}`cobbe2021training,wang2022self`
:::
::::

&nbsp;

(best-of-n)=
### Best-of-N

::::{tab-set}
:::{tab-item} Insight
- **What**: Best-of-N returns the highest-scoring of $N$ sampled completions.
- **Why**: Checking a proposed solution can be easier than generating one.
- **How**:
    1. Sample $N$ independent completions from the same policy.
    2. Score each with a programmatic verifier or a learned reward model.
    3. Rerank → return the maximum.
:::
:::{tab-item} Math
**Selection rule**

- $X$: prompt; $Y_1,\ldots,Y_N\sim\pi_{\mathrm{ref}}(\cdot\mid X)$ independently.
- $R(X,Y_i)$: verifier score; break ties consistently.

$$
i^*=\arg\max_{1\le i\le N}R(X,Y_i)
\quad\Rightarrow\quad Y_{i^*}.
$$

**KL cost**

- $\pi_{\mathrm{BoN}}$: distribution of the selected completion for a fixed prompt and scoring rule.
- For natural logarithms, the divergence from the base sampling policy satisfies

$$
D_{\mathrm{KL}}(\pi_{\mathrm{BoN}}\Vert\pi_{\mathrm{ref}})
\le\log N-\frac{N-1}{N}.
$$

- **Upper bound**, not an identity → the KL cost grows at most logarithmically.
- $N=1$ → no reranking → both sides are zero.
:::
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/best-of-n.svg
:alt: Five verifier scores are 0.65, 0.91, 0.80, 0.41 and 0.74. The largest is 0.91 for solution B, whose answer 10 is incorrect.
:width: 100%

The verifier selects B. A higher proxy score need not mean a better answer.
```

1. Five solutions to $3\times4$ give **12, 10, 12, 10, 12**.
2. Verifier scores: 0.65, **0.91**, 0.80, 0.41, 0.74.
3. Maximum = 0.91 → select solution B → **10**, despite three correct alternatives.
:::
:::{tab-item} Pros & Cons
**Pros**

- A perfect verifier succeeds whenever the pool contains a correct solution.
- No generator update; the verifier can be swapped independently.

**Cons**

- Pay generation and scoring costs on **every** query.
- Learned reward is a proxy → larger pools can surface wrong answers that exploit scoring errors.
:::
:::{tab-item} Q&A
**Why can selected accuracy fall while more pools contain a correct answer?**

Inspect only pools containing a correct answer: if the verifier increasingly ranks a false positive first, ranking errors can outweigh the coverage gain.

**How can the search cost be moved into training?**

Use checked winners as supervised fine-tuning data (**rejection sampling fine-tuning**) → the model can learn better responses, but also inherit unchecked verifier errors.

**How should a trained policy be compared with reranking?**

Compare reward at a matched KL divergence from the base policy, then compare cost: training updates weights up front; reranking pays for $N$ samples per request.
:::
:::{tab-item} Refs
**Related topics**

- [Reward hacking](../rh.md)
- [RLHF](../post/rl.md#rlhf) and [supervised fine-tuning](../post/sft.md#sft)
- [Self-consistency](#self-consistency)

**References**

- Training verifiers · {cite:p}`cobbe2021training`
- Best-of-N KL upper bound · {cite:p}`beirami2024theoretical`
:::
::::

&nbsp;

(self-consistency)=
### Self-Consistency

::::{tab-set}
:::{tab-item} Insight
- **What**: Self-consistency returns the most frequent **final answer** across sampled reasoning paths.
- **Why**: Different correct paths can converge on one answer even when no single path dominates.
- **How**:
    1. Sample $N$ independent solutions with varied reasoning.
    2. Extract each final answer → normalize equivalent forms.
    3. Count one vote per sample → return the most frequent answer.
:::
:::{tab-item} Math
**Marginalize over paths**

- $X$: problem; $Y$: sampled solution; $g(Y)$: normalized final answer.
- Distinct solutions can contribute to the same answer $a$:

$$
P(a\mid X)=\sum_{Y:g(Y)=a}P(Y\mid X).
$$

**Estimate by voting**

1. Sample $Y_1,\ldots,Y_N$ independently from the same distribution.
2. Estimate answer mass by frequency → select the mode:

$$
\hat P(a\mid X)=\frac1N\sum_{i=1}^N\mathbf 1[g(Y_i)=a],
\qquad \hat a=\arg\max_a\hat P(a\mid X).
$$

The most likely single path need not lead to the most likely answer.
:::
:::{tab-item} Example
```{figure} ../../images/nlp-decoding/self-consistency.svg
:alt: Solutions A, C and E answer 12. B and D answer 10. Grouping by answer gives 12 three votes against two for 10.
:width: 100%

Different solutions count toward the same answer. Here 12 wins despite B having the highest individual score.
```

1. Five solutions to $3\times4$ → A: 12, B: 10, C: 12, D: 10, E: 12.
2. Group by answer:
    - **12** ← A, C, E → 3 votes.
    - **10** ← B, D → 2 votes.
3. Return **12** → reasoning paths needn't match for votes to combine.
:::
:::{tab-item} Pros & Cons
**Pros**

- No learned verifier, reward model or extra training.
- Agreement can survive an isolated reasoning mistake.

**Cons**

- Needs extractable, comparable answers → difficult for open-ended text.
- More samples cost more and can reinforce a consistent error.
:::
:::{tab-item} Q&A
**Does the winner need more than half the votes?**

No: counts 4, 3, 3 give a unique mode with only 40%; a tie for first needs a separate rule.

**Why normalize before counting?**

For an exact numeric task, $1/2$, $0.5$ and $50\%$ are one answer → counting raw strings splits three votes.
:::
:::{tab-item} Refs
**Related topics**

- [Test-time search](#test-time-search)
- [Best-of-N](#best-of-n)

**References**

- Self-consistency in chain-of-thought reasoning · {cite:p}`wang2022self`
:::
::::
