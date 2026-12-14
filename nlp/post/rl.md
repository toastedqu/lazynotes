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
# RL

:::{div}
:class: handbook-index

[Setup](#setup) · [Reward](#reward) · [KL](#kl-penalty) · [Training](#training-loop) · [REINFORCE](#reinforce) · [PPO](#ppo) · [GRPO](#grpo) · [DAPO](#dapo) · [GSPO](#gspo) · [CISPO](#cispo) · [Practice](#practice) · [Comparison](#design-space)
:::

{span .concept-label}`What:` Reinforcement learning (RL) updates a language model using **scores on its own sampled responses**.

{span .concept-label}`Why:`

- A grader may recognize a good answer without supplying a demonstration for [supervised fine-tuning](sft.md#sft).
- Several different solutions can earn full credit. Even a failed attempt can help distinguish better choices from worse ones.
- [Best-of-N](../infer/dec.md#best-of-n) spends extra draws to select one answer at inference. RL spends draws during training to improve future answers.

{span .concept-label}`How:` The model is a **policy**. Its parameters $\theta$ determine the probability $\pi_\theta(y\mid x)$ of response $y$ to prompt $x$. Given a grader's score $r(x,y)$, training seeks to increase expected reward:

$$
J_x(\theta)=\sum_y\pi_\theta(y\mid x)\,r(x,y).
$$

For *3 × 4*, suppose the only possible answers are *12* and *10*.

- *12* earns one point and *10* earns zero. Expected reward equals the probability of success in **one draw**.
- Moving from $(0.4,0.6)$ to $(0.6,0.4)$ raises $J_x$ from $0.4$ to $0.6$, a gain of $0.2$ points per attempt.

&nbsp;

(setup)=
## Setup

{span .concept-label}`What:` A **rollout** is one sampled attempt. A group contains $G$ attempts at the same prompt.

{span .concept-label}`Why:`

- Comparing solutions to the same problem controls for prompt difficulty.
- Unequal lengths expose a choice: should a six-token response contribute as much as a two-token response, or three times as much?

{span .concept-label}`How:`

1. Draw prompt $x$ from the training distribution $\mathcal D$.
2. Independently sample $y_1,\ldots,y_G$ from policy $\pi_\theta(\cdot\mid x)$. Record each generated token count $T_i$ and score $r_i=r(x,y_i)$.
3. Estimate the prompt's expected reward $J_x$ by its sample mean $\hat J_x$. The training objective $J$ averages over prompts:

   $$
   J(\theta)=\mathbb E_{x\sim\mathcal D}[J_x(\theta)],
   \qquad
   \hat J_x=\frac1G\sum_{i=1}^G r_i.
   $$

Now allow calculations as well as short answers to *3 × 4*. Count each number, operator and end-of-sequence marker (EOS) as one token. Prompt tokens are context, not actions.

- **A:** *12 EOS* — 2 tokens, reward 1.
- **B:** *10 EOS* — 2 tokens, reward 0.
- **C:** *6 + 6 = 12 EOS* — 6 tokens, reward 1.
- **D:** *6 + 4 = 10 EOS* — 6 tokens, reward 0.

The $G=4$ attempts use 16 tokens. Their mean reward $\hat J_x=2/4=0.5$ is a **sample estimate**, not the exact success probability.

&nbsp;

(mdp-framing)=
### MDP Framing

```{figure} ../../images/nlp-post-rl/mdp.svg
:alt: Generating 6, plus, 6, equals, 12 and EOS extends the prefix one token at a time. The first five rewards are zero; EOS receives one. The whole response can instead be treated as one action worth one.
:width: 100%

The token view exposes six decisions. The grader observes just one completed attempt.
```

{span .concept-label}`What:` A token-level [Markov decision process](../../rl/intro.md#mdp) (MDP) treats each next token as an action. A contextual [bandit](../../rl/intro.md#bandits) treats the **entire response** as one action.

{span .concept-label}`Why:` With no intermediate observations and one terminal grade, both views give the same expected outcome at discount one.

- The bandit needs only a prompt, a complete response and a grade.
- The MDP lets a [critic](#ppo) estimate how each new token changes the prospects of finishing correctly.

{span .concept-label}`How:` At position $t$, the state $s_t$ contains prompt $x$ and prefix $y_{<t}$. Sample $y_t$ from vocabulary $\mathcal V$ under $\pi_\theta(\cdot\mid s_t)$ and append it. For a response of length $T$,

$$
\begin{aligned}
s_t&=(x,y_{<t}), &s_{t+1}&=(x,y_{\le t}),\\
r_t&=0\quad(t<T), &r_T&=r(x,y).
\end{aligned}
$$

The probability of the bandit action is the [chain-rule product](../infer/dec.md) of the token probabilities:

$$
\pi_\theta(y\mid x)=\prod_{t=1}^T\pi_\theta(y_t\mid s_t).
$$

With only a terminal grade, the first action's return is $\gamma^{T-1}r(x,y)$ for discount factor $\gamma$. This page uses $\gamma=1$ because discounting changes the incentive to finish:

- **Positive grade:** at $\gamma=0.9$, a two-token success earns $0.9$ and a six-token success earns only $0.9^5\approx0.59$.
- **Negative grade:** delaying the same penalty makes it less costly for the first action.

**A token-level loss does not identify which step was wrong.** A process reward model can grade individual steps, but it needs finer-grained labels.

:::{dropdown} Table · What the two views keep

| Quantity | Token MDP | Contextual bandit |
|:--|:--|:--|
| Decision | One vocabulary item | One possible response |
| State observed before acting | Prompt and prefix | Prompt |
| Transition | Append the token | Episode ends |
| Outcome reward | Zero until the final action | One grade |
| Natural baseline | Expected score given the prefix | Expected score given the prompt |
:::

:::{note} Q&A
:class: dropdown

**What changes if a tool returns a result halfway through generation?**

- The policy conditions later actions on an observation it did not generate. The complete transcript is no longer a single model draw given only the prompt.
- Keep the tool output in the context for later actions, but exclude its tokens from the policy log-probability sum.
- Resetting a single-turn prompt is cheap. Replaying a tool interaction may require restoring external state, even when the same model weights and random seed are available.

**Why is credit assignment hard even when the transition is known?**

There can be $|\mathcal V|^T$ token strings of length $T$. Pretraining makes plausible attempts common enough to sample, but a terminal grade does not reveal whether changing one intermediate step would have saved the solution.
:::

&nbsp;

(reward)=
### Reward

```{figure} ../../images/nlp-post-rl/reward.svg
:alt: A says 12 and C says 6 plus 6 equals 12. A numeric checker gives both one point. A preference for showing a calculation ranks C first; a preference for just the answer ranks A first.
:width: 100%

Correctness leaves A and C tied. The choice between them depends on what the grader values.
```

{span .concept-label}`What:` A reward is a scalar grade for a response. The policy optimizes its expectation.

{span .concept-label}`Why:` An answer can be correct but unhelpful, persuasive but wrong, or perfectly suited to a flawed test. Optimizing a proxy can amplify small gaps between its score and the intended behavior.

{span .concept-label}`How:`

- A numeric checker accepts both *12* and *6 + 6 = 12*. A preference judge can distinguish them if showing the calculation matters.
- **Feedback source and optimizer are independent choices.** A verifier and a human-trained reward model can both supply scores to [PPO](#ppo).
- Multiplying rewards by ten multiplies the raw reward-weighted gradient by ten. A fixed [KL penalty](#kl-penalty) becomes weaker relative to the task.
- Bounded scores or a shared normalization can control scale. Normalizing each prompt separately changes **relative prompt weights**.

:::{dropdown} Table · Sources of feedback

| Source | What gets scored | Failure to check |
|:--|:--|:--|
| [RLHF](#rlhf) | A model predicts human preferences | Policy finds responses outside the labeled distribution |
| [RLAIF](#rlaif) | A model judge ranks or scores responses | Judge favors position, verbosity or its own style |
| [RLVR](#rlvr) | A program checks an extracted answer or behavior | Tests miss errors or reject equivalent solutions |
:::

&nbsp;

(rlhf)=
#### RLHF

```{figure} ../../images/nlp-post-rl/rlhf.svg
:alt: On a shared axis, scores 0 for A and 2 for C move to 3 and 5 after an offset. Both gaps are 2, so the predicted probability of preferring C remains 88.1%.
:width: 100%

Adding three points to both answers leaves the predicted preference unchanged. The gap, not the zero point, determines the odds.
```

{span .concept-label}`What:` Reinforcement learning from human feedback (RLHF) trains a policy using human judgments, often through a learned reward model. {cite:p}`christiano2017deep,ziegler2019finetuning,ouyang2022training`

{span .concept-label}`Why:`

- A reviewer can often choose the clearer solution without writing an ideal one.
- Pairwise choices do not require reviewers to agree on an absolute rating scale.

{span .concept-label}`How:`

1. Collect triples $(x,y_w,y_l)$ with prompt $x$, winner $y_w$ and loser $y_l$.
2. Fit a scalar reward model $r_\phi$ by minimizing the **Bradley–Terry** loss $\mathcal L_{\rm RM}$ over its parameters $\phi$. With sigmoid $\sigma(z)=1/(1+e^{-z})$,

   $$
   \begin{aligned}
   \Delta_\phi&=r_\phi(x,y_w)-r_\phi(x,y_l),\\
   P_\phi(y_w\succ y_l\mid x)&=\sigma(\Delta_\phi),\\
   \mathcal L_{\rm RM}(\phi)&=-\mathbb E_{\rm triples}\log\sigma(\Delta_\phi).
   \end{aligned}
   $$

3. Use the fitted scores to train the policy. InstructGPT followed supervised fine-tuning with preference modeling and RL. A [reference penalty](#kl-penalty) discourages drift away from responses the grader knows how to score.

For the preference *6 + 6 = 12* over *12*:

- A score gap of 2 gives odds $e^2:1$ and probability $0.881$.
- Adding any prompt-dependent offset $c(x)$ to both scores cancels. Raw scores from separately trained graders need not be comparable.
- Doubling the scores doubles the gap. The odds become $e^4:1$.

:::{note} Q&A
:class: dropdown

**The reward model's held-out accuracy is stable and policy reward is rising. Why might human ratings fall?**

- A fixed preference split tests the old response distribution. Optimization can concentrate new responses in regions where the frozen grader systematically overestimates quality.
- On the same held-out prompts, collect blinded human comparisons between recent and earlier checkpoints. Randomize answer order and compare human win rates against predicted win probabilities.
- Inspect disagreements by response length and task. A widening gap concentrated in long answers can reveal a grader that rewards verbosity.
:::

&nbsp;

(rlaif)=
#### RLAIF

```{figure} ../../images/nlp-post-rl/rlaif.svg
:alt: A judge applies a show-the-calculation rubric to the same two answers twice. C wins when shown second and still wins when shown first. A judge always choosing the first slot would switch answers.
:width: 100%

Reversing the display order separates a consistent preference for C from an unconditional preference for the first slot.
```

{span .concept-label}`What:` Reinforcement learning from AI feedback (RLAIF) uses a [model judge](../eval.md#llm-as-a-judge) to supply comparisons or direct scores.

{span .concept-label}`Why:`

- A judge can apply a detailed rubric across many more samples than a human panel can review.
- Changing the label source need not change the policy optimizer.
- A judge related to the policy may share its blind spots. Swapping answer order detects position bias, not systematic reasoning errors.

{span .concept-label}`How:` Constitutional AI separates two uses of a written set of principles. {cite:p}`bai2022constitutional`

1. **Critique and revision.** A model critiques a response against a principle, revises it, and provides examples for supervised training.
2. **Comparison.** A model judges pairs under the principles. The resulting preferences train a reward model as in [RLHF](#rlhf), which then scores new rollouts.

**Direct RLAIF** instead asks a judge to score new rollouts during RL. {cite:p}`lee2023rlaif`

- It needs neither a separate reward model trained on old judge labels nor a formal constitution.
- Every new rollout incurs judge inference cost.

&nbsp;

(rlvr)=
#### RLVR

```{figure} ../../images/nlp-post-rl/rlvr.svg
:alt: A checker extracts 12 from 6 plus 6 equals 12, 10 from 6 plus 4 equals 10, and 12 from the false statement 6 plus 4 equals 12. The first and third pass.
:width: 100%

The checker accepts the false equality *6 + 4 = 12*. It verifies only the final answer to *3 × 4*.
```

{span .concept-label}`What:` Reinforcement learning with verifiable rewards (RLVR) scores solutions with a programmatic test. {cite:p}`lambert2024tulu`

{span .concept-label}`Why:`

- A mathematical equivalence checker or unit test suite can evaluate unfamiliar solutions without a learned preference model.
- Only the tested property is verified. A passing final answer need not follow from the reasoning, and a finite test suite cannot generally prove correctness.

{span .concept-label}`How:` Let $\operatorname{ext}(y)$ [extract the final answer](../eval.md#answer-extraction), $a^*$ be the target and $F(y)$ indicate valid formatting. One possible reward, with format weight $\eta\ge0$, is

$$
r(x,y)=\mathbf 1[\operatorname{ext}(y)=a^*]+\eta F(y).
$$

The [four attempts](#setup) use $\eta=0$.

- Rejecting *12.0* when the target is *12* can penalize a correct solution.
- Accepting any occurrence of *12* can reward a response that lists every possible answer.
- A format bonus helps extraction only if its rule matches the parser. Each additional component gives the policy another objective it can exploit.
- Binary rewards leave [group baselines](#grpo) with no contrast on all-pass or all-fail prompts.

DeepSeek-R1-Zero used rule-based accuracy and format rewards directly on a base model. {cite:p}`deepseekai2025deepseek`

- Without an initial supervised stage, the authors observed longer reasoning and self-checks, but also poor readability and language mixing.
- DeepSeek-R1 added cold-start examples. Neither recipe makes final-answer accuracy a certificate of sound reasoning.

:::{note} Q&A
:class: dropdown

**Can a format bonus make an incorrect answer outrank a correct one?**

If accuracy is independently observable, a correct but misformatted answer earns $1$ and a wrong, well-formatted answer earns $\eta$. They tie at $\eta=1$ and reverse above it.

If parsing fails before correctness can be checked, the correct answer might receive zero. Then **any** positive format bonus can reverse the ranking. Log parse failures separately from mathematical errors.
:::

&nbsp;

(kl-penalty)=
### KL Penalty

```{figure} ../../images/nlp-post-rl/kl.svg
:alt: For two answers and a uniform reference, unregularized expected reward rises linearly with the probability of 12. With a KL coefficient of one over log three, the penalized objective peaks at probability 0.75.
:width: 100%

The reference gives each answer 50%. One point for *12* makes its optimum 100% without a penalty and 75% with the illustrated penalty.
```

{span .concept-label}`What:` A Kullback–Leibler (KL) penalty charges the current policy $\pi_\theta$ for moving away from a **frozen reference** $\pi_{\rm ref}$.

{span .concept-label}`Why:`

- Maximizing a learned score alone can concentrate the policy on a narrow set of high-scoring mistakes.
- The reference, often the supervised model, stays fixed across batches. The [rollout policy](#training-loop) changes.
- [Reverse KL](kd.md#rkld) penalizes placing mass where the reference puts very little. It tolerates dropping some reference modes, so it guarantees neither diversity nor protection from reward hacking.

{span .concept-label}`How:` At a fixed prompt $x$, write $p(y)=\pi_\theta(y\mid x)$ and $q(y)=\pi_{\rm ref}(y\mid x)$. For penalty strength $\beta>0$, maximize

$$
\begin{aligned}
J_\beta(p)&=\mathbb E_p[r(x,y)]-\beta D_{\rm KL}(p\Vert q),\\
D_{\rm KL}(p\Vert q)&=\mathbb E_p\log\frac{p(y)}{q(y)}.
\end{aligned}
$$

The unrestricted optimum for a fixed, bounded reward reweights the reference by **exponentiated reward**:

$$
p^*(y)=\frac{q(y)e^{r(x,y)/\beta}}{Z(x)},\qquad
Z(x)=\sum_y q(y)e^{r(x,y)/\beta}.
$$

- With equal reference odds, a one-point gap and $\beta=1/\log 3$, the optimal odds are $3:1$. The better answer gets 75%.
- As $\beta$ grows, the policy approaches the reference. As $\beta\to0^+$ it favors the best attainable rewards.
- [DPO](sft.md#dpo) uses the inverse relation to express reward differences through policies.

The sequence log ratio is a sum of token log ratios. At a fixed prefix, let $p$ and $q$ now denote **next-token** distributions with common positive support. For token $a\sim p$, write $u=q(a)/p(a)$.

- **Reward-level KL.** Use $k_1=-\log u$. Subtract $\beta\sum_t k_{1,t}$ from the sampled task score, or assign the penalties at their token positions. A critic then predicts the shaped return.
- **Loss-level KL.** Subtract a regularizer such as $\beta k_3$, with $k_3=u-1-\log u$, directly from the maximized surrogate. Group standardization then leaves the penalty's scale unchanged.

:::{dropdown} Table · One-sample estimates of the conditional KL

| Estimate | Mean under $p$ | Behavior |
|:--|:--|:--|
| $k_1=-\log u$ | Exact KL | Negative on tokens with $q(a)>p(a)$ |
| $k_2=\tfrac12(\log u)^2$ | Generally biased | Nonnegative, second-order approximation near equality |
| $k_3=u-1-\log u$ | Exact KL | Nonnegative; large $u$ can give high variance |
:::

:::{note} Q&A
:class: dropdown

**A minibatch reports negative KL. Is the implementation wrong?**

- A sample mean of $k_1$ can be negative. A draw with $p(a)=0.2$ and $q(a)=0.4$ contributes $-\log 2$.
- A materially negative mean of $k_3$ is inconsistent with the formula. Check the sign of the log ratio and the precision of the subtraction near $u=1$.
- Neither estimator has the stated on-policy guarantee if the observations came from a different distribution. Check the logged sampler probabilities before diagnosing the penalty.

**Does differentiating an unbiased KL estimate give the reverse-KL gradient?**

No. Holding the sampled token and prefix fixed ignores how their sampling probabilities depend on $\theta$. With $p=p_\theta$ and fixed $q$,

$$
\nabla_\theta k_3=(1-u)\nabla_\theta\log p(a).
$$

Even with an on-policy draw, the **mean of this derivative** is

$$
\begin{aligned}
\mathbb E_p[\nabla_\theta k_3]
&=\sum_a(p(a)-q(a))\nabla_\theta\log p(a)\\
&=-\sum_a q(a)\nabla_\theta\log p(a)\\
&=\nabla_\theta D_{\rm KL}(q\Vert p).
\end{aligned}
$$

- The $p$ term vanishes because $\nabla_\theta\sum_a p(a)=0$. At this prefix the result is the **forward** KL gradient.
- On reused data even the sampling distribution is different. A fixed-sample $k_3$ loss is a surrogate, not the exact gradient of the sequence reverse KL.
:::

:::{tip} Derivation · Why the exponential tilt is optimal
:class: dropdown

1. Normalize $q(y)e^{r(x,y)/\beta}$ by $Z(x)$ to define $p^*$. Take logs wherever $q(y)>0$:

   $$
   \log p^*(y)=\log q(y)+r(x,y)/\beta-\log Z(x).
   $$

2. For any policy supported on the reference, substitute this expression into its KL to $p^*$:

   $$
   \begin{aligned}
   D_{\rm KL}(p\Vert p^*)
   &=\mathbb E_p[\log p-\log p^*]\\
   &=D_{\rm KL}(p\Vert q)-\mathbb E_p[r]/\beta\\
   &\quad+\log Z(x).
   \end{aligned}
   $$

3. Rearrange:

   $$
   J_\beta(p)=\beta\log Z(x)-\beta D_{\rm KL}(p\Vert p^*).
   $$

   The first term is independent of $p$. The second is nonpositive and vanishes exactly at $p=p^*$.
:::

:::{tip} Derivation · Why adding a term makes the sample nonnegative
:class: dropdown

1. Under $p$, the ratio has mean one:

   $$
   \mathbb E_p[u]=\sum_a p(a)\frac{q(a)}{p(a)}=\sum_a q(a)=1.
   $$

   The last sum needs all reference mass to lie on the sampling support.

2. Thus $u-1$ is a zero-mean **control variate**. Adding it to $k_1$ leaves the mean unchanged. Concavity gives $\log u\le u-1$, so $k_3\ge0$ for each draw.

3. Near $u=1$, put $u=1+h$. Then $-\log(1+h)=-h+h^2/2+O(h^3)$. Adding $h$ cancels the first-order fluctuation. Far from one, $k_3$ grows roughly linearly for large $u$, unlike $k_1$.
:::

&nbsp;

(training-loop)=
### Training Loop

```{figure} ../../images/nlp-post-rl/loop.svg
:alt: A batch is drawn when the probability of 12 is 0.4. Across three updates the current probabilities are 0.4, 0.44 and 0.6. The logged probability stays 0.4 until the next rollout, while the reference stays at 0.5 throughout.
:width: 100%

The second and third updates reuse a batch drawn at 0.40. Synchronizing the sampler changes the next batch, not the history of this one.
```

{span .concept-label}`What:` Online policy training alternates between collecting responses and updating the model.

- The **current policy** $\pi_\theta$ changes with each optimizer step.
- The **behavior policy** $\pi_{\rm old}$ sampled the batch. Its logged probabilities stay fixed for that batch.
- The optional **reference policy** $\pi_{\rm ref}$ anchors the [KL penalty](#kl-penalty) across batches.

{span .concept-label}`Why:`

- Long [sequential decoding](../infer/cache.md#decode) can take more time than the parallel training pass.
- Reusing a batch spreads that generation cost over several updates. Each update can make the data less representative of the current policy.

{span .concept-label}`How:`

1. **Roll out.** Sample prompts and generate $G$ responses per prompt. Save token IDs, response masks and actual sampling log probabilities.
2. **Grade.** Compute task scores and any reward penalties. Record whether each response finished or hit a length cap.
3. **Estimate advantage.** Compare a return with a baseline to obtain a signed training signal. Freeze the estimates and any critic targets for the update.
4. **Update.** Take $\mu$ gradient steps using the batch. The sampled token's likelihood ratio at prefix $s_t$ is

   $$
   \rho_t=\frac{\pi_\theta(y_t\mid s_t)}{\pi_{\rm old}(y_t\mid s_t)}.
   $$

5. **Synchronize.** Send updated weights to the rollout workers for the next batch.

Dividing the three current probabilities $0.40,\ 0.44,\ 0.60$ by the logged $0.40$ gives ratios $1,\ 1.1,\ 1.5$.

- **First update.** With fresh data and matching engines, the ratio is one **in value**. Its derivative need not vanish: only the numerator changes during optimization.
- **Memory.** The policy, sampler, reference, grader and critic need not occupy five separate networks. A critic can share the policy backbone, and a programmatic checker needs no reward-model weights.
- **Waiting time.** In a synchronous group, one long response can delay all comparisons. Overlapping generation with training reduces idle time but introduces extra policy lag.

:::{dropdown} Table · Which models require memory?

| Role | What must be available | When needed |
|:--|:--|:--|
| Policy | Trainable weights, gradients and optimizer state | Every update |
| Rollout policy | Weights for generation; logged probabilities suffice for sampled ratios afterward | Data collection |
| Frozen reference | Weights or cached scores on the batch | Reference penalty |
| Reward model | Grader weights or an external scoring service | Learned reward |
| Critic | Value predictions, trainable parameters and optimizer state | Actor–critic methods such as PPO |
:::

:::{note} Q&A
:class: dropdown

**A batch is split into eight microbatches. Are all eight updates on-policy?**

- With gradient accumulation and **one** optimizer step at the end, every microbatch sees the same weights. Assuming matching sampling and training distributions, all eight are on-policy.
- With **eight** optimizer steps, only the first is guaranteed to use the sampling weights. Disjoint examples do not prevent policy lag.

**Which logit and mask correspond to the first generated token?**

- In a causal model, the last prompt position predicts the first response token. Align each token's label with the preceding position's logits.
- Apply the response mask to **target tokens**. Include a sampled EOS; exclude prompt tokens, padding and any stop marker inserted by the trainer.
- If EOS doubles as the padding ID, use recorded response lengths rather than masking every occurrence of that ID.
:::

&nbsp;

(algorithms)=
## Algorithms

{span .concept-label}`What:` Policy-gradient algorithms choose how much each sampled token contributes to a parameter update.

{span .concept-label}`Why:` Token probabilities can change even when the probability of a complete response stays fixed. Consider [response A](#setup), *12 EOS*:

- The probability of *12* rises from $0.4$ to $0.6$. Its ratio is $0.6/0.4=1.5$.
- The probability of EOS after *12* falls from $0.9$ to $0.6$. Its ratio is $0.6/0.9=2/3$.
- Both joint probabilities equal $0.36$: $0.4\times0.9=0.6\times0.6$. The **sequence ratio is one**.

{span .concept-label}`How:` For response $i$ at position $t$, let $s_{i,t}=(x,y_{i,<t})$ and define the token score gradient $g_{i,t}$ and ratio $\rho_{i,t}$:

$$
\begin{aligned}
g_{i,t}&=\nabla_\theta\log\pi_\theta(y_{i,t}\mid s_{i,t}),\\
\rho_{i,t}&=\frac{\pi_\theta(y_{i,t}\mid s_{i,t})}
{\pi_{\rm old}(y_{i,t}\mid s_{i,t})}.
\end{aligned}
$$

The unit of [importance sampling](../../rl/value.md#importance-sampling) determines what the ratio corrects, assuming adequate support:

- **One token.** At a fixed prefix, $\rho_{i,t}$ corrects the action distribution from old to current. It does not correct the distribution of earlier prefixes.
- **Whole response.** The exact ratio is $\prod_{t=1}^{T_i}\rho_{i,t}$. Products over long responses can have enormous variance.

The objectives below are **maximized**. For [gradient descent](../../dl/train/optim.md), use $\mathcal L=-J$: subtracting $\nabla\mathcal L$ adds $\nabla J$.

- [REINFORCE](#reinforce) weights the score gradients of fresh samples by an advantage.
- [PPO](#ppo) and the [GRPO](#grpo) family trade exact correction for more stable reuse of rollout data.
- [Aggregation](#design-space) determines how much each response contributes after weighting its tokens.

&nbsp;

(reinforce)=
### REINFORCE

```{figure} ../../images/nlp-post-rl/reinforce.svg
:alt: Subtracting a fixed baseline of 0.5 gives the successful response 12 EOS a weight of positive 0.5 at both tokens. The failed response 10 EOS gets negative 0.5 at both tokens.
:width: 100%

One signed weight multiplies every token's log-probability gradient. Even EOS receives opposite weights in the two different prefixes.
```

{span .concept-label}`What:` [REINFORCE](../../rl/policy.md#reinforce) weights each sampled response's log-probability gradient by its reward minus a baseline. {cite:p}`williams1992simple`

{span .concept-label}`Why:` Neither a discrete draw nor a checker has to be differentiable. The derivative comes from **how likely the response was**, not from the program that graded it.

{span .concept-label}`How:` Sample a complete response $y$ of length $T$ from the current policy at prompt $x$. Hold the grader and a draw-independent baseline $b(x)$ fixed during differentiation:

$$
\begin{aligned}
\hat A&=r(x,y)-b(x),\\
\nabla_\theta J
&=\mathbb E_{x,y}\left[\hat A
\sum_{t=1}^{T}\nabla_\theta\log\pi_\theta(y_t\mid x,y_{<t})\right].
\end{aligned}
$$

With a fixed baseline $b(x)=0.5$, the two outcomes give opposite signals:

- **Success** ($\hat A=+0.5$). The term pushes up the sampled response's log probability, as if the model were imitating its own answer under supervised training.
- **Failure** ($\hat A=-0.5$). The term pushes down the sampled response's log probability, even for tokens it shares with a correct answer.
- Both terms update the **same parameters**. Their combined effect need not move every token probability in the direction its own term favors.

A baseline can remove an arbitrary reward offset without changing the expected gradient.

- The conditional mean reward is a useful choice. The [minimum-variance baseline](../../rl/policy.md#reinforce) also weights by squared gradient norm.
- Estimating the mean **from the very response being scored** breaks the independence argument. [RLOO](#rloo) avoids this dependence.

:::{note} Q&A
:class: dropdown

**Does a zero mean advantage imply a zero policy gradient?**

No. Suppose two responses have advantages $+0.5$ and $-0.5$ and score gradients $g_A$ and $g_B$. Their average gradient is $(g_A-g_B)/4$. It vanishes only when the two score gradients agree.

**What goes wrong if gradients flow through a learned baseline?**

Differentiating $(r-b_\theta)\log\pi_\theta$ adds $-\log\pi_\theta\,\nabla_\theta b_\theta$ to the actor gradient. Detach the advantage in the actor loss and train the value estimate with its own target, even if both heads share a backbone.
:::

:::{tip} Derivation · Differentiate the distribution, not the grader
:class: dropdown

1. At fixed $x$, write $p_\theta(y)=\pi_\theta(y\mid x)$. Since $r$ does not depend on $\theta$,

   $$
   \begin{aligned}
   \nabla_\theta J_x
   &=\sum_y r(x,y)\nabla_\theta p_\theta(y)\\
   &=\mathbb E_{p_\theta}[r(x,y)\nabla_\theta\log p_\theta(y)].
   \end{aligned}
   $$

   The second line uses $\nabla p=p\nabla\log p$ for positive probabilities.

2. The expected baseline contribution vanishes:

   $$
   \mathbb E_{p_\theta}[b(x)\nabla_\theta\log p_\theta(y)]
   =b(x)\nabla_\theta\sum_y p_\theta(y)=0.
   $$

3. Subtract that zero and expand $\log p_\theta(y)$ as a sum of token log probabilities. Averaging over prompts gives the response-level case of the [policy-gradient theorem](../../rl/policy.md#policy-gradient-theorem).
:::

&nbsp;

(rloo)=
#### RLOO

```{figure} ../../images/nlp-post-rl/rloo.svg
:alt: From rewards 1, 0, 1, 0 leave out A to get a baseline of one third and advantage plus two thirds. Leave out B to get a baseline of two thirds and advantage minus two thirds.
:width: 100%

A success faces one success among its three peers. A failure faces two. Neither contributes to its own baseline.
```

{span .concept-label}`What:` REINFORCE Leave-One-Out (RLOO) compares each attempt with the mean reward of the **other** attempts at that prompt. {cite:p}`kool2019buy,ahmadian2024back`

{span .concept-label}`Why:`

- The other responses estimate the prompt's expected score without a learned critic.
- Under independent sampling, each baseline is independent of its own response. This preserves the expected on-policy gradient.

{span .concept-label}`How:` For $G>1$ independent attempts with rewards $r_i$ and mean $\mu_G=G^{-1}\sum_i r_i$,

$$
\begin{aligned}
\hat A_i
&=r_i-\frac{\sum_{j\ne i}r_j}{G-1}\\
&=r_i-\frac{G\mu_G-r_i}{G-1}
=\frac{G}{G-1}(r_i-\mu_G),\\
\hat g&=\frac1G\sum_i\hat A_i\nabla_\theta\log\pi_\theta(y_i\mid x).
\end{aligned}
$$

Here $\hat g$ estimates the policy gradient. For rewards $(1,0,1,0)$:

- Leaving each response out gives $(2/3,-2/3,2/3,-2/3)$.
- Subtracting the common group mean gives $(1/2,-1/2,1/2,-1/2)$.
- For fixed $G$, common centering scales the entire RLOO gradient by $(G-1)/G$ without changing its direction.

The plain estimator needs fresh samples and gives no prefix-specific credit.

:::{note} Q&A
:class: dropdown

**Can a single learning-rate adjustment correct common centering when group sizes vary?**

No. A group of two retains $1/2$ of its RLOO gradient, while a group of eight retains $7/8$. A global multiplier cannot restore both weights. Apply the correction $G/(G-1)$ per group, before aggregation.

**When might omitting PPO clipping make little difference?**

- Ahmadian et al. observed clipping on average less than 5% of the time per batch in their RLHF experiments. That can help explain why simple updates competed there.
- For long, repeatedly reused responses, measure the magnitude of the affected gradients as well as the fraction clipped. A few terms can dominate the update.
:::

&nbsp;

(ppo)=
### PPO

```{figure} ../../images/nlp-post-rl/ppo.svg
:alt: For advantage plus one the PPO objective rises with ratio until 1.2 and then flattens. For advantage minus one the objective is flat below 0.8 and falls above it. The opposite sides retain their slopes.
:width: 100%

The plateau switches sides when the advantage changes sign. A ratio of 1.5 still has a gradient if the token should become **less** likely.
```

{span .concept-label}`What:` Proximal Policy Optimization ([PPO](../../rl/policy.md#ppo)) reuses rollout data with a clipped policy objective. {cite:p}`schulman2017proximalpolicyoptimizationalgorithms`

{span .concept-label}`Why:` Repeated updates can keep increasing a rewarded token's probability long after the batch was sampled.

- PPO removes the incentive for **further movement in the rewarded direction** beyond a threshold.
- It preserves the incentive to correct movement the other way.

{span .concept-label}`How:` Divide the sampled token's current probability by its logged rollout probability to get $\rho$. Hold advantage $A$ fixed. With lower and upper limits $l,h$, define

$$
\begin{aligned}
C(\rho,A;l,h)&=\min\{\rho A,\ \operatorname{clip}(\rho,l,h)A\},\\
J_{\rm PPO}&=\mathbb E_t[C(\rho_t,\hat A_t;1-\epsilon,1+\epsilon)].
\end{aligned}
$$

PPO averages over sampled response positions. With width $\epsilon=0.2$, $\operatorname{clip}$ clamps to $[0.8,1.2]$. Clamping alone would flatten **both** tails. Taking the minimum makes the plateau depend on the sign of $A$:

- **Positive advantage:** the term stops rewarding a probability increase once $\rho>1.2$.
- **Negative advantage:** the term stops rewarding a probability decrease once $\rho<0.8$.

{span .critical}`A flat term removes that term's gradient. It does not constrain the next policy to stay inside the clip interval.`

```{figure} ../../images/nlp-post-rl/critic.svg
:alt: On 12 then EOS, the critic predicts 0.5 before 12, 0.9 before EOS and zero after termination. With rewards zero and one the temporal differences are 0.4 and 0.1.
:width: 100%

Only EOS earns an immediate reward. The critic attributes most of the improvement in expected outcome to choosing *12*.
```

**Token credit.** In actor–critic PPO, the critic predicts the future return at each prefix.

- Freeze its rollout prediction $V_t$ from before token $t$. Set $V_{T+1}=0$ at true termination after $T$ tokens.
- For immediate reward $r_t$ and discount one, [generalized advantage estimation](../../rl/policy.md#gae) (GAE) weights future temporal-difference residuals $\delta_t$ by powers of $\lambda\in[0,1]$. {cite:p}`schulman2016high`

$$
\delta_t=r_t+V_{t+1}-V_t,\qquad
\hat A_t=\sum_{j=0}^{T-t}\lambda^j\delta_{t+j}.
$$

For *12 EOS*, $\hat A_1=0.4+0.1\lambda$ and $\hat A_2=0.1$.

- **$\lambda=0$:** the first estimate uses only the critic's one-step change, $0.4$.
- **$\lambda=1$:** the values telescope to $\hat A_t=\sum_{j=t}^T r_j-V_t$. With only a terminal reward, the first estimate is $r(x,y)-V_1=0.5$.

The trainable critic $V_\psi$ learns from sparse outcomes while the policy keeps changing.

- Fit $V_\psi$ by minimizing $\mathbb E_t[(V_\psi(s_t)-\hat R_t)^2]$ against frozen targets $\hat R_t=\hat A_t+V_t$.
- Smaller $\lambda$ can reduce sampling noise but puts more weight on possibly inaccurate critic predictions.

:::{dropdown} Table · Contribution to the maximized objective

| Advantage | $\rho<0.8$ | $0.8<\rho<1.2$ | $\rho>1.2$ |
|:--|:--|:--|:--|
| $A>0$ | $\rho A$ | $\rho A$ | $1.2A$, flat |
| $A<0$ | $0.8A$, flat | $\rho A$ | $\rho A$ |
:::

:::{note} Q&A
:class: dropdown

**Why can a run report 40% of ratios outside the clip interval but almost no flat terms?**

- Tokens with $A>0$ and $\rho<l$, or $A<0$ and $\rho>h$, are outside the interval but still on the sloped branch.
- Log the fraction on a plateau separately from the fraction outside the interval. The plateau test needs the sign of the advantage.

**Should every length-capped response have zero terminal value?**

- If the cap defines the end of the task, apply the specified final grade and use zero continuation value.
- If collection merely stopped early in a continuing task, bootstrap from the critic's estimate at the last observed prefix. Otherwise a time limit silently changes the return target.
- Do not propagate residuals across a reset into the next prompt.
:::

:::{tip} Derivation · From the minimum to a gradient mask
:class: dropdown

1. For positive $A$, multiplying by $A$ preserves the order. The smaller branch is $A\min(\rho,h)$. For negative $A$, the order reverses, giving $A\max(\rho,l)$.
2. The denominator of $\rho$ is fixed, so for token $y_t$ at state $s_t$,

   $$
   \nabla_\theta\rho=\rho\nabla_\theta\log\pi_\theta(y_t\mid s_t).
   $$

3. The plateau has constant value $hA$ or $lA$. Away from the kinks,

   $$
   \nabla_\theta C=
   \begin{cases}
   0 & A>0,\ \rho>h,\\
   0 & A<0,\ \rho<l,\\
   A\nabla_\theta\rho&\text{otherwise}.
   \end{cases}
   $$

   A mask reproduces this derivative, not the objective value. Other terms, including a separate KL penalty, may still move the token.
:::

&nbsp;

(grpo)=
### GRPO

```{figure} ../../images/nlp-post-rl/grpo.svg
:alt: Rewards 1, 0, 1, 0 have mean 0.5 and population standard deviation 0.5. GRPO assigns advantages plus one, minus one, plus one, minus one. Within each response every token gets the same signed advantage.
:width: 100%

The correct two-token and six-token answers both get advantage $+1$. GRPO averages their token terms separately, so the responses have equal outer weight.
```

{span .concept-label}`What:` Group Relative Policy Optimization (GRPO) replaces PPO's learned critic with comparisons among responses to the same prompt. {cite:p}`shao2024deepseekmath`

{span .concept-label}`Why:`

- A separate critic can require another large trainable model and optimizer. Sampling more responses trades generation time for that memory.
- The group estimates a prompt baseline, not the expected score after every prefix. In outcome-supervised GRPO, **every token in a response shares one advantage**.

{span .concept-label}`How:` For $G$ rollouts from $\pi_{\rm old}$ with rewards $r_i$, use the population standard deviation here:

$$
\begin{aligned}
\mu_G&=\frac1G\sum_i r_i,\\
\sigma_G^2&=\frac1G\sum_i(r_i-\mu_G)^2,\\
\hat A_i&=\begin{cases}
(r_i-\mu_G)/\sigma_G & \sigma_G>0,\\
0 & \sigma_G=0.
\end{cases}
\end{aligned}
$$

- For $(1,0,1,0)$, $\mu_G=\sigma_G=0.5$ and the advantages are $(1,-1,1,-1)$.
- For $(1,1,1,1)$ the denominator vanishes. **Unanimous rewards give no relative task signal**, although a separate regularizer can still contribute.

Let $\rho_{i,t}$ be the [current-to-rollout token ratio](#algorithms), $T_i$ the response length, and $C$ the [PPO minimum](#ppo) with limits $l=1-\epsilon$ and $h=1+\epsilon$. GRPO maximizes the average over sampled prompt groups of

$$
\hat J_{\rm GRPO}=
\frac1G\sum_i\frac1{T_i}\sum_{t=1}^{T_i}
\left[C(\rho_{i,t},\hat A_i;l,h)-\beta k_{3,i,t}\right].
$$

The two normalizations and the [reference penalty](#kl-penalty) have distinct effects:

- Dividing centered rewards by $\sigma_G$ removes the group's reward scale.
- Dividing by $T_i$ gives each answer its own token average.
- The penalty $\beta k_{3,i,t}$ stays outside both the reward mean and standard deviation. Omitting it saves a reference pass but removes the anchor against cumulative drift.

DeepSeekMath used $G=64$ and $\beta=0.04$. The stated DeepSeek-R1-Zero objective also includes a reference term. {cite:p}`shao2024deepseekmath,deepseekai2025deepseek`

- [Dr. GRPO](#dr-grpo) changes both normalizations.
- [DAPO](#dapo) also changes which groups enter the batch.
- [GSPO](#gspo) and [CISPO](#cispo) change what gets clipped.

:::{note} Q&A
:class: dropdown

**A prompt has two successes and two failures, but every advantage is zero. What distributed-training bug could cause this?**

- One worker might see $(1,1)$ and another $(0,0)$. Standardizing each shard separately produces two unanimous groups.
- Preserve prompt and group IDs through batching. Combine counts, sums and squared sums across the full group before computing advantages.

**Would adding a small constant to the standard deviation recover a task gradient for an all-fail group?**

No. It prevents division by zero, but the centered numerators are still zero. A nonzero update can still come from the KL term, other prompts or optimizer momentum.
:::

&nbsp;

(dr-grpo)=
#### Dr. GRPO

```{figure} ../../images/nlp-post-rl/dr-grpo.svg
:alt: Before the group average, GRPO assigns each wrong token magnitude one half for B and one sixth for D. With centered rewards and fixed budget eight, Dr. GRPO assigns one sixteenth to every token of both responses.
:width: 100%

For the same wrong answer, GRPO's per-token coefficient is three times as large in B as in D. A fixed denominator removes that difference.
```

{span .concept-label}`What:` Dr. GRPO (GRPO Done Right) uses centered rewards and a fixed token budget instead of GRPO's two normalizations. {cite:p}`liu2025understanding`

{span .concept-label}`Why:` Two normalizations in [GRPO](#grpo) change which examples influence training:

- For equal negative advantages, a longer wrong response gets a smaller penalty per token. For equal positive advantages, a shorter correct response gets a stronger push per token.
- With binary pass fraction $f$, the group deviation is $\sqrt{f(1-f)}$. Dividing by it amplifies centered rewards more in nearly unanimous groups than in balanced ones.
- A lone success in four attempts gets $(1-1/4)/\sqrt{(1/4)(3/4)}=\sqrt3$ instead of the balanced group's $1$.

{span .concept-label}`How:` Set $\hat A_i=r_i-\mu_G$ for reward $r_i$ and group mean $\mu_G$. With a fixed generation budget $L_{\max}$, group size $G$, token ratios $\rho_{i,t}$ and the [clipped term](#ppo) $C$, the task surrogate per group is

$$
\hat J_{\rm Dr}=
\frac1{G L_{\max}}\sum_i\sum_{t=1}^{T_i}
C(\rho_{i,t},\hat A_i;l,h).
$$

At unit ratios, compare the two [wrong answers](#setup) before the common factor $1/G$:

- GRPO gives B and D coefficients of $-1/2$ and $-1/6$ per token.
- Dr. GRPO gives both $-0.5/8=-1/16$ with budget $L_{\max}=8$.
- These are **multipliers** of different gradient vectors, not measured parameter changes.

Liu et al. observed less growth in incorrect response lengths after removing these normalizations. Length growth alone is weak evidence of better reasoning.

:::{note} Q&A
:class: dropdown

**What happens if one task pays 100 points for success and another pays one?**

- For identical success patterns, centering alone leaves the first task's advantage magnitudes 100 times larger. A single batch-wide scale preserves that ratio.
- Per-group standardization cancels the factor but also reweights prompts by their observed difficulty.
- If the units are arbitrary, rescale each task by a fixed known range before centering. This avoids a random divisor estimated from each group.
:::

&nbsp;

(dapo)=
#### DAPO

```{figure} ../../images/nlp-post-rl/dapo.svg
:alt: Three four-attempt groups score 1111, 1010 and 0000. Only the mixed group remains. Its answer lengths are two, two, six and six, so its sixteen token positions share the same divisor.
:width: 100%

Twelve attempts generate one mixed group. The retained short responses each provide two terms and the long ones six, all divided by 16.
```

{span .concept-label}`What:` Decoupled Clip and Dynamic Sampling Policy Optimization (DAPO) adapts GRPO to long reasoning traces. {cite:p}`yu2025dapo`

{span .concept-label}`Why:`

- An all-pass or all-fail group gives no contrast in binary correctness.
- A rare but useful token can lose its positive gradient after a small absolute probability increase.
- A hard cutoff can make an almost finished solution indistinguishable from an incorrect one.

{span .concept-label}`How:` **Dynamic sampling** retains prompts with both correct and incorrect attempts. For $G$ attempts with binary correctness indicators $c_i$:

1. Keep groups with $0<\sum_i c_i<G$.
2. Refill the batch with new groups. This changes the prompt mix and can require many more generations per update.

```{figure} ../../images/nlp-post-rl/length.svg
:alt: With a toy budget of eight tokens and a four-token penalty zone, the added reward is zero through token four, minus 0.5 at six and minus one at eight.
:width: 100%

An illustrative four-token ramp charges the six-token solution half a point before the hard cutoff at eight.
```

**Shape the reward before standardization.** For length $T$, budget $L_{\max}$ and ramp width $0<W\le L_{\max}$, add

$$
R_{\rm length}(T)=
-\operatorname{clip}\left(\frac{T-(L_{\max}-W)}{W},0,1\right).
$$

- The penalty is zero through $L_{\max}-W$ and reaches $-1$ at $L_{\max}$. It rewards finishing within budget, not mathematical correctness.
- With $L_{\max}=8$ and $W=4$, the [four scores](#setup) $(1,0,1,0)$ become $(1,0,0.5,-0.5)$ before [group standardization](#grpo).

**Clip-Higher** changes the [PPO](#ppo) limits to $l=1-0.20=0.80$ and $h=1+0.28=1.28$.

- For a token sampled with probability $0.01$, the positive-advantage plateau starts at $0.0128$ instead of $0.012$.
- For a token at $0.9$, even the old threshold $1.2\times0.9=1.08$ is unreachable.
- Raising only $h$ leaves the negative-advantage plateau in place. It can help preserve [exploration](#entropy-collapse), but the positive gradient still cuts off eventually. [CISPO](#cispo) caps the weight instead.

**Average over generated tokens.** Let $\mathcal B$ index retained responses of lengths $T_i$, with $N=\sum_{i\in\mathcal B}T_i$. Use token ratios $\rho_{i,t}$ and standardized advantages $\hat A_i$ in the clipped term $C$:

$$
\hat J_{\rm DAPO}=\frac1N\sum_{i\in\mathcal B}\sum_{t=1}^{T_i}
C(\rho_{i,t},\hat A_i;0.80,1.28).
$$

- There is no reference KL here. The retained example contributes $2+2+6+6=16$ token terms with a shared divisor.
- Unlike [Dr. GRPO](#dr-grpo), the denominator varies with batch length. For **identical numerators**, this rescales the batch without changing relative weights within it. The full methods also differ in their advantages and clipping.

:::{note} Q&A
:class: dropdown

**Does averaging each worker's token mean implement the same objective?**

Not in general. If one worker has 4 tokens and another 12, equal averaging gives each 50% of the weight instead of 25% and 75%.

1. Count valid response tokens across all workers and accumulated microbatches.
2. Divide each local sum by that global count. If the distributed backend **averages** gradients across workers, multiply each local contribution by the worker count to compensate.
3. Check the resulting gradient against one computed over the concatenated batch with the same masks and no extra accumulation scaling.
:::

&nbsp;

(gspo)=
#### GSPO

```{figure} ../../images/nlp-post-rl/gspo.svg
:alt: The log ratios of the answer token 12 and EOS are plus 0.405 and minus 0.405. They cancel, so the normalized response ratio is one. With positive advantage GRPO masks 12, but GSPO keeps both tokens.
:width: 100%

The changes in *12* and EOS cancel in log space. A sequence test keeps both terms even though the first token crosses the GRPO upper threshold.
```

{span .concept-label}`What:` Group Sequence Policy Optimization (GSPO) clips one **length-normalized likelihood ratio per response**. {cite:p}`zheng2025group`

{span .concept-label}`Why:`

- Small parameter changes can switch expert routes in a mixture-of-experts model and produce large token-level likelihood changes.
- Averaging log ratios can smooth isolated spikes. It can also hide large changes of opposite signs.

{span .concept-label}`How:`

1. For response $i$ of length $T_i$, take the geometric mean $s_i$ of its current-to-rollout token ratios $\rho_{i,t}$.
2. Apply the [PPO minimum](#ppo) $C$ once per response, using the [group advantage](#grpo) $\hat A_i$. Average over the $G$ attempts:

$$
\begin{aligned}
s_i&=\left(\frac{\pi_\theta(y_i\mid x)}{\pi_{\rm old}(y_i\mid x)}\right)^{1/T_i}\\
&=\exp\left(\frac1{T_i}\sum_t\log\rho_{i,t}\right),\\
\hat J_{\rm GSPO}&=\frac1G\sum_i C(s_i,\hat A_i;l,h).
\end{aligned}
$$

For [*12 EOS*](#algorithms), $s_i=\sqrt{1.5\times(2/3)}=1$.

- With positive advantage, a token clip at 1.2 would remove the *12* term. GSPO keeps both.
- A sequence ratio above $h$ would instead suppress the **entire** positive-advantage response.
- The root makes $s_i$ comparable across lengths, **not** an exact sequence importance weight.

Mean log ratios can concentrate near zero. In a Qwen3-30B-A3B experiment:

- The authors used $l=1-3\times10^{-4}$ and $h=1+4\times10^{-4}$, far tighter than their token-level baseline.
- They trained without replaying the rollout's expert routes. This is not a general cure for [engine mismatch](#train-inference-mismatch).

The **GSPO-token** variant allows token-specific advantages. It recovers the same gradient when those advantages are constant within a response.

:::{note} Q&A
:class: dropdown

**How much can a 10,000-token response's likelihood change while its normalized ratio stays inside the window?**

- At $s_i=1.0003$, the full ratio is $s_i^{10000}\approx20.08$, even though $s_i<1.0004$.
- The narrow window applies to a **per-token geometric mean**. Even inside the window, the corresponding range of full ratios grows exponentially with length.
- Compute the mean log ratio directly rather than multiplying tiny probabilities.
:::

:::{tip} Derivation · Why every retained token gets the same multiplier
:class: dropdown

1. Write $g_{i,t}=\nabla_\theta\log\pi_\theta(y_{i,t}\mid s_{i,t})$ for the token score gradient at prefix $s_{i,t}$. The rollout policy is fixed, so $\nabla_\theta\log\rho_{i,t}=g_{i,t}$.
2. Differentiate the exponential of the mean log ratio:

   $$
   \nabla_\theta s_i=\frac{s_i}{T_i}\sum_t g_{i,t}.
   $$

3. Ignoring reference terms and assuming no plateau is active, the response contributions before the group average are

   $$
   \begin{aligned}
   \text{GRPO:}\quad &\frac{\hat A_i}{T_i}\sum_t\rho_{i,t}g_{i,t},\\
   \text{GSPO:}\quad &\frac{\hat A_i s_i}{T_i}\sum_t g_{i,t}.
   \end{aligned}
   $$

   The coefficient is shared in GSPO, but each token's score gradient still depends on its prefix.
:::

&nbsp;

(cispo)=
#### CISPO

```{figure} ../../images/nlp-post-rl/cispo.svg
:alt: For advantage plus one, the PPO coefficient of the log-probability gradient falls to zero beyond 1.2. DAPO keeps it until 1.28. CISPO with illustrative cap 1.2 stays at 1.2 even at ratio 1.5.
:width: 100%

At ratio 1.5, both PPO-style rules have dropped the token's positive gradient. CISPO keeps a multiplier of 1.2 with the illustrated cap.
```

{span .concept-label}`What:` Clipped IS-weight Policy Optimization (CISPO) caps an importance-sampling **weight** rather than flattening the policy objective. {cite:p}`minimax2025minimax`

{span .concept-label}`Why:` A previously rare token can become much more likely after one update. If it marks a useful change of reasoning, discarding further signal can be expensive.

- [DAPO](#dapo) delays the cutoff.
- CISPO keeps a bounded multiplier beyond it. At ratio 1.5 with unit advantage and cap 1.2, the multiplier is 1.2 instead of zero.

{span .concept-label}`How:` Let $\rho_{i,t}$ be the token likelihood ratio, $\hat A_i$ the [group advantage](#grpo) and $N$ the total response tokens in the reduction. With upper cap $h$, the upper-only version used by MiniMax takes

$$
\begin{aligned}
w_{i,t}&=\min(\rho_{i,t},h),\\
\hat J_{\rm CISPO}&=\frac1N\sum_{i,t}
\operatorname{sg}[w_{i,t}]\,\hat A_i
\log\pi_\theta(y_{i,t}\mid s_{i,t}).
\end{aligned}
$$

- Stop-gradient $\operatorname{sg}$ keeps the value of $w_{i,t}$ but sets its derivative to zero. Only the log probability of the sampled token at prefix $s_{i,t}$ is differentiated.
- MiniMax disabled the lower bound. A positive floor would amplify tokens whose probability fell sharply.
- Capping weights introduces bias. It does not bound the full gradient norm, the optimizer step or the policy's distance from a reference.

On Qwen2.5-32B-Base, MiniMax reported matching DAPO's AIME 2024 performance in about half the **training steps**. This does not imply the same wall-clock speedup.

:::{note} Q&A
:class: dropdown

**A positive-advantage token gets a negative log-probability coefficient inside the window. What could reverse the sign?**

Check whether the importance weight was detached. In the maximized objective, differentiating $\rho A\log p$ through both $\rho=p/p_{\rm old}$ and $\log p$ gives coefficient $\rho A(1+\log p)$ instead of $\rho A$.

- At $p=p_{\rm old}=0.1$ and $A=1$, the intended coefficient is $+1$.
- The erroneous coefficient is $1+\log(0.1)\approx-1.30$. The gradient would push against a rewarded token.
:::

:::{tip} Derivation · A capped weight versus a flat objective
:class: dropdown

1. For one token write $p=\pi_\theta(y_t\mid s_t)$, $\rho=p/p_{\rm old}$ and $g=\nabla_\theta\log p$. The unclipped PPO term has derivative $A\nabla_\theta\rho=A\rho g$.
2. CISPO differentiates only the log probability:

   $$
   \nabla_\theta\big(\operatorname{sg}[w]A\log p\big)=Awg.
   $$

   Without the stop-gradient, the product rule would add $A\log p\,\nabla_\theta w$ wherever the weight changes.
3. Inside both windows $w=\rho$ and the token gradients agree for equal advantages and reductions. Above a common cap $h$, PPO gives zero for $A>0$ and $A\rho g$ for $A<0$. CISPO gives $Ahg$ for **both** signs.
4. Below PPO's lower threshold, PPO masks negative advantages. Upper-only CISPO keeps $A\rho g$, which becomes small as $\rho\to0$.
:::

&nbsp;

(practice)=
## Practice

{span .concept-label}`What:` **Rollout yield** is the fraction of generated groups with a contrast in reward.

{span .concept-label}`Why:` A low gradient norm can hide opposite problems.

- An improving solver produces fewer useful comparisons as prompts become too easy.
- A failing solver can produce the same symptom because nothing passes.

{span .concept-label}`How:` For independent attempts with success probability $p$ at a fixed prompt and binary rewards, the all-pass and all-fail events are disjoint. With group size $G$,

$$
P(\text{mixed}\mid p,G)=1-p^G-(1-p)^G.
$$

- For $p=0.5$, the yield peaks at $87.5\%$ for four draws and about $99.2\%$ for eight.
- At $p=0.9$ or $p=0.1$, four draws produce a mixed group with probability $0.3438$. Refilling from independent groups at that yield costs $1/0.3438\approx2.91$ groups per retained group on average.
- Larger $G$ increases generation cost as well as the chance of contrast. No finite $G$ fixes $p=0$ or $p=1$.

Track generated tokens, truncations, advantage scale and clip fractions by sign. Break down low yield by symptom:

- **All fail:** inspect extraction failures and try easier related tasks.
- **All pass:** try harder prompts.
- **Identical answers on unsolved problems:** inspect [entropy](#entropy-collapse).
- **Abnormal ratios before learning starts:** compare [the two engines](#train-inference-mismatch).

:::{note} Q&A
:class: dropdown

**Can benchmark accuracy alone predict the fraction of mixed groups?**

No. Consider two prompt sets with 50% average success:

- Every prompt has $p=0.5$. Groups of four have 87.5% yield.
- Half have $p=1$ and half have $p=0$. No group mixes successes and failures.

Average the **per-prompt yields** rather than substituting the average success rate into the nonlinear formula.
:::

&nbsp;

(entropy-collapse)=
### Entropy Collapse

```{figure} ../../images/nlp-post-rl/entropy.svg
:alt: At a two-choice prefix, probabilities 50 and 50 percent give one bit of entropy. A 90 to 10 split gives 0.469 bits; a 99 to 1 split gives 0.081 bits.
:width: 100%

A 99% favorite leaves the alternative only one draw in a hundred on average. The distribution alone cannot say whether the favorite is correct.
```

{span .concept-label}`What:` Entropy collapse is a premature loss of diversity in the policy's next-token distributions.

{span .concept-label}`Why:`

- Rare alternatives receive few trials. Repeated rollouts can follow nearly identical reasoning paths.
- If all attempts get the same grade, a relative baseline supplies no task gradient to recover the alternatives.
- Low entropy after mastery can be desirable. Falling entropy alongside stalled held-out reward and repeated failures is more concerning.

{span .concept-label}`How:` For next-token probabilities $p_a=\pi_\theta(a\mid s)$ at prefix $s$, the entropy in bits is

$$
H(s)=-\sum_{a\in\mathcal V}p_a\log_2 p_a,
\qquad 0\log_2 0=0.
$$

- Track entropy at comparable prefixes and sampler settings.
- The mean probability of a token drawn from the same distribution is $\sum_a p_a^2$, a second measure of concentration.
- Neither measure alone distinguishes useful exploration from noise.

Three interventions act at different points:

- **Gradient.** [Clip-Higher](#dapo) extends the range of positive gradients for a rare token. [CISPO](#cispo) avoids a hard mask.
- **Objective.** Adding a positive multiple of entropy rewards uncertainty directly, even at positions the model has already learned.
- **Sampling.** Changing [temperature](../infer/dec.md#temperature) changes which data the policy sees.

:::{note} Q&A
:class: dropdown

**Can pass@1 improve while pass@10 falls?**

- For one prompt, the probability of at least one success in $k$ independent draws is $1-(1-p)^k$. It increases with success probability $p$.
- Across prompts, the two metrics can disagree. Suppose two equally weighted prompts move from $(0.5,0.1)$ to $(0.9,0.01)$.
- Mean pass@1 rises from $0.300$ to $0.455$. Mean pass@10 falls:

$$
\begin{aligned}
\text{Before:}\quad &1-\frac{0.5^{10}+0.9^{10}}2\approx0.825,\\
\text{After:}\quad &1-\frac{0.1^{10}+0.99^{10}}2\approx0.548.
\end{aligned}
$$

The first prompt was already almost certain to pass in ten tries. Losing the occasional solution on the second matters more. This pattern need not be caused by entropy collapse.
:::

&nbsp;

(train-inference-mismatch)=
### Train-Inference Mismatch

```{figure} ../../images/nlp-post-rl/mismatch.svg
:alt: At fixed weights, a rare sampled token has rollout probability 0.010 and training probability 0.015. Using its logged probability gives ratio 1.5. Recomputing both probabilities in training gives a misleading ratio of one.
:width: 100%

Before any optimizer step, an absolute discrepancy of 0.005 produces a 50% relative error. Recomputing the denominator with the same training kernel hides it.
```

{span .concept-label}`What:` Train-inference mismatch occurs when sampler and trainer disagree on a token's probability at the same prefix and checkpoint. {cite:p}`minimax2025minimax`

{span .concept-label}`Why:`

- Fused kernels, reduction order, low precision and discrete expert routing can change logits.
- Sampler settings can also deliberately change probabilities.
- Unlike ordinary [policy lag](#training-loop), mismatch can push rare tokens past a clipping threshold before the first update.

{span .concept-label}`How:` Replay a logged batch with weights frozen. At prefix $s_t$, compare the actual rollout probability $p_{\rm roll}$ with the trainer's probability $p_{\rm train}$ for token $y_t$:

$$
\begin{aligned}
\Delta_t&=\log\frac{p_{\rm train}(y_t\mid s_t)}{p_{\rm roll}(y_t\mid s_t)},\\
\rho_t&=e^{\Delta_t}.
\end{aligned}
$$

1. Match tokenization, masks, positions and the [sampler pipeline](../infer/dec.md#sampler-pipeline).
2. Plot paired probabilities against the identity line. Inspect tails of $|\Delta_t|$ by token probability, position and sequence length.
3. Compare pre-filter logits, then change precision or kernels one at a time.
4. Keep the sampler's recorded log probabilities for the denominator. A token ratio corrects the conditional action distribution only with sufficient support and without clipping.

Check alignment independently of the training reward curve:

- In [MiniMax-M1, Figure 3](https://arxiv.org/html/2506.13585v1#S3.F3), moving the output head to FP32 raised the Pearson correlation from 0.987 to 0.997. Even at 0.987, the plot shows whole bands of tokens far from the diagonal.
- [GSPO](#gspo) can average away opposing token errors. A systematic log-probability offset need not cancel.

:::{note} Q&A
:class: dropdown

**The first-step ratios are all exactly one. Does that rule out mismatch?**

No. Recomputing the old and current log probabilities with the same training kernel can give $0.015/0.015=1$ even though the rollout engine sampled at $0.010$. Against the actual behavior distribution the ratio is $0.015/0.010=1.5$.

**Can accurate rollout logs undo top-k filtering?**

Not if the target is the full model distribution.

- Hard [top-k](../infer/dec.md#top-k) filtering can assign zero probability to a token with positive target mass. No finite importance weight can recover that missing contribution.
- Either optimize the filtered distribution explicitly or use a sampler that covers every token the target might choose.
:::

&nbsp;

(design-space)=
### Design Space

```{figure} ../../images/nlp-post-rl/comparison.svg
:alt: For positive unit advantage and ratios 1.5 and two thirds, GRPO and DAPO retain only the second coefficient, two thirds. GSPO keeps coefficients one and one. CISPO with cap 1.2 gives 1.2 and two thirds.
:width: 100%

Same *12 EOS* response and unit advantage. Before reduction, the first token receives zero, one or 1.2 times its log-probability gradient depending on the clipping rule.
```

{span .concept-label}`What:` Four choices distinguish the updates: **baseline**, **ratio unit**, **clipping rule** and **aggregation**.

{span .concept-label}`Why:` Two algorithms can use the same grader, group and normalized rewards but train on different parts of a response. A comparison of final scores alone will not reveal why.

{span .concept-label}`How:` Hold the two token ratios at $(1.5,2/3)$, set the advantage to $1$ and omit KL. Compare the gradient multipliers **before** averaging:

- [GRPO](#grpo) and [DAPO](#dapo) give $(0,2/3)$. The first ratio exceeds both upper limits, 1.2 and 1.28.
- [GSPO](#gspo) gives $(1,1)$ because the shared ratio is $\sqrt{1.5\times 2/3}=1$.
- [CISPO](#cispo) gives $(1.2,2/3)$ with an illustrative cap of 1.2. Only the first weight hits the cap.

Reward source and reference regularization are separate choices:

- For a learned grader, track fresh preferences and drift from the reference.
- For verifiable tasks, separate **which samples enter training** from **how much each token counts**.
- A critic can learn to distinguish prefixes. A binary outcome alone cannot identify the step that broke a proof.

:::{dropdown} Table · Task-gradient choices at a glance

| Method | Advantage | Ratio and clipping | Reduction used here |
|:--|:--|:--|:--|
| [REINFORCE](#reinforce) | Reward minus prompt baseline | Fresh samples | Mean of response sums |
| [RLOO](#rloo) | Reward minus peer mean | Fresh samples | Mean of response sums |
| [PPO](#ppo) | Prefix critic and GAE | Token, directional plateau | Sampled token mean |
| [GRPO](#grpo) | Group standardized | Token, directional plateau | Mean of response means |
| [Dr. GRPO](#dr-grpo) | Group centered | Token, directional plateau | Fixed budget divisor |
| [DAPO](#dapo) | Group standardized | Token, asymmetric plateau | Total token divisor |
| [GSPO](#gspo) | Group standardized | Geometric mean, response plateau | Mean over responses |
| [CISPO](#cispo) | Group standardized | Token, detached capped weight | Total token divisor |
:::

:::{note} Q&A
:class: dropdown

**How would you test whether changing the clipping rule improved sample efficiency?**

1. Replay the same batch at a fixed checkpoint. Hold the advantage estimator, masks, reduction and reference term fixed. Compare gradient norms and directions, including contributions from rare tokens.
2. Run separate online experiments from the same initialization. Keep the prompt distribution, grader and evaluation sampler matched. A replay cannot show how the changed policy affects future samples.
3. Compare held-out performance against **generated tokens and elapsed time** as well as optimizer steps. Dynamic refilling, rollout reuse and stragglers can make equal step counts unequal budgets.
4. Check multiple seeds and the full learning curves. A faster early gain may not survive to the final checkpoint.
:::
