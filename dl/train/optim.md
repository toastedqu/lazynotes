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
# Optimization (GD)

:::{div}
:class: handbook-index

[Momentum](#momentum) · [Adaptive LR](#adaptive-lr) · [Adam](#adam-adaptive-moment-estimation) · [Large batches](#large-batch) · [Adafactor](#adafactor) · [Lion](#lion) · [Preconditioning](#preconditioned) · [Muon](#muon) · [SAM](#sam) · [Schedule-Free](#schedule-free)
:::

```{figure} ../../images/dl-optim/gd.svg
:alt: On a quadratic loss curve, the slope at weight 4 is 4. A step of minus 2 moves the weight to 2 and reduces the loss from 8 to 2.
:width: 100%

Halving the weight quarters the loss on this quadratic.
```

{span .concept-label}`What:` **Gradient descent** (GD) adjusts weights in the direction opposite the loss gradient.

{span .concept-label}`Why:` Neural networks rarely have a closed-form optimum.

- Backpropagation computes the local slope for every weight in one reverse pass.
- Plain GD needs only the weights and their gradient. A dense [second-order method](../../ml/optim.md#second-order) would also need a matrix with one row and column per weight.

{span .concept-label}`How:` At step $t$, start from weights $w_{t-1}$.

1. Average the losses $\ell_i$ of examples in batch $B_t$:

   $$
   \mathcal L_{B_t}(w)=\frac{1}{|B_t|}\sum_{i\in B_t}\ell_i(w).
   $$

2. Compute $g_t=\nabla\mathcal L_{B_t}(w_{t-1})$.
3. Subtract the gradient scaled by the learning rate $\eta_t>0$:

   $$
   w_t=w_{t-1}-\eta_t g_t.
   $$

   A positive slope lowers that weight; a negative slope raises it.

For $\mathcal L(w)=w^2/2$, the slope at $w=4$ is $4$.

- At $\eta=0.5$, the weight becomes $4-0.5(4)=2$. The loss falls from $8$ to $2$.
- At $\eta=2$, the weight becomes $-4$. The loss **stays at 8**.

Two limits matter in training:

- Stochastic gradient descent (SGD) usually uses mini-batches in deep learning. Lowering one batch's loss can raise the full training loss.
- Even with the exact gradient, local descent does not imply a global optimum without further assumptions such as [convexity](../../ml/optim.md#convexity).

:::{dropdown} Table · Which loss supplies the gradient?

| Update | Examples per step | Trade-off |
|:--|:--|:--|
| Stochastic GD (SGD) | One sampled example | Cheap, noisy direction |
| Mini-batch SGD | A subset | Parallel work with less sampling noise |
| Full-batch GD | Entire training set | Exact training gradient, one step per pass |
:::

:::{note} Q&A
:class: dropdown

**When does accumulating gradients reproduce a larger batch?**

- Compute all micro-batch gradients at the same weights and take **one** optimizer step. Weight each mean gradient by its share of the full loss denominator.
- For a mean over tokens, batches with 100 and 300 valid tokens get weights $1/4$ and $3/4$, not $1/2$ each.
- Batch-dependent operations such as BatchNorm can still change the gradients. Clipping each micro-batch separately also differs from clipping the combined gradient.

**When do the weights oscillate even with an exact gradient?**

For $\mathcal L(w)=aw^2/2$ with $a>0$, each step multiplies $w$ by $1-\eta a$.

- For $1<\eta a<2$, the sign flips but the magnitude shrinks.
- At $\eta a=2$ the loss is constant. Above 2 it grows from any nonzero start.
:::

:::{tip} Derivation · Why subtract the gradient?
:class: dropdown

1. At weights $w$ with gradient $g=\nabla\mathcal L(w)$, the first-order change for displacement $d$ is $g^\top d$.
2. Among steps with $\|d\|_2\le r$, Cauchy–Schwarz gives $g^\top d\ge-r\|g\|_2$. For $g\ne0$, equality holds at $d=-rg/\|g\|_2$.
3. Set $r=\eta\|g\|_2$. For differentiable loss,

   $$
   \mathcal L(w-\eta g)-\mathcal L(w)
   =-\eta\|g\|_2^2+o(\eta).
   $$

   The leading term is negative for nonzero $g$. This guarantees descent for a sufficiently small positive rate, not for an arbitrary one.
:::

&nbsp;

(momentum)=
## Momentum

```{figure} ../../images/dl-optim/momentum.svg
:alt: Retaining half the velocity, four gradients of 2 build velocity 3.75, while alternating 2 and minus 2 ends at minus 1.25.
:width: 100%

Every gradient has magnitude 2. The velocity reveals which coordinate keeps pointing the same way.
```

{span .concept-label}`What:` Momentum carries part of the **previous direction** into each update.

{span .concept-label}`Why:` In a narrow valley, the gradient behaves differently along two directions:

- Along the floor, successive gradients point downhill and reinforce each other.
- Across the steep sides, the gradient can alternate in sign. The reversals partly cancel.

{span .concept-label}`How:` Start with velocity $v_0=0$. Retain a fraction $0\le\beta<1$ of the previous velocity, add gradient $g_t$, then take a step at rate $\eta_t$:

$$
v_t=\beta v_{t-1}+g_t,\qquad
w_t=w_{t-1}-\eta_t v_t.
$$

With $\beta=0.5$:

- Four gradients of $2$ give velocities $2,3,3.5,3.75$. For constant $g$, $v_t=g(1-\beta^t)/(1-\beta)$ approaches $g/(1-\beta)$.
- Alternating $2,-2,2,-2$ gives $2,-1,1.5,-1.25$.

After a reversal, old gradients can still carry the weights past a minimum. [NAG](#nag-nesterov-accelerated-gradient) checks the slope ahead.

:::{dropdown} Table · Three velocity conventions

| Convention | Buffer update | Amount subtracted |
|:--|:--|:--|
| Accumulation | $v_t=\beta v_{t-1}+g_t$ | $\eta_t v_t$ |
| Exponential moving average (EMA) | $m_t=\beta m_{t-1}+(1-\beta)g_t$ | $\eta_t m_t$ |
| Rate inside velocity | $u_t=\beta u_{t-1}+\eta_t g_t$ | $u_t$ |

With zero initialization and fixed $\beta$, $m_t=(1-\beta)v_t$. Moving a constant learning rate inside the velocity gives $u_t=\eta v_t$.
:::

:::{note} Q&A
:class: dropdown

**Why did switching momentum implementations shrink each step tenfold?**

Compare the buffers before tuning the rate.

- With $\beta=0.9$, an exponential moving average adds $0.1g_t$ where accumulation adds $g_t$.
- For the same gradient history and zero initialization, the average is one tenth as large. Matching the accumulated step requires a tenfold larger rate for the average.

**Does a tenfold learning-rate drop immediately shrink all momentum by ten?**

- With the rate **outside** the buffer, the new rate multiplies all of $v_t$.
- With the rate **inside**, only the new gradient gets the smaller rate. Past gradients retain their old rates until they decay.
:::

&nbsp;

(nag-nesterov-accelerated-gradient)=
### NAG (Nesterov Accelerated Gradient)

```{figure} ../../images/dl-optim/nag.svg
:alt: From 1 the inherited motion reaches minus 0.5. Momentum uses the original positive slope and ends at minus 1. Nesterov uses the negative slope there and returns to minus 0.25.
:width: 100%

The inherited motion crosses zero. Only the look-ahead gradient points back toward the minimum.
```

{span .concept-label}`What:` Nesterov momentum measures the slope **where momentum alone would land**.

{span .concept-label}`Why:` After momentum crosses a valley, the original slope can push farther up the opposite side. The new slope can brake that motion.

{span .concept-label}`How:` Let $v_{t-1}$ be the [accumulated velocity](#momentum), $\beta$ its retention and $\eta$ the learning rate.

1. Look ahead to $y_t=w_{t-1}-\eta\beta v_{t-1}$. The rate converts velocity from gradient units to weight units.
2. Compute $g_t=\nabla\mathcal L(y_t)$ and update $v_t=\beta v_{t-1}+g_t$.
3. Apply the total motion once:

   $$
   w_t=w_{t-1}-\eta v_t=y_t-\eta g_t.
   $$

For $\mathcal L(w)=w^2/2$, take $w_{t-1}=1$, $v_{t-1}=6$ and $\eta=\beta=0.5$. Both methods inherit a displacement of $-1.5$.

- **Momentum** uses the slope at $1$. The extra step is $-0.5(1)$, so the weight lands at $-1$.
- **NAG** uses the slope at $-0.5$. The extra step is $-0.5(-0.5)$, so the weight lands at $-0.25$.

NAG still overshoots, but by a quarter as much.

:::{tip} Derivation · One gradient evaluation without shifting weights twice
:class: dropdown

1. Store the look-ahead point $y_t$ as the training weights. For constant $\eta,\beta$, the next one is $y_{t+1}=w_t-\eta\beta v_t$.
2. Substitute $w_t=y_t-\eta g_t$:

   $$
   y_{t+1}=y_t-\eta(g_t+\beta v_t).
   $$

3. The gradient at the stored point and the **updated** velocity suffice. This change of variables motivates [Nadam](#nadam).
:::

&nbsp;

(adaptive-lr)=
## Adaptive LR

```{figure} ../../images/dl-optim/adaptive.svg
:alt: Coordinate A receives gradients 8, minus 2, minus 2, minus 2. B receives zero three times and then minus 2. Their final gradients match.
:width: 100%

At step 4 the two slopes agree. Only A has a history of large gradients.
```

{span .concept-label}`What:` An adaptive learning rate scales each coordinate by its **own gradient history**.

{span .concept-label}`Why:` At step 4, a shared rate gives A and B equal steps. Their histories suggest different scales:

- A saw $8,-2,-2,-2$. A large step may be risky on this repeatedly active coordinate.
- B saw $0,0,0,-2$. A small rate tuned for A can waste a rare chance to update B.

{span .concept-label}`How:` For coordinate $i$, let $s_{t,i}$ summarize squared gradients. A common rule with global rate $\eta$ and small stabilizer $\epsilon>0$ is

$$
w_{t,i}=w_{t-1,i}-\frac{\eta}{\sqrt{s_{t,i}+\epsilon}}\,g_{t,i}.
$$

Squaring prevents opposite signs from canceling. Taking the square root returns the scale to gradient units.

- [Adagrad](#adagrad-adaptive-gradient) keeps every square in the sum.
- [RMSprop](#rmsprop-root-mean-square-propagation) gives older squares progressively less weight.

The examples omit a negligible stabilizer wherever the denominator is nonzero.

:::{note} Q&A
:class: dropdown

**Does multiplying the loss by 100 multiply the adaptive step by 100?**

- If every gradient in the history scales by 100, a sum or moving average of squares scales by $10^4$. Its square root cancels the factor of 100 when $\epsilon$ is negligible.
- Changing the scale **mid-run** leaves the old statistics untouched. The cancellation no longer holds until the history adapts, and clipping can change which gradients reach the optimizer.
:::

&nbsp;

(adagrad-adaptive-gradient)=
### Adagrad (Adaptive Gradient)

```{figure} ../../images/dl-optim/adagrad.svg
:alt: The squared gradients 64, 4, 4 and 4 accumulate to 64, 68, 72 and 76. The first 64 stays in every total.
:width: 100%

The first gradient still contributes 64 of the 76 units in the final sum.
```

{span .concept-label}`What:` Diagonal Adagrad divides each gradient coordinate by the root of its **cumulative sum of squares**.

{span .concept-label}`Why:` Zero gradients leave the scale unchanged. Rare features keep a larger effective rate while active coordinates accumulate history.

{span .concept-label}`How:` Start at $s_0=0$. For gradient $g_t$, learning rate $\eta$ and stabilizer $\epsilon>0$, all operations below are elementwise:

$$
s_t=s_{t-1}+g_t^2,\qquad
w_t=w_{t-1}-\eta\frac{g_t}{\sqrt{s_t+\epsilon}}.
$$

At step 4, [A and B](#adaptive-lr) both have gradient $-2$:

- **A** has accumulated 76 in squared gradients. It moves by $2\eta/\sqrt{76}\approx0.229\eta$.
- **B** has accumulated only 4. It moves by $2\eta/\sqrt4=\eta$.

At fixed $\eta$ the effective rate cannot increase. A constant nonzero gradient gives steps of magnitude about $\eta/\sqrt t$, which can eventually stall learning.

&nbsp;

(rmsprop-root-mean-square-propagation)=
### RMSprop (Root Mean Square Propagation)

```{figure} ../../images/dl-optim/rmsprop.svg
:alt: The moving mean of squared gradients falls from 32 to 18, 11 and 7.5. The first gradient's contribution halves from 32 to 16 to 8 to 4.
:width: 100%

With the same gradients as Adagrad, the denominator shrinks as the first spike recedes.
```

{span .concept-label}`What:` RMSprop normalizes each gradient coordinate by its recent **root mean square** (RMS).

{span .concept-label}`Why:` An early spike can permanently reduce [Adagrad's](#adagrad-adaptive-gradient) rate. RMSprop lets the rate recover if the typical gradient becomes smaller.

{span .concept-label}`How:` For gradient $g_t$, decay $0\le\beta<1$, rate $\eta$ and stabilizer $\epsilon>0$, start at $s_0=0$ and compute elementwise

$$
\begin{aligned}
s_t&=\beta s_{t-1}+(1-\beta)g_t^2,\\
w_t&=w_{t-1}-\eta\frac{g_t}{\sqrt{s_t+\epsilon}}.
\end{aligned}
$$

At step 4 with $\beta=0.5$, both [coordinates](#adaptive-lr) have gradient $-2$.

- A's first square contributes $0.5^4(8^2)=4$. The later squares add $3.5$, giving a step of $+2\eta/\sqrt{7.5}\approx+0.730\eta$.
- B's first nonzero square enters with weight $0.5$. Its step is $+2\eta/\sqrt2\approx+1.414\eta$.

:::{dropdown} Table · Step 4 for the same two coordinates

| Method | A: $8,-2,-2,-2$ | B: $0,0,0,-2$ |
|:--|--:|--:|
| Plain SGD | $+2\eta$ | $+2\eta$ |
| Adagrad | $+0.229\eta$ | $+\eta$ |
| RMSprop, $\beta=0.5$ | $+0.730\eta$ | $+1.414\eta$ |
:::

:::{note} Q&A
:class: dropdown

**Why might a rarely used embedding jump when it becomes active again?**

If the optimizer records a zero gradient on each inactive step, $k$ such steps multiply its second moment by $\beta^k$.

- After a long gap the next gradient nearly determines the denominator. Its normalized step can approach $\eta/\sqrt{1-\beta}$, or $10\eta$ at $\beta=0.99$.
- An implementation that skips untouched rows may leave their statistics unchanged. Check whether the optimizer processes a zero gradient or skips the row entirely.
:::

&nbsp;

(adadelta)=
### Adadelta

{span .concept-label}`What:` Adadelta sets the step scale from the RMS of **past parameter changes**.

{span .concept-label}`Why:` [RMSprop](#rmsprop-root-mean-square-propagation) divides by gradient RMS, leaving a dimensionless direction. Multiplying by update RMS restores parameter units without a separate global learning rate.

{span .concept-label}`How:` Start both moving averages at zero. Use decay $\beta$ and stabilizer $\epsilon>0$.

1. Incorporate the gradient $g_t$ into the average of squares: $s_t=\beta s_{t-1}+(1-\beta)g_t^2$.
2. Use the **previous** average of squared changes $a_{t-1}$ to scale the new step:

   $$
   \Delta w_t=-\frac{\sqrt{a_{t-1}+\epsilon}}{\sqrt{s_t+\epsilon}}\,g_t.
   $$

   The stabilizer seeds the first move. Without it, a zero numerator would keep the updates zero.

3. Record $a_t=\beta a_{t-1}+(1-\beta)(\Delta w_t)^2$ and apply $w_t=w_{t-1}+\Delta w_t$.

For [A](#adaptive-lr), take $\beta=0.5$ and an illustrative $\epsilon=0.01$.

- At step 4, $g_4=-2$ and $s_4=7.5$. The normalized gradient is $-2/\sqrt{7.51}\approx-0.73$.
- With $a_3\approx0.00674$, the weight increases by $2\sqrt{0.01674/7.51}\approx0.094$.

&nbsp;

(adam-adaptive-moment-estimation)=
## Adam (Adaptive Moment Estimation)

```{figure} ../../images/dl-optim/adam.svg
:alt: For gradients 8, minus 2, minus 2, minus 2, Adam's weight changes per unit learning rate are minus 1, minus 0.272, plus 0.161 and plus 0.471.
:width: 100%

The slope reverses at step 2. Adam's direction reverses one step later.
```

{span .concept-label}`What:` Adam divides a moving mean gradient by a moving RMS gradient, correcting both for zero initialization. {cite:p}`kingma2015adam`

{span .concept-label}`Why:` Gradient direction and magnitude convey different information.

- As in [momentum](#momentum), alternating signs can cancel in the numerator while consistent directions reinforce each other.
- As in [RMSprop](#rmsprop-root-mean-square-propagation), the denominator adjusts to the gradient scale. A small but consistent gradient can still produce a substantial step.

{span .concept-label}`How:` Start with $m_0=s_0=0$. Common decay settings are $(\beta_1,\beta_2)=(0.9,0.999)$.

1. Update both moments of the batch gradient $g_t$ coordinatewise:

   $$
   \begin{aligned}
   m_t&=\beta_1m_{t-1}+(1-\beta_1)g_t,\\
   s_t&=\beta_2s_{t-1}+(1-\beta_2)g_t^2.
   \end{aligned}
   $$

   The raw second moment estimates $\mathbb E[g^2]$, **not** the variance $\mathbb E[g^2]-\mathbb E[g]^2$.

2. Correct each average for its missing initial weight:

   $$
   \hat m_t=\frac{m_t}{1-\beta_1^t},\qquad
   \hat s_t=\frac{s_t}{1-\beta_2^t}.
   $$

3. Form the direction $d_t$ with stabilizer $\epsilon>0$ and apply the learning rate $\eta_t$:

   $$
   d_t=\frac{\hat m_t}{\sqrt{\hat s_t}+\epsilon},
   \qquad w_t=w_{t-1}-\eta_t d_t.
   $$

For [A's gradients](#adaptive-lr), set both decays to $0.5$ to expose the short history.

- After $8,-2$, the raw moments are $m_2=1$ and $s_2=18$.
- The corrected values are $\hat m_2=4/3$ and $\hat s_2=24$.
- With negligible $\epsilon$, the weight falls by $0.272\eta_2$ even though the current slope is negative.

The [original Transformer](../../nlp/transformer.md#lr-schedule) used $(0.9,0.98)$. The decays control **which gradients Adam remembers**. Warmup changes **how far the weights move** along that direction.

:::{note} Q&A
:class: dropdown

**Why can a resumed run spike if the model weights and learning rate are unchanged?**

Check that the checkpoint restored both moments and their step counter together.

- Resetting all three makes the next nonzero gradient produce an almost pure sign step. The history that suppressed noisy coordinates is gone.
- Resetting only the moments while retaining a large step count makes the correction factors nearly 1. With the usual decays the next step can approach $3.16\eta_t$ per active coordinate.

**How much history does the second moment retain after 100 updates?**

A past contribution retains a fraction $\beta_2^{100}$ of its original weight. That is about 90.5% at $0.999$ but only 13.3% at $0.98$. The shorter memory reacts faster to a scale change but is more sensitive to batch noise.
:::

:::{tip} Derivation · What bias correction removes
:class: dropdown

1. Unroll a zero-initialized average $a_t=\beta a_{t-1}+(1-\beta)x_t$:

   $$
   a_t=(1-\beta)\sum_{i=1}^t\beta^{t-i}x_i.
   $$

2. Its weights sum to $(1-\beta)\sum_{j=0}^{t-1}\beta^j=1-\beta^t$. If all $\mathbb E[x_i]=\mu$, then $\mathbb E[a_t]=(1-\beta^t)\mu$.
3. Divide by that sum for $x_i=g_i$ and separately for $x_i=g_i^2$. At $t=1$ the corrected values are $g_1$ and $g_1^2$. Without correction, ignoring $\epsilon$, the first step magnitude for nonzero $g_1$ is

   $$
   \eta_1\frac{1-\beta_1}{\sqrt{1-\beta_2}}
   \approx 3.16\eta_1
   $$

   at the common defaults. With correction it is $\eta_1$. Removing initialization bias does not remove lag under changing gradients or make the ratio an unbiased estimator.
:::

&nbsp;

(adamw)=
### AdamW

```{figure} ../../images/dl-optim/adamw.svg
:alt: With zero data gradient, coupled L2 removes 0.1 from both 1 and 4 on Adam's first step. AdamW removes 0.01 from 1 and 0.04 from 4.
:width: 100%

AdamW shrinks both weights by 1%. Coupled L2 removes the same absolute amount in this first step.
```

{span .concept-label}`What:` AdamW applies [weight decay](reg.md#weight-decay) **outside Adam's moment estimates**. {cite:p}`loshchilov2019decoupled`

{span .concept-label}`Why:` An L2 penalty $\lambda\|w\|_2^2/2$ adds $\lambda w$ to the gradient.

- **Plain SGD** shrinks every weight by the same fraction $\eta_t\lambda$.
- **Adam** feeds the term into both moment buffers, so the shrinkage depends on gradient history.

{span .concept-label}`How:` Compute [Adam's direction](#adam-adaptive-moment-estimation) $d_t$ from the data gradient alone. In [PyTorch's convention](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/optim/adamw.py#L67-L90), with learning rate $\eta_t$ and decay coefficient $\lambda$,

$$
w_t=(1-\eta_t\lambda)w_{t-1}-\eta_t d_t.
$$

On a first step with zero data gradient, take $w_0=(1,4)$ and $\eta_1=\lambda=0.1$.

- AdamW gives $(0.99,3.96)$. Both weights shrink by 1%.
- Coupled Adam sees $(0.1,0.4)$ and divides by essentially those same magnitudes, giving $(0.9,3.9)$.
- Setting $\lambda=0$ recovers Adam.

:::{note} Q&A
:class: dropdown

**Can I copy the paper's decay coefficient directly into PyTorch?**

No. Algorithm 2 separates the base rate $\alpha$ from the schedule multiplier $s_t$. The paper subtracts

$$
s_t(\alpha d_t+\lambda_{\rm paper}w_{t-1}).
$$

- Matching terms gives $\eta_t=s_t\alpha$ and $\lambda_{\rm paper}=\alpha\lambda_{\rm PyTorch}$.
- At base rate $0.1$, a PyTorch coefficient of $0.1$ corresponds to $0.01$ in the paper. {cite:p}`loshchilov2019decoupled`

**Does doubling the batch size change total decay over an epoch?**

Isolate decay by setting $d_t=0$. Over $T$ updates, the retained fraction is $\prod_{t=1}^T(1-\eta_t\lambda)$.

- At fixed rate, half as many updates give the square root of the original retained fraction.
- For small $\eta_t\lambda$ the product is approximately $\exp(-\lambda\sum_t\eta_t)$. Matching the sum of rates approximately matches cumulative shrinkage, not the full training trajectory.
:::

&nbsp;

(nadam)=
### Nadam

```{figure} ../../images/dl-optim/nadam.svg
:alt: At step two, Adam combines positive 2.667 with negative 1.333. Nadam instead combines positive 0.571 with negative 1.333, reversing the sign.
:width: 100%

Both rules add $-1.333$ from the current gradient. Nadam's smaller momentum term lets this contribution reverse the sign.
```

{span .concept-label}`What:` Nadam uses [Nesterov momentum](#nag-nesterov-accelerated-gradient) in Adam's numerator. {cite:p}`dozat2016incorporating`

{span .concept-label}`Why:` After a reversal, [Adam](#adam-adaptive-moment-estimation) can keep moving in the old direction. Nadam gives the new gradient more influence without another backward pass or buffer.

{span .concept-label}`How:` Keep Adam's moving gradient $m_t$ and corrected second moment $\hat s_t$.

1. Combine the **updated** momentum with gradient $g_t$. For constant momentum decay $\beta_1$,

   $$
   \bar m_t=\frac{\beta_1m_t}{1-\beta_1^{t+1}}
          +\frac{(1-\beta_1)g_t}{1-\beta_1^t}.
   $$

2. Apply the usual rate $\eta_t$ and stabilizer $\epsilon$:

   $$
   w_t=w_{t-1}-\eta_t\frac{\bar m_t}{\sqrt{\hat s_t}+\epsilon}.
   $$

For gradients $8,-2$ and both decays $0.5$, $m_1=4$ and $m_2=1$. Both methods divide by $\sqrt{24}$, but their numerators have opposite signs:

- **Adam:** $8/3-4/3=4/3$. The weight **falls** by about $0.272\eta_2$.
- **Nadam:** $4/7-4/3=-16/21$. The weight **rises** by about $0.156\eta_2$.

:::{tip} Derivation · Why the two correction factors differ
:class: dropdown

1. Split Adam's corrected momentum into inherited and fresh terms:

   $$
   \hat m_t=\frac{\beta_1m_{t-1}}{1-\beta_1^t}
   +\frac{(1-\beta_1)g_t}{1-\beta_1^t}.
   $$

2. The reindexed Nesterov update uses the momentum that would be inherited **next**. That term in $\hat m_{t+1}$ is $\beta_1m_t/(1-\beta_1^{t+1})$.
3. Substitute only that term. The explicit $g_t$ term still belongs to step $t$. A scheduled momentum version uses products of the successive coefficients in place of powers. Warming momentum is a variant, not a prerequisite.
:::

&nbsp;

(amsgrad)=
### AMSGrad

```{figure} ../../images/dl-optim/amsgrad.svg
:alt: After a gradient spike, the raw second moment declines from 32 to 18, 11 and 7.5 while its running maximum stays at 32.
:width: 100%

Adam's raw scale falls after the spike. AMSGrad retains the largest moving mean seen so far.
```

{span .concept-label}`What:` AMSGrad keeps a **running maximum of Adam's second moment** for each coordinate. {cite:p}`reddi2018on`

{span .concept-label}`Why:` When rare, large gradients fade from the moving average, later small gradients receive larger effective rates. In some convex online problems these small steps repeatedly undo the useful large-gradient step.

{span .concept-label}`How:` Let $m_t$ and $s_t$ be [Adam's](#adam-adaptive-moment-estimation) raw first and second moments. In the uncorrected form, with $h_0=0$ and optional stabilizer $\epsilon$,

$$
h_t=\max(h_{t-1},s_t),\qquad
w_t=w_{t-1}-\eta_t\frac{m_t}{\sqrt{h_t}+\epsilon}.
$$

- For the sequence $8,-2,-2,-2$ with second-moment decay $0.5$, $s_t$ drops from $32$ to $7.5$ but $h_t$ stays at $32$.
- With nonincreasing $\eta_t$, the **multiplier** on $m_t$ cannot increase. The step itself can grow if $m_t$ grows.
- Unlike [Adagrad](#adagrad-adaptive-gradient), a long run of equal squares does not make the denominator grow without bound.
- The maximum costs one extra value per parameter. One early outlier can cap a coordinate's rate indefinitely.

:::{note} Q&A
:class: dropdown

**Does the effective rate stay nonincreasing after bias correction?**

Not necessarily. PyTorch's AMSGrad option takes the maximum of **raw** $s_t$ before correcting it. If $g_1\ne0$ and $g_2=0$, $h_2=h_1$, but for second-moment decay $\beta_2>0$,

$$
\sqrt{\frac{h_2}{1-\beta_2^2}}
=\frac{1}{\sqrt{1+\beta_2}}\sqrt{\frac{h_1}{1-\beta_2}}.
$$

The denominator shrinks. Taking the maximum **after** correcting the moments would prevent that decrease.

**Does the convex regret bound guarantee that a neural network trained with AMSGrad converges?**

No. The analysis assumes an online convex problem.

- It requires bounded gradients, projection onto a bounded domain, conditions on momentum and a suitable rate such as $\eta/\sqrt t$.
- A later paper corrected a gap in the argument under additional conditions. {cite:p}`reddi2018on,tran2019on`
:::

:::{tip} Derivation · How smaller gradients can win on a convex problem
:class: dropdown

1. On $w\in[-1,1]$, repeat the three linear losses $4w,-w,-w$. Their sum is $2w$, minimized at $-1$.
2. Use uncorrected Adam with $\beta_1=0$, $\beta_2=1/17$, zero initial moments and $\epsilon=0$. The first three second moments are

   $$
   \begin{aligned}
   s_1&=256/17,\\
   s_2&=(s_1+16)/17,\\
   s_3&=(s_2+16)/17.
   \end{aligned}
   $$

3. At a common small rate $\eta$, before projection the three changes in units of $\eta$ are approximately $-1.031,+0.740,+0.977$. The net movement is **positive**, opposite the minimizing direction. A constant rate here isolates the effect; this first cycle alone is not a convergence proof.
4. With the running maximum, all three divisors equal $\sqrt{s_1}$. The net change is $-2\eta/\sqrt{s_1}$. In general the change in inverse effective rate,

   $$
   \Gamma_t=\frac{\sqrt{h_t}}{\eta_t}
   -\frac{\sqrt{h_{t-1}}}{\eta_{t-1}},
   $$

   is nonnegative coordinatewise under a nonincreasing schedule. This need not hold for Adam.
:::

&nbsp;

(adamax)=
### AdaMax

```{figure} ../../images/dl-optim/adamax.svg
:alt: Gradient magnitudes 8, 2, 2 and 2 produce decayed maximum scales 8, 4, 2 and 2 with retention 0.5.
:width: 100%

The old peak dominates step 2, ties the current magnitude at step 3 and loses at step 4.
```

{span .concept-label}`What:` AdaMax divides Adam's mean gradient by a **decaying maximum of absolute gradients**. {cite:p}`kingma2015adam`

{span .concept-label}`Why:` The infinity-norm limit of a power average needs only a maximum to update the scale. Unlike [AMSGrad](#amsgrad), it eventually forgets a spike.

{span .concept-label}`How:` Let $\hat m_t$ be [Adam's](#adam-adaptive-moment-estimation) corrected mean gradient. From $u_0=0$, with peak retention $\beta_2$ and rate $\eta_t$, compute per coordinate

$$
u_t=\max(\beta_2 u_{t-1},|g_t|),\qquad
w_t=w_{t-1}-\eta_t\frac{\hat m_t}{u_t}.
$$

- With $\beta_2=0.5$, the magnitudes $8,2,2,2$ give scales $8,4,2,2$.
- At $\beta_2=0.999$, a tenfold outlier takes roughly $\log(0.1)/\log(0.999)\approx2301$ steps to decay to the usual magnitude.
- The first scale is already $|g_1|$ and needs no bias correction. Skip a zero-over-zero update or stabilize the divisor.
- With both decays zero, a nonzero coordinate takes a sign step, as in the memoryless limit of [Lion](#lion).

:::{tip} Derivation · Why a power average becomes a maximum
:class: dropdown

1. Reparameterize the decay as $\beta_2^p$ for exponent $p\ge1$ and $0<\beta_2<1$. Unrolling from zero gives the scale

   $$
   u_t^{(p)}=(1-\beta_2^p)^{1/p}
   \left(\sum_{i=1}^t(\beta_2^{t-i}|g_i|)^p\right)^{1/p}.
   $$

2. Let $M$ be the largest $\beta_2^{t-i}|g_i|$. The norm in parentheses after taking the root lies between $M$ and $t^{1/p}M$. Both bounds approach $M$, and the leading factor approaches 1.
3. Separate the current term from the older ones: $M=\max(|g_t|,\beta_2u_{t-1})$. No high powers need to be evaluated.
:::

&nbsp;

(large-batch)=
## Large-Batch

```{figure} ../../images/dl-optim/large-batch.svg
:alt: An SGD step of length 0.5 is 25 percent of a weight vector of norm 2 but only 2.5 percent of one of norm 20.
:width: 100%

One global rate gives the smaller layer a tenfold larger relative step.
```

{span .concept-label}`What:` Layerwise optimizers control **step length relative to weight length** in each parameter block.

{span .concept-label}`Why:` Larger batches mean fewer updates per pass through the data.

- Raising the rate to compensate, as in the [linear scaling rule](train.md#linear-scaling-rule), can destabilize one layer while barely moving another.
- [Warmup](schedule.md#warmup) changes the rate over time but does not equalize layers.

{span .concept-label}`How:` For a layer with weights $w$, proposed direction $d$ and rate $\eta$, plain descent gives $\Delta w=-\eta d$. Compare the relative step to the **trust ratio** that cancels the mismatch:

$$
\frac{\|\Delta w\|_2}{\|w\|_2}
=\eta\frac{\|d\|_2}{\|w\|_2},
\qquad r=\frac{\|w\|_2}{\|d\|_2}.
$$

Take two layers of norms $2$ and $20$, both with gradient $(3,4)$ and rate $\eta=0.1$.

- Plain SGD gives both steps length $0.5$, or $25\%$ and $2.5\%$ of the respective weight norms.
- Multiplying by $r$ gives equal relative lengths of $10\%$. [LARS](#lars) scales a gradient contribution before momentum; [LAMB](#lamb) scales the Adam direction.
- A zero direction needs no step. A zero weight norm needs a fallback if the layer is to move.

:::{note} Q&A
:class: dropdown

**Does a 10% relative step shrink the weight norm by 10%?**

Only if the step points directly toward zero. The angle matters:

- For $w=(10,0)$ and $\Delta w=(-1,0)$, the norm falls to 9.
- For the equally long $\Delta w=(0,1)$, the norm rises to $\sqrt{101}\approx10.05$.

When debugging norm growth, track both the relative step length and the projection of the step onto the weights.
:::

&nbsp;

(lars)=
### LARS

```{figure} ../../images/dl-optim/lars.svg
:alt: With layer norms 2 and 20, learning rate 0.1 and trust coefficient 0.1, LARS gives step lengths 0.02 and 0.2, both 1 percent.
:width: 100%

Without momentum or decay, each layer moves 1% of its own length even though the raw gradients match.
```

{span .concept-label}`What:` **Layer-wise Adaptive Rate Scaling** (LARS) rescales each layer's gradient before SGD momentum. {cite:p}`you2017large`

{span .concept-label}`Why:` A global rate can produce very different relative steps. After one iteration of AlexNet-BN training, the authors measured weight-to-gradient norm ratios of:

- $5.76$ for the convolutional weights in **conv1**.
- $1{,}345$ for the fully connected weights in **fc6**.

{span .concept-label}`How:` For one layer let $w=w_{t-1}$, $g_t$ be its gradient and $\|\cdot\|$ the Euclidean norm over its parameters.

1. Compute a local multiplier with trust coefficient $\kappa$ and decay $\lambda$:

   $$
   r_t=\kappa\frac{\|w\|}{\|g_t\|+\lambda\|w\|}.
   $$

2. Apply global rate $\eta_t$ and momentum $\beta$, starting at $v_0=0$:

   $$
   \begin{aligned}
   v_t&=\beta v_{t-1}+\eta_t r_t(g_t+\lambda w),\\
   w_t&=w-v_t.
   \end{aligned}
   $$

For the [two layers](#large-batch), set $\eta_t=\kappa=0.1$, $\lambda=\beta=0$ and $\|g_t\|=5$.

- At weight norm $2$, the multiplier is $0.04$ and the step length is $0.02$.
- At weight norm $20$, the multiplier is $0.4$ and the step length is $0.2$.

LARS is used in large-batch vision training, including [SimCLR](../repr/ssl.md#simclr). Biases and normalization gains are often excluded from scaling and decay.

:::{note} Q&A
:class: dropdown

**A layer moved farther than its trust coefficient suggests. Is the implementation wrong?**

Not necessarily. Since $\|g_t+\lambda w\|\le\|g_t\|+\lambda\|w\|$, the **new contribution** is at most $\eta_t\kappa\|w\|$. The inherited velocity is outside that bound.

For example, if the new contribution has length $0.02$ and the retained velocity has length $0.03$ in the same direction, the step length is $0.05$.
:::

&nbsp;

(lamb)=
### LAMB

{span .concept-label}`What:` **Layer-wise Adaptive Moments optimizer for Batch training** (LAMB) combines Adam's per-coordinate scaling with a trust ratio per layer. {cite:p}`you2020large`

{span .concept-label}`Why:` Scaling the raw gradient cannot control step length after Adam rescales each coordinate differently. LAMB normalizes the direction the layer will actually use.

{span .concept-label}`How:` For one layer with weights $w=w_{t-1}$:

1. Use [Adam's corrected moments](#adam-adaptive-moment-estimation) $\hat m_t,\hat s_t$ and stabilizer $\epsilon$. Add decay $\lambda w$ **before** taking the norm:

   $$
   d_t=\frac{\hat m_t}{\sqrt{\hat s_t}+\epsilon}+\lambda w.
   $$

2. Normalize nonzero $d_t$ and set the step length with rate $\eta_t$ and scaling function $\phi$, which can clip the weight norm or leave it unchanged:

   $$
   w_t=w-\eta_t\frac{\phi(\|w\|_2)}{\|d_t\|_2}d_t.
   $$

   Unlike [AdamW](#adamw), the trust ratio rescales the decay term too.

For the [two layers](#large-batch) with gradient $(3,4)$, take the first step with no decay, $\phi(z)=z$ and $\eta_t=0.1$.

- Adam gives approximately $(1,1)$, so LAMB moves along $-(1,1)/\sqrt2$. [LARS](#lars) moves along $-(3,4)/5$.
- LAMB's step lengths are $0.2$ and $2$, both 10% of the weight norms. The tenfold difference from LARS comes from $\kappa=0.1$ there, **not** from Adam.

The authors pretrained BERT in 76 minutes with batches up to 64K. Their batch-scaling experiments combined a rate proportional to the square root of batch size with linear warmup.

:::{note} Q&A
:class: dropdown

**Can a smaller decay coefficient leave the step unchanged?**

Yes. If the Adam direction vanishes and $\lambda>0$, the whole proposal is $\lambda w$. Normalization cancels $\lambda$. With $\phi(z)=z$ and nonzero $w$, the step is $-\eta_t w$ regardless of the positive decay coefficient.

**When does LAMB reduce to layerwise sign descent?**

Set both Adam decays and weight decay to zero and neglect $\epsilon$ for nonzero entries.

- Each active coordinate contributes its sign. With $k$ active entries the direction norm is $\sqrt{k}$.
- Each such coordinate moves by $\eta_t\phi(\|w\|_2)/\sqrt{k}$ in magnitude.
:::

&nbsp;

(adafactor)=
## Adafactor

```{figure} ../../images/dl-optim/adafactor.svg
:alt: Rows 8, 1, 3 and 2, 7, 3 both sum to 12. Reconstructing from column totals 10, 8 and 6 gives two identical rows 5, 4, 3.
:width: 100%

All five margins survive. The peaks at 8 and 7 disappear because their locations cannot be recovered from the margins.
```

{span .concept-label}`What:` Adafactor approximates a matrix gradient's second moment using its **row and column totals**. {cite:p}`shazeer2018adafactor`

{span .concept-label}`Why:` Optimizer state can dominate memory for a large $p\times q$ weight matrix $W$.

- [Adam](#adam-adaptive-moment-estimation) stores $2pq$ values.
- Factoring the second moment and omitting momentum reduces state to $p+q$. Keeping momentum costs $pq+p+q$ but restores smoothing.
- The rank-one approximation forces every row to share the same relative distribution across columns. Vectors use unfactored second moments.

{span .concept-label}`How:` Let $G_t$ be the gradient matrix, $\mathbf1_k$ a vector of $k$ ones and $\operatorname{RMS}(A)=\sqrt{\operatorname{mean}(A^2)}$. Squares, roots and division of entries are elementwise. One recipe from the paper is:

1. **Accumulate the margins.** Use $S_t=G_t^2+\epsilon_1$ with $\epsilon_1=10^{-30}$ and decay $b_t=1-t^{-0.8}$. From zero vectors,

   $$
   \begin{aligned}
   r_t&=b_t r_{t-1}+(1-b_t)S_t\mathbf1_q,\\
   c_t&=b_t c_{t-1}+(1-b_t)S_t^\top\mathbf1_p.
   \end{aligned}
   $$

   Since $b_1=0$, the first margins have full weight. The memory lengthens over time without a separate zero-initialization correction.

2. **Reconstruct the scale.** With total $T_t=\mathbf1_p^\top r_t$, set

   $$
   \tilde S_t=\frac{r_t c_t^\top}{T_t},\qquad
   U_t=\frac{G_t}{\sqrt{\tilde S_t}}.
   $$

   In the figure $\tilde S_{11}=12(10)/24=5$ rather than $8$. A gradient at that entry is divided by $\sqrt5$ rather than $\sqrt8$.

3. **Clip the update**, not the [raw gradient](train.md#gradient-clipping). A stale denominator can make $U_t$ too large. Threshold $d=1$ caps its RMS:

   $$
   \hat U_t=\frac{U_t}{\max(1,\operatorname{RMS}(U_t)/d)}.
   $$

4. **Scale by parameter size.** With relative rate $\rho_t=\min(10^{-2},t^{-1/2})$,

   $$
   \begin{aligned}
   \alpha_t&=\rho_t\max(10^{-3},\operatorname{RMS}(W_{t-1})),\\
   W_t&=W_{t-1}-\alpha_t\hat U_t.
   \end{aligned}
   $$

   The floor lets a near-zero matrix move.

:::{note} Q&A
:class: dropdown

**Which gradient patterns can the factors miss most severely?**

A second moment concentrated on a diagonal is one example. For an $n\times n$ identity matrix, every margin is 1 and the total is $n$.

- The reconstruction assigns $1/n$ to **every** entry.
- Before clipping, a gradient on the diagonal gets a multiplier of $\sqrt n$ instead of 1.

**Can update clipping still leave a large individual entry?**

Yes. If only one entry of a $p\times q$ update is nonzero, it can reach magnitude $d\sqrt{pq}$ while the matrix RMS remains $d$. The bound applies to the matrix average, not each coordinate.
:::

:::{tip} Derivation · Why the outer product preserves the margins
:class: dropdown

1. Let $S$ be a positive second-moment matrix with row totals $r_i$ and column totals $c_j$. Fit $a_i b_j$ by minimizing generalized KL divergence:

   $$
   D=\sum_{ij}\left(S_{ij}\log\frac{S_{ij}}{a_i b_j}-S_{ij}+a_i b_j\right).
   $$

2. Rescaling $a$ and inversely rescaling $b$ leaves the product unchanged. Choose $\sum_j b_j=1$. Then $\partial D/\partial a_i=1-r_i/a_i$, so $a_i=r_i$.
3. The remaining dependence on $b$ is $-\sum_j c_j\log b_j$ plus a constant. With multiplier $\nu$ for the unit sum, $-c_j/b_j+\nu=0$. Summing gives $\nu=\sum_j c_j=T$.
4. Thus $\tilde S_{ij}=r_i c_j/T$. Both margins are exact. Summation commutes with a moving average, so the factors can be tracked without ever storing $S$.
:::

&nbsp;

(lion)=
## Lion

```{figure} ../../images/dl-optim/lion.svg
:alt: Both coordinates start with momentum 1. Gradients minus 8 and minus 12 give fast mixtures 0.1 and minus 0.3 but stored momenta 0.91 and 0.87.
:width: 100%

Coordinate B changes direction immediately, even though its stored momentum remains positive.
```

{span .concept-label}`What:` **Evolved Sign Momentum** (Lion) takes a sign step from a fast gradient mixture and stores a slower one. {cite:p}`chen2023symbolic`

{span .concept-label}`Why:` The rule emerged from a symbolic search over optimizers. Its sign operation trades magnitude information for memory:

- Lion stores one momentum value per parameter instead of AdamW's two moments.
- A weak signal and a strong one produce equal step magnitudes if both are nonzero.

{span .concept-label}`How:` Let $m_0=0$, $g_t$ be the gradient, $\eta_t$ the learning rate and $\lambda$ the [decoupled decay](#adamw). Use the **old** momentum twice, with distinct coefficients:

$$
\begin{aligned}
c_t&=\beta_1m_{t-1}+(1-\beta_1)g_t,\\
w_t&=(1-\eta_t\lambda)w_{t-1}-\eta_t\operatorname{sign}(c_t),\\
m_t&=\beta_2m_{t-1}+(1-\beta_2)g_t.
\end{aligned}
$$

For old momentum $(1,1)$ and gradient $(-8,-12)$:

- With $\beta_1=0.9$, the gradient gets 10% weight in the decision. The mixture $(0.1,-0.3)$ gives a data step $(-\eta_t,+\eta_t)$.
- With $\beta_2=0.99$, it gets 1% weight in memory. The new momentum $(0.91,0.87)$ stays positive in both coordinates.

If $k$ entries of $c_t$ are nonzero, the data step has norm $\eta_t\sqrt{k}$. The authors suggest dividing AdamW's rate by **3–10** and increasing $\lambda$ by the same factor to preserve $\eta_t\lambda$. Gains varied by task and batch size.

:::{dropdown} Table · Persistent optimizer state for one matrix

| Method | Values for $p\times q$ | What remains between steps |
|:--|--:|:--|
| SGD | $0$ | No history |
| Momentum or Lion | $pq$ | One direction buffer |
| AdamW or Nadam | $2pq$ | Two moments |
| AMSGrad | $3pq$ | Two moments and a maximum |
| Factored Adafactor | $p+q$ | Two margins, no momentum |

Counts exclude parameters, gradients, scalar counters, temporary workspaces and any higher-precision weight copy.
:::

:::{note} Q&A
:class: dropdown

**Does gradient clipping bound Lion's step norm?**

Not directly. With zero momentum, multiplying the gradient by any positive clipping factor preserves every sign. The step norm is unchanged.

With nonzero momentum, clipping can prevent a reversal. In the figure, halving the second gradient from $-12$ to $-6$ changes its mixture from $-0.3$ to $+0.3$. The weight now falls instead of rising.
:::

&nbsp;

(preconditioned)=
## Preconditioned

```{figure} ../../images/dl-optim/preconditioned.svg
:alt: From point 2, 1 on tilted elliptical contours, diagonal scaling moves across the valley to 0.8, 1.6. Full inverse curvature reaches the center at 0, 0.
:width: 100%

The two coordinate axes have equal diagonal curvature. The steep and shallow directions lie between them.
```

{span .concept-label}`What:` A **non-diagonal preconditioner** mixes coordinates when transforming a gradient into a step.

{span .concept-label}`Why:` When coordinates interact, the gradient can point across a narrow valley.

- [Adam](#adam-adaptive-moment-estimation) estimates separate scales along the original axes.
- A rotated basis can separate the steep direction across the valley from the shallow direction along it.

{span .concept-label}`How:` For gradient $g$, rate $\eta$ and symmetric positive definite matrix $P$, take $\Delta w=-\eta P^{-1}g$. Consider a quadratic with curvature matrix $H$:

$$
\mathcal L(w)=\tfrac12 w^\top H w,\qquad
H=\begin{pmatrix}5&-4\\-4&5\end{pmatrix}.
$$

At $w=(2,1)^\top$, $g=Hw=(6,-3)^\top$. With $\eta=1$:

- **Diagonal curvature** $P=5I$ gives $(0.8,1.6)^\top$, across the valley.
- **Full curvature** $P=H$ gives $w-H^{-1}Hw=0$. This exact step is special to the quadratic.

A dense matrix for $N$ parameters takes $O(N^2)$ storage and $O(N^3)$ work to factor directly. [Shampoo](#shampoo) and [SOAP](#soap) instead learn row and column structure from gradients, without computing a Hessian.

:::{note} Q&A
:class: dropdown

**Why insist on a positive definite preconditioner?**

For nonzero $g$, the directional derivative is $-g^\top P^{-1}g<0$. This guarantees a descent direction, though a large finite step can still raise the loss.

An indefinite Hessian can violate that property. For $\mathcal L(w)=-w^2/2$ at $w=1$, the Newton direction is $-1$. A unit step reaches $0$, the **maximum**.
:::

&nbsp;

(shampoo)=
### Shampoo

```{figure} ../../images/dl-optim/shampoo.svg
:alt: A symmetric gradient with rows 5, 3 and 3, 5 gives both row and column Gram matrices diagonal 34 and cross products 30.
:width: 100%

The diagonal entries measure squared lengths. The cross products reveal that the two rows point in similar directions.
```

{span .concept-label}`What:` Shampoo rescales a matrix gradient from **both sides** using row and column correlations. {cite:p}`gupta2018shampoo`

{span .concept-label}`Why:` A $p\times q$ matrix has $pq$ parameters.

- Full-matrix Adagrad models every pair of entries and stores $(pq)^2$ statistics.
- Shampoo keeps row and column Gram matrices with $p^2+q^2$ entries. Their off-diagonals capture interactions within each axis.

{span .concept-label}`How:` Let $G_t$ be the gradient of weight matrix $W_{t-1}$.

1. Start with damped identities $L_0=\epsilon I_p$ and $R_0=\epsilon I_q$ for $\epsilon>0$. Accumulate:

   $$
   \begin{aligned}
   L_t&=L_{t-1}+G_tG_t^\top,\\
   R_t&=R_{t-1}+G_t^\top G_t.
   \end{aligned}
   $$

2. Compute inverse fourth roots as **matrix powers**. Diagonalize each statistic, raise its eigenvalues to $-1/4$, then rotate back.
3. Apply both roots with learning rate $\eta_t$:

   $$
   W_t=W_{t-1}-\eta_t L_t^{-1/4}G_tR_t^{-1/4}.
   $$

For the single gradient in the figure, ignoring damping, both statistics have eigenvalues $64$ and $4$.

- Two factors of $64^{-1/4}$ reduce singular value $8$ to $1$.
- Two factors of $4^{-1/4}$ reduce singular value $2$ to $1$.

Accumulating more gradients generally breaks this exact equalization. **Grafting** keeps Shampoo's direction but matches its length to a reference step such as Adagrad's.

:::{note} Q&A
:class: dropdown

**A square projection fits but a vocabulary embedding exhausts memory. Which buffer matters?**

For a $50{,}000\times1{,}024$ embedding, the left statistic alone has $2.5$ billion entries, or 10 GB in FP32. The embedding itself has only $51.2$ million entries.

- Partitioning the long axis into blocks gives up correlations across blocks.
- Diagonal scaling on that axis drops cross-row information but preserves the smaller column preconditioner.

**Does refreshing the roots less often fix this memory problem?**

No. A dense eigendecomposition costs $O(p^3+q^3)$ work. Refreshing every $f$ steps amortizes that work at the cost of stale roots, but does not shrink the stored statistics.
:::

:::{tip} Derivation · Why each side gets a fourth root
:class: dropdown

1. Flatten a gradient by rows into $g=\operatorname{vec}_r(G)$. Full-matrix Adagrad would apply $H_t^{-1/2}$ for $H_t=\epsilon I+\sum_{i=1}^t g_i g_i^\top$.
2. Shampoo uses a structured substitute $L_t^{1/2}\otimes R_t^{1/2}$, where $\otimes$ is the Kronecker product. This has the same quadratic scaling in gradients as the undamped $H_t$: each square root contributes one power. It is not generally equal to $H_t$.
3. Eigenvalues of a Kronecker product multiply. Taking the inverse square root gives

   $$
   (L_t^{1/2}\otimes R_t^{1/2})^{-1/2}
   =L_t^{-1/4}\otimes R_t^{-1/4}.
   $$

4. For row-major flattening, $(A\otimes B)\operatorname{vec}_r(G)=\operatorname{vec}_r(AGB^\top)$. Both roots are symmetric, giving the two-sided update. For an order-$k$ tensor the analogous exponent is $-1/(2k)$ per axis.
:::

&nbsp;

(soap)=
#### SOAP

```{figure} ../../images/dl-optim/soap.svg
:alt: In the Shampoo basis the gradient is diagonal with entries 8 and 2. Dividing by 4 and 2 gives diagonal 2 and 1. Rotating back yields diagonal 1.5 and off-diagonal 0.5.
:width: 100%

The two rotated directions receive different divisors. Back in the original axes, every entry of the update is nonzero.
```

{span .concept-label}`What:` SOAP runs Adam in the **eigenbasis of Shampoo's preconditioner**. {cite:p}`vyas2024soap`

{span .concept-label}`Why:` Reusing [Shampoo's](#shampoo) matrix roots leaves both the axes and the scales stale. SOAP separates the two:

- Refresh the expensive eigenvector bases periodically.
- Update a separate second moment in each rotated coordinate **every step**.

{span .concept-label}`How:` For gradient $G_t\in\mathbb R^{p\times q}$, let $Q_L,Q_R$ be orthogonal eigenvector matrices of the $p\times p$ row and $q\times q$ column statistics. A prime denotes $X'=Q_L^\top XQ_R$.

1. **Keep momentum in weight space.** With decay $\beta_1$, update $M_t=\beta_1M_{t-1}+(1-\beta_1)G_t$. Rotate both $M_t$ and $G_t$ into the current basis.
2. **Adapt in the rotated axes.** With decay $\beta_2$, rate $\eta_t$ and stabilizer $\epsilon$, the core update, omitting bias correction, is

   $$
   \begin{aligned}
   V_t&=\beta_2 V_{t-1}+(1-\beta_2)(G'_t)^2,\\
   D'_t&=\frac{M'_t}{\sqrt{V_t}+\epsilon},\\
   W_t&=W_{t-1}-\eta_t Q_LD'_tQ_R^\top.
   \end{aligned}
   $$

   The square and division are elementwise. $V_t$ holds $pq$ entries, not two margins.

3. **Refresh the axes.** Track moving averages $L_t,R_t$ of $G_tG_t^\top,G_t^\top G_t$ with decay $\beta_2$. Every $f$ steps, update the bases for subsequent gradients. A power iteration followed by QR orthonormalization can reuse the previous basis.

For the [symmetric gradient](#shampoo), use $(1,1)^\top/\sqrt2$ and $(1,-1)^\top/\sqrt2$ as the basis on both sides.

1. The rotated gradient has diagonal $(8,2)$. Set $\beta_1=0$ and suppose the two active entries have RMS values $4$ and $2$.
2. Dividing gives diagonal $(2,1)$, neglecting $\epsilon$.
3. Rotating back gives $(2+1)/2=1.5$ on the diagonal and $(2-1)/2=0.5$ elsewhere.

The two moments respond differently to a change of basis:

- Storing $M_t$ in weight space lets SOAP rotate it exactly after a refresh.
- A diagonal second moment omits cross terms. Without them, SOAP cannot generally transform the estimate exactly.

SOAP stores $M,V,L,R,Q_L,Q_R$: about $2pq+2p^2+2q^2$ values before blocking. On 360M and 660M language models at large batches, the authors reported over 40% fewer iterations and over 35% less wall-clock time than AdamW. {cite:p}`vyas2024soap`

:::{note} Q&A
:class: dropdown

**Can two gradient histories with identical diagonal second moments require different scales after a rotation?**

Yes. Consider gradients confined to $(1,1)$ and its negative in one history, and to $(1,-1)$ and its negative in another.

- Both histories have squared coordinates $(1,1)$.
- In the example basis the squared coordinates are $(2,0)$ for the first history and $(0,2)$ for the second.

The missing statistic is the mean cross product: $+1$ versus $-1$. A basis refresh cannot recover it from those two diagonal entries alone.
:::

:::{tip} Derivation · What a factored moment would lose in this basis
:class: dropdown

1. For a fixed distribution of gradients $G$, let $L=\mathbb E[GG^\top]$, $R=\mathbb E[G^\top G]$ with eigenvalues $\lambda_i,\mu_j$. Fix their orthogonal eigenbases.
2. If $u_i$ is column $i$ of $Q_L$, orthogonality of $Q_R$ preserves the row length:

   $$
   \sum_j\mathbb E[(G'_{ij})^2]
   =\mathbb E\|u_i^\top G\|_2^2=u_i^\top L u_i=\lambda_i.
   $$

   Likewise column totals are $\mu_j$. Both sets sum to $T=\operatorname{tr}(L)$.
3. [Adafactor](#adafactor) would estimate the rotated second moment as $\lambda_i\mu_j/T$. Its inverse square root is the scaling of a trace-normalized $(L\otimes R)/T$ raised to $-1/2$. This is a **different power** from standard Shampoo's fourth root per side.
4. SOAP instead learns every entry of $V_t$, so a large row and a large column need not imply a large value at their intersection.
:::

&nbsp;

(muon)=
### Muon

```{figure} ../../images/dl-optim/muon.svg
:alt: Normalized singular values 0.970 and 0.243 start fourfold apart. Five quintic iterations bring them to 0.737 and 0.743, near each other but not equal to one.
:width: 100%

The two singular values nearly coincide after five iterations. The tuned polynomial does not converge monotonically to 1.
```

{span .concept-label}`What:` **Momentum Orthogonalized by Newton–Schulz** (Muon) approximately equalizes the nonzero singular values of a momentum update. {cite:p}`jordan2024muon`

{span .concept-label}`Why:` A few strong singular directions can dominate a matrix step.

- Equalizing their scales gives weaker directions a larger share of the update.
- A short sequence of matrix products approximates the polar factor without a singular value decomposition (SVD) at each step.
- Muon stores a momentum buffer but no second-moment history.

{span .concept-label}`How:` For hidden weight matrix $W\in\mathbb R^{p\times q}$ and gradient $G_t$, one Nesterov-style version uses momentum $\mu$ (often $0.95$) and $B_0=0$:

1. **Form the proposed update.** With buffer $B_t$ and proposal $A_t$,

   $$
   B_t=\mu B_{t-1}+G_t,\qquad A_t=G_t+\mu B_t.
   $$

2. **Normalize.** For nonzero $A_t$, set $X_0=A_t/\|A_t\|_F$, where the Frobenius norm is the root sum of squared entries. All singular values are then at most 1. A zero proposal gives zero data update.
3. **Reshape the spectrum.** With $(a,b,c)=(3.4445,-4.7750,2.0315)$, repeat five times:

   $$
   \begin{aligned}
   Y_k&=X_kX_k^\top,\\
   X_{k+1}&=aX_k+bY_kX_k+cY_k^2X_k.
   \end{aligned}
   $$

   A tall matrix can be transposed first and transposed back afterward so that $Y_k$ uses the smaller axis. The multiplications suit low-precision hardware.

4. **Apply a shape scale** $s$, rate $\eta_t$ and decoupled decay $\lambda$:

   $$
   W_t=(1-\eta_t\lambda)W_{t-1}-\eta_t s X_5.
   $$

For [Shampoo's example matrix](#shampoo), the singular values start at $8,2$. Dividing by $\sqrt{68}$ gives $0.970,0.243$. Five iterations give about $0.737,0.743$.

**Very small nonzero values may still be small after five steps; zeros stay zero.**

A common training setup splits the parameters by role:

- Muon updates hidden attention and feed-forward matrices. Convolution kernels can be flattened into matrices; fused query, key and value projections can be treated separately.
- [AdamW](#adamw) updates embeddings, the output head, biases and normalization gains.
- [Kimi](../../nlp/models.md#kimi) also constrained attention-logit growth with QK-Clip.

The shape scale matters when sharing a rate with AdamW. Moonlight combined update-RMS matching with decoupled decay and reported roughly twice AdamW's compute efficiency in its scaling experiments. {cite:p}`liu2025muon`

:::{dropdown} Table · Two scaling conventions

| Shape scale $s$ | Purpose |
|:--|:--|
| $\sqrt{\max(1,p/q)}$ | Aspect-ratio adjustment in the [Muon reference implementation](https://github.com/KellerJordan/Muon/blob/master/muon.py#L34-L40). |
| $0.2\sqrt{\max(p,q)}$ | Moonlight's approximate update-RMS match to AdamW. {cite:p}`liu2025muon` |
:::

:::{note} Q&A
:class: dropdown

**Why does Moonlight's scale target RMS 0.2 only approximately?**

- An ideal full-rank polar factor has $\min(p,q)$ unit singular values. Its entrywise RMS is $\sqrt{\min(p,q)/(pq)}=1/\sqrt{\max(p,q)}$.
- Multiplying by $0.2\sqrt{\max(p,q)}$ gives RMS $0.2$ before the learning rate.
- A rank-deficient proposal or finite polynomial iteration changes that calculation. The two final values in the figure give scaled RMS about $0.148$.

**Can each device orthogonalize its own row shard independently?**

Not if the target is the full matrix update. For stacked row blocks $X_1,X_2$, the full product $XX^\top$ contains cross terms $X_1X_2^\top$. Local products omit them.

If the smaller product is $X^\top X$, devices can instead sum $X_i^\top X_i$ across shards and apply the shared polynomial on the right. The initial Frobenius norm must also be global.
:::

:::{tip} Derivation · Why matrix multiplications change only the spectrum here
:class: dropdown

1. Write a compact SVD $X=U\Sigma V^\top$, retaining only positive singular values. Then $XX^\top=U\Sigma^2U^\top$.
2. Orthogonality cancels $U^\top U$ in each product:

   $$
   \begin{aligned}
   &aX+b(XX^\top)X+c(XX^\top)^2X\\
   &\quad=U(a\Sigma+b\Sigma^3+c\Sigma^5)V^\top.
   \end{aligned}
   $$

3. Each diagonal value follows $x\mapsto ax+bx^3+cx^5$. The slope $a>1$ near zero amplifies small values, while the higher terms limit large ones. This finite polynomial iteration approximates the ideal replacement $\Sigma\mapsto I$.
4. For a full-rank rectangular matrix, $UV^\top$ is the nearest semi-orthogonal matrix in Frobenius norm. For deficient rank the compact product is a partial isometry, leaving the null space untouched.
:::

:::{tip} Derivation · The link to Shampoo and spectral-norm descent
:class: dropdown

1. Ignore momentum and accumulation. With compact SVD $G=U\Sigma V^\top$, the undamped [Shampoo](#shampoo) direction on the nonzero subspaces is

   $$
   \begin{aligned}
   &(GG^\top)^{-1/4}G(G^\top G)^{-1/4}\\
   &\quad=U\Sigma^{-1/2}\Sigma\Sigma^{-1/2}V^\top\\
   &\quad=UV^\top.
   \end{aligned}
   $$

   The inverse powers act as zero on null spaces.
2. Now constrain the step $\Delta$ by its spectral norm, the largest singular value: $\|\Delta\|_2\le\eta$. For each pair of unit singular vectors, $u_i^\top\Delta v_i\ge-\eta$. Thus

   $$
   \begin{aligned}
   \langle G,\Delta\rangle_F
   &=\sum_i \sigma_i u_i^\top\Delta v_i\\
   &\ge-\eta\sum_i\sigma_i=-\eta\|G\|_*.
   \end{aligned}
   $$

3. The nuclear norm $\|G\|_*$ is the sum of singular values. Choosing $\Delta=-\eta UV^\top$ attains the bound. This is the steepest **linearized** step under that constraint, not a guarantee about the finite Muon update on a nonlinear loss.
:::

&nbsp;

(sam)=
## SAM

```{figure} ../../images/dl-optim/sam.svg
:alt: Starting at 2, SAM probes the quadratic at 3 and finds slope 3. It subtracts 1.5 from the original 2, ending at 0.5.
:width: 100%

The probe determines the slope, not the starting point of the descent step.
```

{span .concept-label}`What:` **Sharpness-Aware Minimization** (SAM) minimizes the worst nearby loss in **weight space**. {cite:p}`foret2021sharpness`

{span .concept-label}`Why:` Solutions with identical training loss can react differently to small weight changes.

- SAM penalizes a steep rise nearby. A PAC-Bayesian generalization bound motivates the objective.
- [Flatness](../theory.md#flat-minima) alone does not guarantee better predictions. [Rescaling adjacent ReLU layers](https://arxiv.org/abs/1703.04933) can change sharpness without changing the function.

{span .concept-label}`How:` Perturb the weights $w$, not the inputs. With perturbation $\delta$ and radius $\rho$, omitting a separate regularization term, the objective is

$$
\min_w\ \max_{\|\delta\|_2\le\rho}\mathcal L(w+\delta).
$$

At $w=w_{t-1}$, use two forward–backward passes on the same mini-batch.

1. **Ascend temporarily.** Compute $g=\nabla\mathcal L(w)$ and choose $\hat\delta=\rho g/\|g\|_2$ for nonzero $g$. If $g=0$, the linear model gives no preferred direction; a zero perturbation is a common safeguard.
2. **Measure the slope there.** Evaluate $g^{\rm SAM}=\nabla\mathcal L(w+\hat\delta)$, treating the perturbation as fixed.
3. **Restore $w$** and pass that gradient to the base optimizer. For SGD with rate $\eta$, $w_t=w-\eta g^{\rm SAM}$. AdamW would instead update its moments from $g^{\rm SAM}$.

For $\mathcal L(w)=w^2/2$, take $w=2$, $\rho=1$ and $\eta=0.5$.

- The probe at $3$ gives a slope of $3$.
- Starting the update at $2$ gives $2-0.5(3)=0.5$. Starting at the probe instead would give $1.5$.

:::{note} Q&A
:class: dropdown

**Does each device need the same perturbation?**

- A shared perturbation approximates the worst loss of the combined batch.
- Independent perturbations on shards of $m$ examples approximate **$m$-sharpness**. Each shard chooses its own worst direction before the gradients are averaged.

For equal-sized shards with opposite linear slopes $+1$ and $-1$, the combined loss is constant. Each shard can still raise its own loss by $\rho$. Synchronizing only the second pass therefore changes the objective.

**Can the probe miss a genuinely sharp point?**

Yes. On $\mathcal L(w)=aw^2/2$ with $a>0$, the gradient at zero vanishes. A zero probe estimates no increase, but the true neighborhood maximum is $a\rho^2/2$. One linearized ascent step cannot detect pure curvature there.
:::

:::{tip} Derivation · Which derivative does SAM drop?
:class: dropdown

1. Linearize $\mathcal L(w+\delta)\approx\mathcal L(w)+g^\top\delta$. Cauchy–Schwarz bounds the increase by $\rho\|g\|_2$, attained at $\hat\delta=\rho g/\|g\|_2$ for $g\ne0$.
2. The approximate perturbation depends on $w$. With $J=\partial\hat\delta/\partial w$, the derivative of the **composed approximation** is

   $$
   \nabla_w\mathcal L(w+\hat\delta(w))
   =(I+J)^\top\nabla\mathcal L(w+\hat\delta).
   $$

3. Differentiating the normalized gradient introduces the Hessian $H=\nabla^2\mathcal L(w)$. For $u=g/\|g\|_2$,

   $$
   J=\frac{\rho}{\|g\|_2}(I-uu^\top)H.
   $$

   First-order SAM drops this term. The approximation concerns the one-step probe; an exact inner maximum has a separate envelope-theorem interpretation.
:::

&nbsp;

(schedule-free)=
## Schedule-Free

```{figure} ../../images/dl-optim/schedule-free.svg
:alt: The training gradient is evaluated halfway between base iterate 2 and average 3. The base moves to 0.75, and the running average becomes 2.25.
:width: 100%

One step uses three distinct positions: where the gradient is measured, where it is applied and which weights are evaluated.
```

{span .concept-label}`What:` Schedule-Free optimization measures gradients between a **base iterate and its running average**. {cite:p}`defazio2024the`

{span .concept-label}`Why:` Averaging damps noise without requiring a planned stopping time.

- Cosine decay needs an endpoint. [WSD](schedule.md#wsd) defers that decision until cooldown. Schedule-Free omits the final decay.
- Unlike ordinary [EMA](train.md#ema) or [SWA](train.md#swa), the average affects the next gradient as well as evaluation.

{span .concept-label}`How:` In the SGD form, initialize base weights $z_1$ and average $w_1=z_1$.

1. Choose a training point with interpolation coefficient $\beta\in[0,1]$:

   $$
   y_t=(1-\beta)z_t+\beta w_t.
   $$

2. Measure $g_t=\nabla\mathcal L(y_t)$ but apply the step at the base: $z_{t+1}=z_t-\eta g_t$ for rate $\eta$.
3. Update the evaluation weights with $c_{t+1}=1/(t+1)$:

   $$
   w_{t+1}=(1-c_{t+1})w_t+c_{t+1}z_{t+1}.
   $$

For $\mathcal L(w)=w^2/2$, start at $z_1=4$ with $\eta=\beta=0.5$.

1. The first step gives $z_2=2$ and $w_2=3$.
2. The next slope at $y_2=2.5$ moves the base to $z_3=0.75$.
3. The evaluation weight becomes $(4+2+0.75)/3=2.25$.

The interpolation controls how quickly the gradient point responds:

- $\beta=0$ takes gradients at the base, with Polyak averaging for evaluation.
- $\beta=1$ takes gradients at the average, also called primal averaging.
- In between, the base responds immediately while the average carries a longer history. A common choice is $\beta=0.9$.

The paper's **Schedule-Free AdamW** keeps a second moment $s_t$ with decay $\beta_2$ instead of a separate first-moment buffer.

- The authors still needed [linear warmup](schedule.md#warmup) over $T_{\rm warm}$ steps. They folded the second-moment correction into the rate.
- A small $\epsilon$ stabilizes division. The decay coefficient $\lambda$ acts at the training point $y_t$.
- Weighting iterates by squared rates reduces the influence of early warmup steps.

$$
\begin{aligned}
s_t&=\beta_2s_{t-1}+(1-\beta_2)g_t^2,\qquad s_0=0,\\
\eta_t&=\eta\sqrt{1-\beta_2^t}\min(1,t/T_{\rm warm}),\\
z_{t+1}&=z_t-\eta_t\left(\frac{g_t}{\sqrt{s_t}+\epsilon}+\lambda y_t\right),\\
c_{t+1}&=\frac{\eta_t^2}{\sum_{i=1}^t\eta_i^2}.
\end{aligned}
$$

{span .critical}`Evaluate at the average, not at the gradient point.` If BatchNorm collected statistics at $y_t$, refresh them at $w_t$ before evaluation.

:::{note} Q&A
:class: dropdown

**Can I resume training from a checkpoint that stores only the evaluation weights?**

Not exactly. Several base iterates $z_t$ can yield the same average $w_t$. With $\beta<1$, they imply different training points and typically different next gradients.

- Save enough state to reconstruct both the base and the training point.
- For Schedule-Free AdamW also restore the second moment, step counter and cumulative averaging weight, or reconstruct that weight from the exact rate history.

**Does the convergence bound also avoid a horizon?**

Not in the standard fixed-rate example. Assume convex losses, gradient norms bounded by $G$ and initial distance at most $D$ to an optimum. {cite:p}`defazio2024the`

- Choosing $\eta=D/(G\sqrt T)$ gives an $O(DG/\sqrt T)$ bound for the averaged solution after $T$ steps. This theoretical **choice of rate** uses $T$.
- The update rule can keep using a tuned rate without scheduling a final decay. The peak rate still needs tuning.
:::

:::{tip} Derivation · Three sequences with only two weight buffers
:class: dropdown

1. Store the training point $y_t$ and base $z_t$. For $\beta>0$, recover $w_t=(y_t-(1-\beta)z_t)/\beta$.
2. Write $c=c_{t+1}$ and substitute the average update into the next training point:

   $$
   y_{t+1}=(1-\beta+\beta c)z_{t+1}+\beta(1-c)w_t.
   $$

3. Substitute $z_{t+1}=z_t-\eta g_t$ and the recovered $w_t$. The coefficient of $z_t$ becomes $(1-\beta+\beta c)-(1-c)(1-\beta)=c$, leaving

   $$
   y_{t+1}=(1-c)y_t+c z_t-\eta[1-\beta(1-c)]g_t.
   $$

   SGD therefore needs only one weight-sized buffer beyond the training weights, just like momentum. At $\beta=0$, $y_t=z_t$ and the average must instead be stored explicitly.
:::
