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
---
# Judgment & Decision-Making
How people actually judge probabilities & choose: heuristics, risky & intertemporal choice, and the time course of a choice.
Normative benchmarks (expected utility, vNM, Allais, Ellsberg) live in [Decision & Game Theory](../math/decision.md). Bayes' rule lives in [Bayesian](../math/prob/bayes.md#bayes-rule).

Notations:
- $x$: Outcome relative to the reference point; $x>0$ gain, $x<0$ loss.
- $p$: Probability of an outcome.
- $v(\cdot)$: Value function.
- $w(\cdot)$: Probability weighting function.
- $V$: Subjective value of an option.
- $A$: Reward amount.
- $D$: Delay until a reward.
- $X_t$: Accumulated evidence at time $t$.
- $\mu$: Drift rate (mean evidence per unit time).
- $t_0$: Non-decision time (encoding + motor).

Overrides of global notation: $x$ is an outcome, not an input. $A$ is a reward amount, not a matrix.

&nbsp;

## Heuristics & Biases
- **What**: Research program: judgment errors as fingerprints of a few simple heuristics {cite:p}`tversky1974judgment`.

### Representativeness Heuristic
- **What**: Judge probability by similarity to a prototype or to the generating process {cite:p}`kahneman1972subjective`.
- **Why**: Exact probability needs base rates, sample sizes & set relations → costly. Similarity is fast & often correlates w/ probability.
- **How**:
    1. Compare the case to the category prototype, or the sample to the process (e.g., "random" = irregular).
    2. High similarity → high judged probability.
    3. Ignore what similarity does not encode: base rates, sample size, predictability, set inclusion.

```{attention} Q&A
:class: dropdown
*Signature errors?*

- [Base-rate neglect](#base-rate-neglect), [conjunction fallacy](#conjunction-fallacy), [gambler's fallacy](#gamblers-fallacy).
- Insensitivity to sample size: hospital w/ 15 births/day vs hospital w/ 45 births/day. Which records more days w/ >60% boys? Most say "about the same". Correct: the small hospital ← higher variance in small samples.
- Non-regressive prediction: predict an outcome as extreme as the evidence → ignore regression to the mean.

*Is similarity always wrong?*

- No. Similarity tracks the likelihood $P(E\mid H)$.
- Error = use of the likelihood as the posterior → prior drops out.

*Main critique?*

- "Representativeness" is a label, not a process model → hard to falsify (Gigerenzer).
- Many errors shrink w/ frequency formats → see [Natural Frequencies](#natural-frequencies).

*How does this relate to prototype theory?*

- Representativeness = probability judgment by similarity to a [prototype](representation.md#prototype-theory).

*How does this relate to dual-process theory?*

- Attribute substitution: fast intuition answers a hard question (probability) w/ an easy one (similarity).
- Slow, deliberate checking can catch the error, but often does not → [Dual-Process Theory](reasoning.md#dual-process-theory).

*How does this relate to ML?*

- Max-likelihood classification ($\arg\max_y P(\mathbf{x}\mid y)$) w/o class priors → same error as base-rate neglect under class imbalance.
```

&nbsp;

#### Base-Rate Neglect
- **What**: Underweighting of prior probabilities when case-specific evidence is present {cite:p}`kahneman1973on`.
- **Why**: Case evidence feels specific & causal. Base rates feel abstract → case evidence dominates.
- **How**: Judge $P(H\mid E)$ by fit of $E$ to $H$ → prior drops out of [Bayes' rule](../math/prob/bayes.md#bayes-rule).

```{note} Example
:class: dropdown
Engineer–lawyer problem:
- Group 1: sample = 30 engineers & 70 lawyers. Group 2: 70 engineers & 30 lawyers.
- Both read the same short personality sketches. "Jack": no interest in politics, enjoys mathematical puzzles.
- Result: probability that Jack is an engineer ≈ same in both groups.
- Bayes: posterior odds = prior odds × likelihood ratio → the 2 groups' posterior odds must differ by $(0.7/0.3)^2\approx5.44$.
- Uninformative sketch ("Dick") → judged 0.5 in both groups. No sketch → base rate used correctly.

Taxicab problem:
- 85% of cabs Green, 15% Blue. Witness says "Blue". Witness is correct 80% of the time.
- Typical answer ≈ 0.80. Correct: $\frac{0.15\cdot0.8}{0.15\cdot0.8+0.85\cdot0.2}\approx0.41$.
```

```{attention} Q&A
:class: dropdown
*Is the neglect total?*

- No. Base rates are underweighted, rarely ignored.

*When are base rates used?*

- Causal base rates ("Green cabs cause 85% of accidents") → used more than incidental base rates.
- Base rate varied within subject → more sensitivity.
- Natural frequency format → much more use → see [Natural Frequencies](#natural-frequencies).

*Why does it matter in practice?*

- Rare disease + good test → most positives still false. Clinicians & courts make this error.

*How does this relate to ML?*

- Same structure as label shift: a classifier trained on balanced data ignores the deployment prior → miscalibrated posteriors.
```

&nbsp;

#### Conjunction Fallacy
- **What**: Judging $P(A\land B)>P(A)$ {cite:p}`tversky1983extensional`.
- **Why**: Violates the most basic probability rule ← representativeness: the conjunction fits the description better than its constituent.
- **How**: Add a detail that fits the description → similarity ⬆️ → judged probability ⬆️, though the set shrinks.

```{note} Example
:class: dropdown
Linda problem:
- "Linda is 31 years old, single, outspoken, and very bright. She majored in philosophy. As a student, she was deeply concerned with issues of discrimination and social justice, and also participated in anti-nuclear demonstrations."
- Which is more probable? (T) Linda is a bank teller. (T&F) Linda is a bank teller and is active in the feminist movement.
- 2-option version: 85% of 142 respondents chose T&F.
- Every feminist bank teller is a bank teller → $P(T\land F)\leq P(T)$.
```

```{attention} Q&A
:class: dropdown
*Is it only a wording problem?*

- Partly contested.
- Critique: "probable" can mean "plausible". "Bank teller" can be read as "bank teller & not feminist".
- Frequency phrasing ("Of 100 people like Linda, how many…?") → violations drop sharply. Tversky & Kahneman reported this themselves.
- Error persists in betting versions w/ real payoffs: a die-roll sequence that contains another sequence was preferred.

*Alternative account?*

- People may judge evidential support (how much $E$ raises $H$), not probability. T&F gains more support from the sketch than T.

*How does this relate to [confirmation bias](reasoning.md#confirmation-bias)?*

- Both replace "how probable" w/ "how well does it fit".
```

&nbsp;

#### Gambler's Fallacy
- **What**: Expecting short random sequences to self-correct toward the process mean {cite:p}`tversky1971belief`.
- **Why**: "Law of small numbers": belief that small samples represent the population.
- **How**: After 5 reds → black feels "due" ← a short sequence should look balanced.

```{attention} Q&A
:class: dropdown
*Is the hot hand a fallacy?*

- Classic view (Gilovich, Vallone & Tversky 1985): no streak dependence in basketball shots → belief in the hot hand = error.
- Reversal: in a finite sequence, the proportion of hits after a hit streak is biased below the true rate {cite:p}`miller2018surprised`.
    - Fair coin, 4 flips: expected proportion of H after H ≈ 0.40, not 0.50.
    - Correct for the bias → the original data show a hot hand.
- → One famous "bias" was partly a statistical artifact.

*Gambler's fallacy vs hot-hand belief: a contradiction?*

- No. Gambler's fallacy → mechanical devices (roulette). Hot-hand belief → skilled human agents.
- → Expectation depends on the assumed generating process.

*How does this relate to ML?*

- Miller–Sanjurjo bias = selection bias from conditioning on streaks inside short samples. The same trap appears in any conditional statistic on short sequences.
```

&nbsp;

### Availability Heuristic
- **What**: Judge frequency or probability by the ease of recall or construction of instances {cite:p}`tversky1973availability`.
- **Why**: Ease of retrieval correlates w/ frequency ← frequent events leave more memory traces → cheap proxy.
- **How**:
    1. Retrieve or imagine instances.
    2. Fast or many → judge frequent or likely.
    3. Ease also tracks salience, recency, vividness & search order → biased estimate.

```{note} Example
:class: dropdown
Letter position:
- Letters K, L, N, R, V. Is each letter more likely in the 1st or the 3rd position of English words?
- 105 of 152 participants judged the 1st position more likely for most letters. Median estimate: 2:1 for the 1st position.
- Truth: all 5 letters are more frequent in the 3rd position.
- Cause: search by first letter is easy. Search by 3rd letter is hard.
```

```{attention} Q&A
:class: dropdown
*Ease or count?*

- Ease. Recall 6 vs 12 own assertive behaviors → 12 is hard → people rate themselves *less* assertive after recalling *more* examples {cite:p}`schwarz1991ease`.

*Real-world consequence?*

- Vivid, media-heavy risks (homicide, accidents) overestimated. Quiet risks (stroke, diabetes) underestimated.

*How does this relate to memory?*

- Availability inherits every memory bias: recency, [reconstruction](memory.md#reconstructive-memory), interference.

*When is it accurate?*

- When retrieval ease is driven by true frequency only, e.g., uniform exposure w/o media or salience distortion.
```

&nbsp;

### Anchoring & Adjustment
- **What**: Estimates biased toward an initial value, even an irrelevant one {cite:p}`tversky1974judgment`.
- **Why**: Shows that a number w/ no information value can steer a judgment.
- **How**:
    1. Start from an anchor (given or self-generated).
    2. Adjust toward the plausible range.
    3. Stop early → estimate stays near the anchor.

```{note} Example
:class: dropdown
Wheel of fortune:
- A wheel (0–100) is rigged to stop at 10 or 65.
- Question: % of African countries in the UN?
- Median estimates: 25 (anchor 10) vs 45 (anchor 65).

Multiplication in 5 s:
- $8\times7\times6\times5\times4\times3\times2\times1$ → median 2,250.
- $1\times2\times3\times4\times5\times6\times7\times8$ → median 512.
- Truth: 40,320. Both groups anchor on the first few products.
```

```{attention} Q&A
:class: dropdown
*One mechanism or two?*

- Self-generated anchors → effortful adjustment that stops too early (Epley & Gilovich).
- Experimenter-given anchors → selective accessibility: comparison w/ the anchor retrieves anchor-consistent knowledge (Mussweiler & Strack).

*Does it replicate?*

- Yes: explicit numeric anchors produce large effects in multi-lab replications (Many Labs 1).
- Incidental anchors (numbers seen in passing) → weaker & less reliable.

*Experts immune?*

- No. Listing prices anchor real-estate agents' appraisals (Northcraft & Neale).

*Debiasing?*

- "Consider the opposite": generate reasons why the anchor is wrong → reduces, does not remove.
```

&nbsp;

### Overconfidence
- **What**: Confidence that exceeds accuracy {cite:p}`lichtenstein1982calibration`.
- **Why**: Decisions weight options by confidence → miscalibration distorts bets, plans & diagnoses.
- **How**:
    1. Collect many judgments, each w/ a confidence level.
    2. Bin by confidence → compute the hit rate per bin (calibration curve).
    3. Curve below the diagonal → overconfidence.

```{attention} Q&A
:class: dropdown
*One construct or three?*

- Three; they can dissociate {cite:p}`moore2008trouble`:
    - **Overestimation**: own performance too high.
    - **Overplacement**: self vs others too high.
    - **Overprecision**: confidence intervals too narrow. Most robust form.

*Hard–easy effect?*

- Hard items → overconfidence. Easy items → underconfidence.

*Artifact?*

- Partly contested.
- Selected trick items → overconfidence. Representative item samples → general-knowledge overconfidence shrinks or vanishes (Gigerenzer, Hoffrage & Kleinbölting 1991).
- Noisy confidence alone → regression produces apparent over/underconfidence (Erev, Wallsten & Budescu 1994).
- Overprecision survives these critiques.

*How does this relate to metacognition?*

- Calibration (bias) ≠ resolution ([metacognitive sensitivity](execution.md#metacognitive-sensitivity)).
- → [Dunning-Kruger effect](execution.md#dunning-kruger-effect).

*How does this relate to ML?*

- Calibration curve = reliability diagram. Same diagnosis for classifiers & LMs → fix by recalibration (e.g., temperature scaling).
```

&nbsp;

### Hindsight Bias
- **What**: Outcome knowledge inflates the judged prior predictability of that outcome {cite:p}`fischhoff1975hindsight`.
- **Why**: Past looks inevitable → surprise signal lost → less learning from outcomes; unfair blame of decision makers.
- **How**: Outcome knowledge merges into existing knowledge ("creeping determinism") → prior judgment reconstructed from updated knowledge → the update cannot be undone.

```{note} Example
:class: dropdown
British–Gurkha war (1814):
- Foresight group: read the history, rate the probability of 4 possible outcomes.
- Hindsight groups: told that 1 outcome occurred, asked to rate as if not told.
- Result: the reported outcome got a higher probability, whichever outcome was reported.
- Hindsight readers also rated outcome-consistent facts as more relevant.
```

```{attention} Q&A
:class: dropdown
*Mechanism?*

- Memory: outcome information biases the recall of the original estimate → [reconstructive memory](memory.md#reconstructive-memory).
- Sense-making: a causal story makes the outcome look determined.

*Debiasing?*

- Warnings alone → little effect.
- Generate reasons for other outcomes → partial reduction.

*Adaptive?*

- Possible byproduct of efficient knowledge updating: memory keeps the updated belief, not the stale one.

*How does this relate to decision evaluation?*

- Hindsight + outcome bias → a good decision w/ a bad outcome is judged as a bad decision.
```

&nbsp;

### Natural Frequencies
- **What**: Bayesian information stated as joint counts from one reference sample {cite:p}`gigerenzer1995how`.
- **Why**: Conditional-probability formats → few correct Bayesian answers. Counts keep the base rate inside the numbers → Bayes becomes one ratio.
- **How**:
    1. Start from one sample (e.g., 1,000 people).
    2. Split by hypothesis (base rate) → split each part by evidence (hits, false alarms).
    3. Posterior = count(H & E) / count(E).

```{note} Example
:class: dropdown
Mammography problem:
- Probability format: prevalence 1%; $P(+\mid\text{cancer})=80\%$; $P(+\mid\text{no cancer})=9.6\%$. Find $P(\text{cancer}\mid+)$.
- Natural frequency format: 10 of 1,000 women have cancer. 8 of those 10 test positive. 95 of the 990 w/o cancer also test positive.
- Answer (both): $\frac{8}{8+95}\approx7.8\%$.
- Result: 16% Bayesian solutions w/ probabilities vs 46% w/ natural frequencies.
```

```{attention} Q&A
:class: dropdown
*Why do they work?*

- Contested.
- Ecological account: minds evolved for natural sampling of event counts (Gigerenzer & Hoffrage).
- Nested-sets account: counts make subset relations visible. Any format that shows nested sets helps {cite:p}`barbey2007baserate`.

*Natural vs normalized frequencies?*

- Normalized counts ("8 of 10 w/ cancer, 9.6 of 100 w/o") remove the base rate from the numbers → benefit disappears.
- → The key is a single, non-normalized reference sample.

*Use?*

- Risk communication to patients, doctors & juries; icon arrays.

*How does this relate to ML?*

- Confusion-matrix counts = natural frequencies. Precision = TP / (TP + FP) is the same ratio.
```

&nbsp;

## Choice under Risk

### Prospect Theory
- **What**: Descriptive model of risky choice: reference-dependent value × nonlinear decision weights {cite:p}`kahneman1979prospect`.
- **Why**: [Expected utility](../math/decision.md#expected-utility) fails as a description.
    - [Allais](../math/decision.md#allais-paradox) choices → certainty effect.
    - Risk attitude flips between gains & losses (reflection).
    - Equivalent descriptions → different choices ([framing](#framing-effect)).
    - Small favorable 50/50 gambles rejected.
- **How**:
    1. **Editing**: code outcomes as gains or losses vs a reference point (usually the status quo). Cancel shared parts (isolation).
    2. **Evaluation**: value each outcome w/ $v$: concave for gains, convex for losses, steeper for losses.
    3. Weight each outcome w/ a decision weight $\pi(p)$: small $p$ overweighted, moderate & large $p$ underweighted.
    4. Choose the prospect w/ the highest $V$.

```{note} Math
:class: dropdown
Notations:
- Misc:
    - $\pi(\cdot)$: Decision weight (1979 form); $\pi(0)=0$, $\pi(1)=1$.
    - $(x_1,p_1;x_2,p_2)$: Prospect w/ at most 2 non-zero outcomes.

Model (1979, regular prospects):

$$
V(x_1,p_1;x_2,p_2)=\pi(p_1)\,v(x_1)+\pi(p_2)\,v(x_2)
$$

- Regular: $p_1+p_2<1$, or $x_1$ & $x_2$ on opposite sides of 0.
- Strictly positive or negative prospect ($p_1+p_2=1$, same sign, $|x_1|>|x_2|$): $V=v(x_2)+\pi(p_1)\,[v(x_1)-v(x_2)]$ → the sure part is edited out first.
- Subcertainty: $\pi(p)+\pi(1-p)<1$ → $\pi$ is not a probability.

Value function (power form & estimates from [CPT](#cumulative-prospect-theory)):

$$
v(x)=\begin{cases}x^{\alpha}, & x\geq0\\-\lambda(-x)^{\beta}, & x<0\end{cases}
$$

- $\alpha,\beta\in(0,1]$: Curvature for gains / losses → diminishing sensitivity.
- $\lambda>1$: Loss-aversion coefficient.
- Shape properties: reference dependence; concave gains & convex losses; kink at 0.
```

```{note} Example
:class: dropdown
Original 1979 problems (N = 95):

| Problem | Option A | Option B | Choice |
|:--|:--|:--|:--|
| 3 | 4,000 w.p. 0.80 | 3,000 for sure | 80% B |
| 4 | 4,000 w.p. 0.20 | 3,000 w.p. 0.25 | 65% A |
| 3′ | −4,000 w.p. 0.80 | −3,000 for sure | 92% A |

- 3 vs 4: same probability ratio (0.80/1.00 = 0.20/0.25) → EU predicts the same choice → majority flips → **certainty effect**.
- 3 vs 3′: sign flip → preference flips → **reflection effect**: risk averse for gains, risk seeking for losses.
```

```{attention} Q&A
:class: dropdown
*Does it replicate?*

- Yes, w/ smaller effects. 4,098 participants, 19 countries: 94% of the 1979 items replicated; most effects were smaller than the originals {cite:p}`ruggeri2020replicating`.

*Why an S-shaped value function?*

- Diminishing sensitivity: 100 vs 200 feels bigger than 1,100 vs 1,200 → psychophysics of magnitude, cf. [Weber's law](perception.md#webers-law).
- Applies on both sides of the reference point → concave gains, convex losses.

*How does it differ from EU risk aversion?*

- EU: risk aversion = concave utility over *final wealth* → [Risk Attitudes](../math/decision.md#risk-attitudes).
- PT: risk attitude = value curvature + probability weighting + loss aversion over *changes*.
- Rabin's calibration theorem: EU w/ concave utility cannot explain modest-stakes risk aversion w/o absurd large-stakes risk aversion → evidence for reference dependence.

*What sets the reference point?*

- Status quo by default. Also expectations, goals, aspirations.
- Underspecified → main source of model flexibility & main critique.

*Pros?*

- One model explains certainty, reflection, fourfold pattern, framing, endowment & status quo effects.

*Cons?*

- 1979 version can violate first-order stochastic dominance → fixed by editing rules & by [CPT](#cumulative-prospect-theory).
- No process account: says what is chosen, not how.
- Applies to described lotteries → see [Description-Experience Gap](#description-experience-gap).
```

&nbsp;

#### Loss Aversion
- **What**: Losses weigh more than equal-size gains: $\lambda>1$ {cite:p}`tversky1991loss`.
- **Why**: Explains rejection of fair 50/50 gambles, the [endowment effect](#endowment-effect) & [status quo bias](#status-quo-bias), including riskless choice.
- **How**: Kink at the reference point: the loss slope ≈ $\lambda$ × the gain slope → small mixed gambles rejected.

```{note} Example
:class: dropdown
CPT median parameters ($\alpha=\beta=0.88$, $\lambda=2.25$, $\gamma=0.61$, $\delta=0.69$):
- 50/50: win 100 or lose 100 → $V\approx-34.6$ → reject. Code in [CPT](#cumulative-prospect-theory).
- Original finding: a 50/50 mixed gamble is acceptable only if the gain is at least ≈2× the loss.
```

```{attention} Q&A
:class: dropdown
*How big is $\lambda$?*

- Meta-analysis of 607 estimates: mean ≈ 1.96 (95% interval 1.82–2.10). Large variation by task & domain.

*Is it real?*

- Contested {cite:p}`gal2018loss,mrkva2020moderating,brown2024metaanalysis`.
- Gal & Rucker (2018): evidence does not support a general loss > gain asymmetry. Status quo & inertia confound many tests.
- Mrkva et al. (2020; N = 17,720): loss aversion present at all knowledge levels; lower w/ expertise, higher w/ age.
- Brown et al. (2024): mean $\lambda$ > 1 across the literature.
- → Current view: average $\lambda>1$, but magnitude depends on stakes, domain & elicitation.

*Loss aversion vs risk aversion?*

- Risk aversion = concavity over gains. Needs no losses.
- Loss aversion = kink at the reference point. Drives rejection of small mixed gambles.

*Where is it weak?*

- Money spent in routine transactions & goods held for exchange (traders) → little or no loss aversion.
```

&nbsp;

#### Probability Weighting
- **What**: Inverse-S transform of probabilities into decision weights {cite:p}`tversky1992advances`.
- **Why**: One mechanism explains lottery buying (small $p$ overweighted) & insurance buying (small $p$ of loss overweighted), plus the certainty effect.
- **How**:
    - **Possibility effect**: $0\to1\%$ feels like a big jump → small $p$ overweighted.
    - **Certainty effect**: $99\%\to100\%$ feels like a big jump → large $p$ underweighted.
    - Middle range → flat → insensitive to changes.

```{note} Math
:class: dropdown
Notations:
- Hyperparams:
    - $c\in(0,1]$: Curvature; $c=\gamma$ for gains, $c=\delta$ for losses.
    - $\eta\in(0,1]$: Prelec curvature (Prelec's $\alpha$; renamed to avoid a clash w/ the value-function $\alpha$).

Definition:

$$
w(p)=\frac{p^{c}}{\left(p^{c}+(1-p)^{c}\right)^{1/c}}
$$

- $c=1$ → $w(p)=p$.
- Fixed point $w(p)=p$ at $p\approx0.34$ ($c=0.61$) & $p\approx0.38$ ($c=0.69$).
- Monotone only for $c\gtrsim0.28$.

Alternative 1-param form {cite:p}`prelec1998probability`:

$$
w(p)=\exp\!\left(-(-\ln p)^{\eta}\right)
$$

- Fixed point at $p=1/e$ for every $\eta$.
```

```{note} Example
:class: dropdown
$c=0.61$ (gains):
- $w(0.01)\approx0.055$ → 1% feels like 5.5%.
- $w(0.50)\approx0.42$.
- $w(0.99)\approx0.91$ → 99% feels like 91%.
```

```{attention} Q&A
:class: dropdown
*Why inverse-S?*

- Diminishing sensitivity from 2 natural reference points: impossibility (0) & certainty (1).

*Is $w$ a distorted belief?*

- No. It applies to *known* probabilities.
- Unknown probabilities add ambiguity effects → [Ellsberg](../math/decision.md#ellsberg-paradox).

*Does it hold for experienced probabilities?*

- No. Rare events learned from experience are underweighted → [Description-Experience Gap](#description-experience-gap).
```

&nbsp;

#### Cumulative Prospect Theory
- **What**: Prospect theory w/ rank-dependent weights on cumulative probabilities, separate for gains & losses {cite:p}`tversky1992advances`.
- **Why**: 1979 version weights single probabilities → can violate stochastic dominance; limited to 2 non-zero outcomes; covers risk only.
- **How**:
    1. Rank outcomes from worst to best.
    2. Gains: weight = $w$(P(this good or better)) − $w$(P(strictly better)).
    3. Losses: mirror from the worst outcome.
    4. Sum weight × $v$.
    5. → Rare *extreme* outcomes get overweighted, not every rare outcome.

```{note} Math
:class: dropdown
Notations:
- Misc:
    - $x_1\leq\dots\leq x_K$: Outcomes sorted ascending; $K$ = #outcomes.
    - $i$: Outcome rank (overrides sample index).
    - $w^{+}$, $w^{-}$: Weighting function w/ $c=\gamma$ (gains) / $c=\delta$ (losses).
    - $\pi_i^{+}$, $\pi_i^{-}$: Decision weights.

Model:

$$
V=\sum_{i:\,x_i>0}\pi_i^{+}\,v(x_i)+\sum_{i:\,x_i<0}\pi_i^{-}\,v(x_i)
$$

$$
\pi_i^{+}=w^{+}\!\Big(\sum_{l=i}^{K}p_l\Big)-w^{+}\!\Big(\sum_{l=i+1}^{K}p_l\Big),
\qquad
\pi_i^{-}=w^{-}\!\Big(\sum_{l=1}^{i}p_l\Big)-w^{-}\!\Big(\sum_{l=1}^{i-1}p_l\Big)
$$

- $l$: Summation index over ranks.
- Median estimates: $\alpha=\beta=0.88$, $\lambda=2.25$, $\gamma=0.61$, $\delta=0.69$.
- Decision weights need not sum to 1.
```

````{important} Code
:class: dropdown
```python
import numpy as np

class CumulativeProspectTheory:
    def __init__(self, alpha=0.88, beta=0.88, lam=2.25, gamma=0.61, delta=0.69):
        self.alpha, self.beta, self.lam = alpha, beta, lam
        self.gamma, self.delta = gamma, delta

    def v(self, x):
        ## concave for gains; convex & lam-times steeper for losses
        return np.where(x >= 0, np.abs(x) ** self.alpha, -self.lam * np.abs(x) ** self.beta)

    @staticmethod
    def w(p, c):
        p = np.clip(p, 0.0, 1.0)  ## guard float error in cumulative sums
        return p ** c / (p ** c + (1 - p) ** c) ** (1 / c)

    def __call__(self, x, p):
        order = np.argsort(x)
        x, p = np.asarray(x, float)[order], np.asarray(p, float)[order]
        pi = np.zeros_like(p)
        ## gains: weight P(X >= x_i) minus P(X > x_i), ranked from the best outcome down
        dec = np.cumsum(p[::-1])[::-1]
        g = x > 0
        pi[g] = self.w(dec[g], self.gamma) - self.w(dec[g] - p[g], self.gamma)
        ## losses: weight P(X <= x_i) minus P(X < x_i), ranked from the worst outcome up
        cum = np.cumsum(p)
        l = x < 0
        pi[l] = self.w(cum[l], self.delta) - self.w(cum[l] - p[l], self.delta)
        return float(np.sum(pi * self.v(x)))

## Example
cpt = CumulativeProspectTheory()
print(round(cpt([-100, 100], [0.5, 0.5]), 1))                  ## -34.6 -> reject fair coin flip
print(round(cpt([0, 100], [0.99, 0.01]), 2), cpt([1], [1]))    ## 3.18 > 1.0 -> buy the lottery
print(round(cpt([-100, 0], [0.01, 0.99]), 2), cpt([-1], [1]))  ## -5.14 < -2.25 -> buy insurance
```
````

```{dropdown} Table: Fourfold Pattern of Risk Attitudes
| | Gains | Losses |
|:--|:--|:--|
| Low $p$ | Risk seeking (lottery tickets) | Risk averse (insurance) |
| High $p$ | Risk averse (take the sure gain) | Risk seeking (gamble to avoid a sure loss) |

- Low $p$ rows ← overweighting of small $p$ dominates value curvature.
- High $p$ rows ← underweighting of large $p$ + value curvature.
```

```{attention} Q&A
:class: dropdown
*Why rank-dependent?*

- Weighting single probabilities → split one outcome into 2 near-equal outcomes → $V$ changes → dominance violations.
- Cumulative weighting → respects first-order stochastic dominance.

*How does it relate to rank-dependent utility?*

- CPT = rank-dependent utility + reference point + separate weighting functions for gains & losses.

*Cons?*

- 5 params → overfits small datasets; estimates unstable across tasks & people.
- Still no process model. Process alternatives: priority heuristic, decision by sampling.
```

&nbsp;

### Framing Effect
- **What**: Preference shift between logically equivalent descriptions of the same options {cite:p}`tversky1981framing`.
- **Why**: Violates description invariance, an assumption of every normative theory → preferences are constructed during choice, not read out.
- **How**: Frame sets the reference point.
    - Gain frame → concave $v$ → risk averse.
    - Loss frame → convex $v$ → risk seeking.

```{note} Example
:class: dropdown
Asian disease problem: an outbreak is expected to kill 600 people.

Gain frame (N = 152):
- Program A: 200 people will be saved. → 72%
- Program B: 1/3 probability that 600 are saved, 2/3 probability that no one is saved. → 28%

Loss frame (N = 155):
- Program C: 400 people will die. → 22%
- Program D: 1/3 probability that nobody dies, 2/3 probability that 600 die. → 78%

A ≡ C & B ≡ D → majority preference reverses.
```

```{attention} Q&A
:class: dropdown
*Types of framing?*

- Risky-choice framing: Asian disease.
- Attribute framing: "75% lean" vs "25% fat" beef.
- Goal framing: benefits of acting vs losses from not acting.

*Robust?*

- Yes. Risky-choice framing replicates in multi-lab studies. Effect size is moderate.

*Are the frames truly equivalent?*

- Contested. "200 will be saved" may be read as "at least 200".
- Speakers choose frames that leak information (e.g., the reference point) → listeners may infer rationally.

*Experts immune?*

- No. Physicians shift preference between surgery & radiation under survival vs mortality framing (McNeil et al. 1982).

*How does this relate to ML?*

- Same invariance failure as prompt sensitivity: equivalent prompts → different model outputs.
```

&nbsp;

### Endowment Effect
- **What**: Owners value a good more than non-owners: WTA > WTP {cite:p}`kahneman1990experimental`.
    - WTA: willingness to accept (minimum selling price). WTP: willingness to pay (maximum buying price).
- **Why**: Coase theorem predicts that goods flow to the highest-value owner, whatever the initial allocation. Observed trade volume is far lower.
- **How**: Ownership sets the reference point → selling = loss (weighted by $\lambda$), buying = gain → WTA ≈ $\lambda$ × WTP.

```{note} Example
:class: dropdown
Cornell mugs (bookstore price $6), random allocation:
- Sellers (own a mug): median $7.12.
- Choosers (mug or cash, no ownership): median $3.12.
- Buyers (no mug): median $2.87.
- Choosers face the same economic choice as sellers → gap comes from giving up an owned item, not from reluctance to buy.
- Control: tokens w/ a fixed cash value → no gap → participants understand the market.
```

```{attention} Q&A
:class: dropdown
*Is it robust?*

- Contested. W/ anonymity, training & practice rounds, the WTA–WTP gap for mugs disappeared {cite:p}`plott2005willingness`.
- Later work finds the gap for some goods & lotteries under the same procedures → debate open.

*Alternative explanations?*

- Ownership → self-association.
- Strategic misstatement of prices.
- Expectation-based reference point: goods held for exchange → no endowment effect (experienced traders).

*How does it relate to loss aversion?*

- Endowment effect = loss aversion in riskless choice.
```

&nbsp;

#### Status Quo Bias
- **What**: Disproportionate preference for the current state or the default {cite:p}`samuelson1988status`.
- **Why**: Same menu, different default → different choices → large effect on policy & product outcomes.
- **How**:
    - Status quo = reference point → each change has losses weighted by $\lambda$.
    - Switching takes effort → inertia.
    - Default implies a recommendation.
    - Regret is larger after action than after inaction.

```{note} Example
:class: dropdown
Organ donation:
- Opt-out (presumed consent) countries: effective consent 85.9%–99.98%.
- Opt-in (explicit consent) countries: 4.25%–27.5%.
- Actual donation rate: ≈16% higher under opt-out → much smaller than the consent gap.
- Source: {cite:t}`johnson2003do`.
```

```{attention} Q&A
:class: dropdown
*Only loss aversion?*

- No. Effort, implied endorsement & regret also contribute. Nudges use all 4.

*Status quo bias vs endowment effect?*

- Endowment: ownership of an object. Status quo: any current state or default, incl. policies & plans.
```

&nbsp;

### Preference Reversal
- **What**: Choice ranks bet A above bet B, but pricing ranks B above A {cite:p}`lichtenstein1971reversals`.
- **Why**: Shows that the elicitation task constructs the preference → violates procedure invariance.
- **How**: Compatibility: a price is in $ → attention to the payoff → high-payoff bet overpriced. Choice → attention to the probability → high-probability bet chosen.

```{note} Example
:class: dropdown
- P-bet: high probability of a small win.
- $-bet: low probability of a large win.
- Most people choose the P-bet, but state a higher selling price for the $-bet.
```

```{attention} Q&A
:class: dropdown
*Do incentives remove it?*

- No. Economists (Grether & Plott 1979) tried to remove it w/ real payoffs & controls → it persisted.

*Intransitivity?*

- Mainly no. Main cause: overpricing of the $-bet ← scale compatibility.

*How does this relate to ML?*

- Ratings vs pairwise comparisons can rank the same items differently → the elicitation protocol is part of any human-preference dataset.
```

&nbsp;

### Description-Experience Gap
- **What**: Rare events overweighted when described, underweighted when learned by sampling {cite:p}`hertwig2004decisions`.
- **Why**: Prospect theory's weighting applies to described lotteries. Many real decisions use experience only → the opposite prediction.
- **How**:
    1. Sample outcomes from each option freely, then choose.
    2. Small samples → the rare event is often never seen → underweighted.
    3. Recent draws weigh more → rare events fade between occurrences.

```{note} Example
:class: dropdown
- Option A: 4 w.p. 0.8, else 0. Option B: 3 for sure.
- Description: 36% chose A (certainty effect).
- Experience (sampling): 88% chose A ← the rare 0 outcome is underweighted.
```

```{attention} Q&A
:class: dropdown
*Only sampling error?*

- No. Sampling error explains much of the gap. The gap shrinks w/ larger samples but often remains.

*How does this relate to RL?*

- Experience-based choice = [bandit](../rl/intro.md#bandits) learning.
- Delta-rule learner w/ a fixed learning rate weights recent outcomes more → rare events underweighted → cf. [Rescorla-Wagner](learning.md#rescorla-wagner-model).

*Real-world implication?*

- People w/o personal experience of a rare disaster underinsure against it. People who just experienced one overreact.
```

&nbsp;

### Mental Accounting
- **What**: Money tracked in separate, non-fungible accounts by source, use & time {cite:p}`thaler1985mental`.
- **Why**: Normative money is fungible. Observed choices depend on the account label.
- **How**:
    1. Assign each transaction to an account.
    2. Evaluate gains & losses within the account w/ the value function.
    3. Close the account → feel the net gain or loss.

```{note} Example
:class: dropdown
Theater ticket ($10):
- Lost a $10 bill on the way → 88% would still buy a ticket.
- Lost the $10 ticket → 46% would buy another.
- Same wealth loss. In the 2nd case the "theater account" now costs $20.
```

```{attention} Q&A
:class: dropdown
*Hedonic editing rules?*

- Segregate gains ← concave $v$: $v(a)+v(b)>v(a+b)$.
- Integrate losses ← convex $v$: $|v(-a-b)|<|v(-a)|+|v(-b)|$.
- Integrate a small loss w/ a larger gain. Segregate a small gain from a large loss ("silver lining").

*Transaction utility?*

- Purchase value = acquisition utility + transaction utility (deal vs reference price). Same beer → higher WTP at a resort hotel than at a grocery store.

*Adaptive?*

- Budgets act as self-control devices → cf. [Precommitment](#precommitment).
```

&nbsp;

### Sunk Cost Fallacy
- **What**: Continuing an endeavor because of past, unrecoverable investment {cite:p}`arkes1985psychology`.
- **Why**: Normative rule: only future costs & benefits matter. Past costs are the same for every future option.
- **How**: Investment opens a mental account → quitting closes it at a loss → loss aversion + wish not to appear wasteful → persist.

```{note} Example
:class: dropdown
Ski trips:
- Bought a $100 Michigan trip, then a $50 Wisconsin trip, expected to be more enjoyable. Same weekend. No refunds.
- 54% chose the Michigan trip.

Theater field study:
- Season tickets sold at full price or at random discounts.
- Full-price buyers attended more plays in the first half of the season.
```

```{attention} Q&A
:class: dropdown
*Always irrational?*

- No. Past cost can signal value, protect reputation, or carry information about future success.

*Animals?*

- Earlier view: rare in non-human animals (the "Concorde fallacy" debate).
- Foraging tasks show sunk-cost sensitivity in mice, rats & humans (Sweis et al. 2018).

*Related effect?*

- Escalation of commitment: more investment after negative feedback ← self-justification.

*How does this relate to ML?*

- Continue a failing training run because of compute already spent → same error. Decide on expected future gain only.
```

&nbsp;

## Intertemporal Choice

### Hyperbolic Discounting
- **What**: Value of a delayed reward falls hyperbolically w/ delay: steep near now, shallow far away {cite:p}`ainslie1975specious`.
- **Why**: Exponential discounting is time-consistent. Observed choices reverse as rewards come closer → a different curve is necessary.
- **How**: Discount rate decreases w/ delay → value curves of a smaller-sooner (SS) & a larger-later (LL) reward cross.
    - From far away → prefer LL.
    - Close to SS → prefer SS.

```{note} Math
:class: dropdown
Notations:
- Hyperparams:
    - $k>0$: Hyperbolic discount param.
    - $\delta\in(0,1)$: Exponential per-period discount factor.

Model (Mazur's form {cite:p}`mazur1987adjusting`):

$$
V_{\text{hyp}}=\frac{A}{1+kD}
\qquad\text{vs}\qquad
V_{\text{exp}}=A\,\delta^{D}
$$

- Exponential: constant discount rate → time-consistent.
- Hyperbolic: rate $\frac{k}{1+kD}$ decreases w/ $D$ → time-inconsistent.
```

```{tip} Derivation
:class: dropdown
*Why does hyperbolic discounting reverse preferences, and exponential not?*

1. SS: amount $A_s$ at delay $D$. LL: amount $A_l>A_s$ at delay $D+\Delta$.
2. Exponential: $V_l/V_s=(A_l/A_s)\,\delta^{\Delta}$ → independent of $D$ → same choice at every $D$.
3. Hyperbolic: $V_l/V_s=\frac{A_l}{A_s}\cdot\frac{1+kD}{1+k(D+\Delta)}$ → increases w/ $D$ toward $A_l/A_s>1$.
4. If the ratio < 1 at $D=0$ → choose SS now, but choose LL when both are far away → reversal.
```

```{note} Example
:class: dropdown
$k=0.2$ per day:
- $100 today ($V=100$) vs $110 tomorrow ($V\approx91.7$) → take $100 today.
- $100 in 30 days ($V\approx14.3$) vs $110 in 31 days ($V\approx15.3$) → wait for $110.
- Same 1-day gap, opposite choice.
```

````{important} Code
:class: dropdown
```python
import numpy as np

class TemporalDiscounting:
    def __init__(self, kind="hyperbolic", k=0.2, delta=0.999, beta=0.7):
        self.kind, self.k, self.delta, self.beta = kind, k, delta, beta

    def __call__(self, amount, delay):
        delay = np.asarray(delay, float)
        if self.kind == "exponential":
            return amount * self.delta ** delay
        if self.kind == "hyperbolic":
            return amount / (1 + self.k * delay)
        ## quasi-hyperbolic: one extra beta penalty on everything not "now"
        return amount * np.where(delay == 0, 1.0, self.beta * self.delta ** delay)

    def prefers_later(self, ss, ll, front_delay, gap=1):
        ## shift both rewards by the same front_delay; only the gap stays fixed
        return self(ll, front_delay + gap) > self(ss, front_delay)

## Example: $100 vs $110 one day later, decided now vs 30 days ahead
for kind in ["exponential", "hyperbolic", "quasi"]:
    d = TemporalDiscounting(kind)
    print(kind, d.prefers_later(100, 110, 0), d.prefers_later(100, 110, 30))
## exponential True True    -> consistent
## hyperbolic False True    -> reversal
## quasi False True         -> reversal (only choices that involve "now")
```
````

```{attention} Q&A
:class: dropdown
*Evidence?*

- Pigeons & rats: adjusting-delay procedures fit $A/(1+kD)$ better than exponential.
- Humans: preference reversals as SS gets close; procrastination; addiction relapse.

*How does it relate to the matching law?*

- [Matching law](learning.md#matching-law) w/ delay: value ∝ amount / delay. Mazur added 1 to avoid infinite value at $D=0$.

*Is it truly hyperbolic?*

- Debated.
- Uncertain hazard rate: if the reward can disappear at an unknown constant rate → hyperbolic discounting is rational (Sozou 1998).
- Subadditive discounting: total discount over a split interval > over the same unsplit interval (Read 2001) → not a simple function of $D$.

*How does it relate to RL?*

- RL uses exponential $\gamma$ → time-consistent → [Rewards & Returns](../rl/intro.md#rewards-returns).
- Mixture of exponentials w/ rate $r\sim\text{Exponential}(\text{mean }k)$: $\int_0^\infty e^{-rD}\,\tfrac1k e^{-r/k}\,dr=\frac{1}{1+kD}$ → hyperbolic.
- → RL agents that learn many $\gamma$ values can combine them into hyperbolic discounting (Fedus et al. 2019).
```

&nbsp;

#### Quasi-Hyperbolic Discounting
- **What**: Full weight now; extra factor $\beta<1$ on all later periods; exponential $\delta$ after that {cite:p}`laibson1997golden`.
- **Why**: Keeps the hyperbolic reversal, but stays tractable for economic models. Present bias in 1 param ($\beta$).
- **How**: "Now vs later" gets a one-time drop $\beta$. "Later vs even later" uses $\delta$ only → time inconsistency only for choices that involve now.

```{note} Math
:class: dropdown
Notations:
- Hyperparams:
    - $\beta\in(0,1]$: Present-bias factor; $\beta=1$ → exponential.

Model ($\beta$–$\delta$):

$$
V=\begin{cases}A, & D=0\\\beta\,\delta^{D}A, & D\geq1\end{cases}
$$

- Form from Phelps & Pollak (1968), applied to individual choice by Laibson.
- Code: `TemporalDiscounting(kind="quasi")` in [Hyperbolic Discounting](#hyperbolic-discounting).
```

```{attention} Q&A
:class: dropdown
*Naive vs sophisticated?*

- Sophisticated: foresees own future bias → demands commitment.
- Naive: believes the future self will be patient → procrastinates more.

*Golden eggs?*

- Illiquid assets (e.g., retirement accounts) act as commitment devices → explains demand for illiquidity.

*Cons?*

- Discontinuity at $D=0$; period length is arbitrary.
```

&nbsp;

### Precommitment
- **What**: Voluntary restriction of one's future options to block a predicted preference reversal {cite:p}`strotz1955myopia`.
- **Why**: Time-inconsistent preferences → the future self will defect from today's plan → today's self constrains it.
- **How**: Foresee the reversal → choose a binding or costly constraint now: locked accounts, deadlines, deposit contracts, removal of temptations (Ulysses & the sirens).

```{note} Example
:class: dropdown
Commitment savings account in the Philippines {cite:p}`ashraf2006tying`:
- Offered to 710 bank clients. Funds locked until a self-chosen date or amount.
- 202 (28.4%) opened the account.
- After 12 months: savings ⬆️ by 81 percentage points vs control (intent-to-treat).
- Women w/ survey-measured present bias were more likely to open the account.
```

```{attention} Q&A
:class: dropdown
*Why pay to have fewer options?*

- Stable exponential preferences & no temptation → commitment adds no value.
- Hyperbolic or quasi-hyperbolic discounting → commitment blocks the predicted reversal.
- Temptation models (Gul & Pesendorfer 2001) also predict commitment demand w/o hyperbolic discounting.
- → Demand for commitment rejects the simple exponential model, but does not by itself identify hyperbolic discounting.

*Animal evidence?*

- Pigeons peck a key that removes their later access to a small-sooner reward (Ainslie 1974; Rachlin & Green 1972).

*Evidence caveat?*

- The classic self-imposed-deadline study (Ariely & Wertenbroch 2002) was retracted by *Psychological Science* in 2026. Do not use it as evidence.

*How does it relate to implementation intentions?*

- Precommitment removes options. [Implementation intentions](execution.md#implementation-intentions) pre-plan a response to a cue. Both are self-control strategies.
```

&nbsp;

## Ecological Rationality
- **What**: Accuracy of a strategy = fit between the strategy & the structure of the environment {cite:p}`simon1990invariants`.

### Fast-and-Frugal Heuristics
- **What**: Simple rules w/ explicit search, stopping & decision steps; use little information {cite:p}`gigerenzer1999simple`.
- **Why**: Real minds have limited time, knowledge & compute → [bounded rationality](foundations.md#bounded-rationality). In noisy, small-sample environments, less information can predict better.
- **How**: Specify 3 building blocks:
    1. **Search rule**: which cues, in what order.
    2. **Stopping rule**: when to stop search.
    3. **Decision rule**: how to choose from the cues found.

```{attention} Q&A
:class: dropdown
*Heuristics & biases vs ecological rationality?*

- H&B: heuristics → errors vs a normative benchmark (coherence).
- ABC group: heuristics → accurate in the right environment (correspondence, out-of-sample accuracy).
- Public debate: Kahneman & Tversky vs Gigerenzer (1996).

*Why can less information be better?*

- Bias–variance: few-param heuristics have high bias & low variance → win w/ small samples & noisy cues {cite:p}`gigerenzer2009homo`.
- → [Bias-variance tradeoff](../ml/misc.md#bias-variance-tradeoff).

*Do people use them?*

- Mixed. More use when information is costly or must come from memory. Less use when all cues are free & displayed.

*Other examples?*

- 1/N portfolio: equal split across $N$ assets. Often matches or beats optimized mean-variance portfolios out of sample.
- Fast-and-frugal trees: few yes/no questions for medical triage.
```

&nbsp;

#### Recognition Heuristic
- **What**: If one of 2 objects is recognized & the other not → infer the recognized one has the higher criterion value {cite:p}`goldstein2002models`.
- **Why**: Recognition is cheap & often correlates w/ the criterion (via mentions in the environment) → partial ignorance becomes information.
- **How**: Recognize A, not B → choose A → stop. Both or neither recognized → use other knowledge or guess.

```{attention} Q&A
:class: dropdown
*Less-is-more effect?*

- Recognition validity $\alpha_r$ > knowledge validity $\beta_k$ → accuracy can peak at intermediate recognition → knowing more objects can reduce accuracy.
    - $\alpha_r$: P(correct) when exactly 1 object is recognized.
    - $\beta_k$: P(correct) when both are recognized.
- US students: about as accurate, or more, on German-city pairs as on US-city pairs.

*When does it fail?*

- Recognition uncorrelated w/ the criterion → validity ≈ 0.5 → no better than chance.

*Is it non-compensatory?*

- Contested. Many people combine recognition w/ other cues instead of stopping.
```

&nbsp;

#### Take-the-Best
- **What**: Lexicographic rule: search cues by validity; decide on the first cue that discriminates {cite:p}`gigerenzer1996reasoning`.
- **Why**: Tests whether one-reason decisions can match linear models that weigh & add all cues.
- **How**:
    1. Recognition step (if only 1 object is recognized → choose it).
    2. Order cues by validity.
    3. Check the best cue. Discriminates → choose. Else → next cue.
    4. No cue discriminates → guess.

```{note} Example
:class: dropdown
Which city has more inhabitants: Heidelberg or Bonn?
- Environment: 83 German cities > 100,000 inhabitants; 9 binary cues (e.g., national capital, Bundesliga team).
- Simulation: Take-the-Best matched or beat multiple regression & other strategies while using fewer cues.
- Out of sample (20 environments, train on half, test on half): Take-the-Best had the highest accuracy (71%) of the 4 strategies tested, incl. multiple regression {cite:p}`gigerenzer1999simple`.
```

```{attention} Q&A
:class: dropdown
*Why can ignoring cues work?*

- Non-compensatory environment: each cue weight > sum of all later weights → Take-the-Best = the best linear model.
- Small samples → cue-weight estimates are noisy → ignoring them reduces variance.

*When does it fail?*

- Compensatory environment: many cues w/ similar validity → tallying or regression wins.

*How does it relate to ML?*

- Take-the-Best = a decision list w/ cue order by estimated validity: an extreme-sparsity, high-bias model.
```

&nbsp;

## Choice Dynamics

### Hick-Hyman Law
- **What**: Choice reaction time (RT) grows linearly w/ stimulus information in bits {cite:p}`hick1952on`.
- **Why**: Links RT to information theory → hypothesis of a constant processing rate (bits/s).
- **How**: Each halving of uncertainty costs a fixed time → RT ∝ log #alternatives, or ∝ entropy for unequal probabilities.

```{note} Math
:class: dropdown
Notations:
- Params:
    - $b_0$: Intercept (s).
    - $b_1$: Slope (s/bit) = inverse processing rate.
- Misc:
    - $N$: #equally likely alternatives.
    - $H$: Stimulus [entropy](../math/info.md#entropy) in bits.
    - $S_t$: Stimulus on trial $t$.

Model:

Hick (1952), fitted w/ a negligible intercept:

$$
RT=b_1\log_2(N+1)
$$

- $+1$: extra alternative "no stimulus yet" ← uncertainty about stimulus onset.

Hyman (1953) {cite:p}`hyman1953stimulus`:

$$
RT=b_0+b_1H,\qquad H=-\sum_k p_k\log_2 p_k
$$

- Equally likely alternatives → $H=\log_2 N$.
- Sequential dependence (stimulus probability depends on the previous stimulus) → use the conditional entropy $H(S_t\mid S_{t-1})$, not the marginal $H$.
```

```{attention} Q&A
:class: dropdown
*Hick vs Hyman?*

- Hick: varied $N$ → RT ∝ $\log(N+1)$.
- Hyman: varied $N$, stimulus probabilities & dependence on the previous stimulus → RT tracks information ($H$, or $H(S_t\mid S_{t-1})$ for sequential dependence), not $N$ → information, not count, sets RT.

*Exceptions?*

- Highly compatible stimulus–response mappings (e.g., press the finger that vibrates) → slope near 0 (Leonard 1959).
- Practice → slope ⬇️.

*Process account?*

- Sequential-sampling models: more alternatives → more evidence needed for the same accuracy → RT grows w/ $\log N$-like curve.

*How does it differ from Fitts' law?*

- Hick: decision time vs #alternatives. [Fitts' law](execution.md#fitts-law): movement time vs target difficulty. Both log-linear.

*UI design?*

- More menu items → slower choice, but sublinear. Familiarity & visual search often dominate.
```

&nbsp;

### Speed-Accuracy Tradeoff
- **What**: Faster responses → lower accuracy; slower → higher, within the same task {cite:p}`wickelgren1977speedaccuracy`.
- **Why**: Every decision from noisy evidence trades time for information → RT alone or accuracy alone is ambiguous.
- **How**: Decision maker sets a criterion: how much evidence before a response.
    - High criterion → slow & accurate.
    - Low criterion → fast & error-prone.

```{attention} Q&A
:class: dropdown
*Why does it matter for measurement?*

- Condition A faster than B → A may use a lower criterion, not faster processing {cite:p}`heitz2014speedaccuracy`.
- Fix: measure the full speed–accuracy function, or fit a [DDM](#drift-diffusion-model) to separate drift (quality) from threshold (caution).

*How is it measured?*

- Response-signal (deadline) method: force a response at different lags → accuracy vs time curve.
- Curve: chance until an intercept → rises → asymptote.

*Optimal criterion?*

- Maximize reward rate → optimal threshold depends on drift, noise, inter-trial interval & error penalties.
- Many people set thresholds higher (more cautious) than reward-rate optimal.

*How does it relate to ML?*

- Anytime inference & early-exit networks: compute budget vs accuracy, w/ a confidence threshold as the criterion.
```

&nbsp;

### Drift-Diffusion Model
- **What**: 2-choice decision as noisy evidence accumulation to 1 of 2 bounds {cite:p}`ratcliff1978theory,ratcliff2008diffusion`.
- **Why**: One model explains choice probabilities, full RT distributions (right skew), correct vs error RTs & the speed–accuracy tradeoff. Splits behavior into latent components.
- **How**:
    1. Start at $z$ between bounds $0$ & $a$.
    2. Each moment: add drift $\mu$ (evidence quality) + Gaussian noise.
    3. Hit $a$ → choice 1. Hit $0$ → choice 2.
    4. RT = decision time + $t_0$.
    - $\mu$ ↔ stimulus difficulty or ability. $a$ ↔ caution. $z$ ↔ prior or payoff bias. $t_0$ ↔ encoding & motor time.

```{note} Math
:class: dropdown
Notations:
- Params:
    - $a$: Boundary separation.
    - $z\in(0,a)$: Start point.
    - $s$: Noise scale (scaling param; fixed by convention).
- Misc:
    - $W_t$: Standard Wiener process.
    - $T_d$: Decision time; $RT=T_d+t_0$.

Model:

$$
dX_t=\mu\,dt+s\,dW_t,\qquad X_0=z,\qquad \text{stop when } X_t\in\{0,a\}
$$

Unbiased start ($z=a/2$):

$$
P(\text{hit }a)=\frac{1}{1+e^{-\mu a/s^{2}}},
\qquad
\mathbb{E}[T_d]=\frac{a}{2\mu}\tanh\!\left(\frac{\mu a}{2s^{2}}\right)
$$

- $a$ ⬆️ → accuracy ⬆️ & RT ⬆️ → speed–accuracy tradeoff in 1 param.
- Full model adds across-trial variability in $\mu$, $z$ & $t_0$.
```

````{important} Code
:class: dropdown
```python
import numpy as np

class DriftDiffusionModel:
    def __init__(self, mu=1.0, a=2.0, z=None, s=1.0, t0=0.3, dt=1e-3):
        self.mu, self.a, self.s, self.t0, self.dt = mu, a, s, t0, dt
        self.z = a / 2 if z is None else z  ## unbiased start = midpoint

    def __call__(self, n_trials, seed=0):
        rng = np.random.default_rng(seed)
        x = np.full(n_trials, self.z)
        t = np.zeros(n_trials)
        upper = np.zeros(n_trials, dtype=bool)
        active = np.ones(n_trials, dtype=bool)
        while active.any():
            ## Euler-Maruyama step: drift*dt + noise with variance s^2*dt
            x[active] += self.mu * self.dt + self.s * np.sqrt(self.dt) * rng.standard_normal(active.sum())
            t[active] += self.dt
            hit_up, hit_lo = active & (x >= self.a), active & (x <= 0)
            upper |= hit_up
            active &= ~(hit_up | hit_lo)
        return upper, t + self.t0  ## RT = decision time + non-decision time

## Example
upper, rt = DriftDiffusionModel()(5000)
print(upper.mean())                      ## ~0.88 (closed form 1/(1+e^-2) = 0.881)
print(rt.mean())                         ## ~1.09 (closed form 0.3 + tanh(1) = 1.06; Euler step adds slight bias)
print(np.median(rt) < rt.mean())         ## True -> right-skewed RT distribution
print(rt[upper].mean(), rt[~upper].mean())  ## ~equal: pure DDM w/ z=a/2 predicts equal correct & error RTs
```
````

```{attention} Q&A
:class: dropdown
*Why is it optimal?*

- 2 simple hypotheses + i.i.d. evidence → log-likelihood ratio = random walk → DDM = continuous-time SPRT (sequential probability ratio test).
- SPRT minimizes expected sample size for given error rates {cite:p}`wald1948optimum,bogacz2006physics` → DDM is the fastest decision rule for a given accuracy.

*Why right-skewed RTs?*

- First-passage times: some paths wander long before a bound → long right tail.
- Harder stimuli → tail stretches more than the leading edge.

*What does the pure model get wrong?*

- Predicts equal correct & error RTs (unbiased start).
- Data: slow errors (hard, accuracy-stressed tasks) & fast errors (easy, speed-stressed tasks).
- Fix: across-trial drift variability → slow errors. Start-point variability → fast errors.

*Neural evidence?*

- Monkey random-dot motion: parietal & frontal neurons ramp to a threshold before saccade choice (Gold & Shadlen 2007 review).
- Contested: single-trial ramping vs discrete steps (Latimer et al. 2015).

*How does it relate to SDT?*

- [SDT](perception.md#signal-detection-theory) = fixed sample size. DDM = sample until a bound. Fixed-time DDM → SDT.

*How does it relate to ML?*

- Early-exit classifiers: accumulate evidence, stop when the log-odds crosses a threshold.
- Multi-choice → race models, e.g., [LBA](#linear-ballistic-accumulator).
```

&nbsp;

#### Attentional Drift-Diffusion Model
- **What**: DDM for value-based choice where the drift favors the currently fixated option {cite:p}`krajbich2010visual`.
- **Why**: Eyes move between items during a choice. Longer looking → higher choice probability. The standard DDM has no role for gaze.
- **How**:
    1. Track the current fixation (left or right).
    2. Drift = value of the fixated item − $\theta$ × value of the other item.
    3. $\theta<1$ → unfixated item discounted → gaze biases the accumulation.

```{note} Math
:class: dropdown
Notations:
- Params:
    - $d$: Drift scale (per ms).
    - $\theta\in[0,1]$: Discount on the unfixated item.
    - $\sigma$: Noise SD (per ms).
- Misc:
    - $r_L,r_R$: Value (liking rating) of the left / right item.
    - $\epsilon_t\sim\mathcal{N}(0,\sigma^2)$: Noise.

Model ($X_t$ = evidence for left; bounds $\pm1$):

$$
X_t=X_{t-1}+\begin{cases}d\,(r_L-\theta\,r_R), & \text{fixating left}\\-d\,(r_R-\theta\,r_L), & \text{fixating right}\end{cases}+\epsilon_t
$$

- Best fit: $d=0.0002\ \text{ms}^{-1}$, $\theta=0.3$, $\sigma=0.02$.
- $\theta=1$ → standard DDM; gaze has no effect.
```

```{attention} Q&A
:class: dropdown
*Confirmed predictions?*

- Last-fixation bias: the item looked at last is chosen more often, at equal values.
- Total-looking bias: more looking time → higher choice probability.

*Causal?*

- Partly. Exogenous control of exposure time biases choice. Preference also drives gaze (gaze cascade) → direction contested.

*What does $\theta=0.3$ mean?*

- Unfixated item counts ≈30% → attention acts as a multiplicative gain on value → cf. [biased competition](attention.md#biased-competition).
```

&nbsp;

### Linear Ballistic Accumulator
- **What**: Race of independent, noise-free linear accumulators w/ random start points & drift rates {cite:p}`brown2008simplest`.
- **Why**: DDM needs within-trial noise; its first-passage densities are infinite series. LBA has simple closed-form RT densities & extends directly to $N>2$ choices.
- **How**:
    1. One accumulator per option.
    2. Each trial: start point ~ uniform; drift ~ normal.
    3. Rise linearly (no within-trial noise) to threshold $b$.
    4. First to $b$ wins. RT = winner's time + $t_0$.

```{note} Math
:class: dropdown
Notations:
- Params:
    - $b$: Threshold.
    - $c$: Start-point range (LBA's $A$; renamed to avoid a clash w/ the reward amount $A$).
    - $\mu_k$: Mean drift of accumulator $k$.
    - $s$: Across-trial drift SD.
- Misc:
    - $u_k$: Start point of accumulator $k$.
    - $d_k$: Drift of accumulator $k$ on the trial.

Model:

$$
u_k\sim\mathcal{U}[0,c],\qquad d_k\sim\mathcal{N}(\mu_k,s^2),\qquad T_k=\begin{cases}\dfrac{b-u_k}{d_k}, & d_k>0\\\infty, & d_k\leq0\end{cases},\qquad RT=\min_k T_k+t_0
$$

- Choice = $\arg\min_k T_k$.
- $b-c$ ⬆️ → caution ⬆️ → slower & more accurate.
- $d_k\leq0$ → accumulator never reaches $b$ → $T_k=\infty$. All $d_k\leq0$ → no response on that trial.
```

```{attention} Q&A
:class: dropdown
*Where does variability come from?*

- Only across trials (start & drift). No moment-to-moment noise.
- → Standard RT data do not require within-trial noise.

*DDM vs LBA?*

- Both fit standard 2-choice data well; params map: drift ↔ quality, threshold ↔ caution, $t_0$ ↔ non-decision time.
- Choose by need: LBA for many options & fast likelihoods; DDM for optimality analysis & within-trial dynamics.

*Cons?*

- Ballistic accumulation is not plausible as a neural process.
- Cannot model changes of mind within a trial.
```

&nbsp;

### Context Effects in Choice
- **What**: Choice share between 2 options changes when a 3rd option is added.
- **Why**: Simple scalable models (Luce choice rule, multinomial logit) predict context independence → these effects reveal comparative, attribute-wise processing.
- **How**: Options compared attribute by attribute w/ each other → relations (dominance, middle position, similarity) shift preference.

```{note} Math
:class: dropdown
Notations:
- Misc:
    - $P(o\mid\mathcal{S})$: Probability of choosing option $o$ from set $\mathcal{S}$.

Definitions (options $o_A$, $o_B$, added option $o_C$):
- **Regularity**: $P(o_A\mid\{o_A,o_B\})\geq P(o_A\mid\{o_A,o_B,o_C\})$ → adding an option never increases a share.
- **IIA** (independence of irrelevant alternatives): $\frac{P(o_A\mid\mathcal{S})}{P(o_B\mid\mathcal{S})}$ is the same for every $\mathcal{S}\ni o_A,o_B$.
```

```{dropdown} Table: Context Effects
| Effect | Added option $o_C$ | Result | Violates |
|:--|:--|:--|:--|
| Attraction (decoy) | Dominated by $o_A$, not by $o_B$ | $o_A$ share ⬆️ | Regularity |
| Compromise | Extreme beyond $o_B$ → $o_B$ in the middle | $o_B$ share ⬆️ | IIA |
| Similarity | Similar to $o_A$ | $o_A$ loses more share than $o_B$ | IIA |
```

```{attention} Q&A
:class: dropdown
*Why do they matter for models?*

- They rule out simple scalable models → need models w/ attention shifts & comparison between options (multialternative decision field theory, multiattribute LBA).

*Only for consumer goods?*

- No. All 3 appear in perceptual choices (e.g., rectangle areas) → general comparison process.

*Origin of the similarity effect?*

- Elimination by aspects: choose an attribute, remove options w/o it, repeat → similar options share aspects → they split their share {cite:p}`tversky1972elimination`.

*How does this relate to ML?*

- Softmax over independent scores = multinomial logit → obeys IIA → cannot produce these effects.
- Recommenders that must model context effects need set-dependent scores (e.g., attention over the choice set).
```

&nbsp;

#### Decoy Effect
- **What**: An option dominated by target A, but not by competitor B, increases A's choice share {cite:p}`huber1982adding`.
- **Why**: Violates regularity: a new option should never increase an existing option's share.
- **How**: Decoy makes A's dominance easy to see → A gains a reason & attention. B has no such comparison.

```{attention} Q&A
:class: dropdown
*How general is it?*

- Contested. Strong w/ numeric attribute tables. Weak or absent when attributes are perceptual or described in words {cite:p}`frederick2014limits`.

*Use?*

- Pricing tiers: a slightly worse, same-price tier makes the target tier look better.
```

&nbsp;

#### Compromise Effect
- **What**: An option gains share when it becomes the middle option of the set {cite:p}`simonson1989choice`.
- **Why**: Extremeness aversion → the middle option is the easiest to justify.
- **How**: Add an extreme option beyond B → B becomes the middle → B's share ⬆️.

```{attention} Q&A
:class: dropdown
*Reason-based?*

- Yes. Effect ⬆️ when people expect to justify their choice to others.

*Loss-aversion account?*

- Middle option has small losses on each attribute relative to the others → extremeness aversion = loss aversion over attributes.
```

&nbsp;

### Choice Overload
- **What**: Under some conditions, large option sets → lower choice likelihood, satisfaction or motivation {cite:p}`iyengar2000when`.
- **Why**: Contradicts "more options never hurt": a larger set weakly dominates a subset.
- **How**: More options → more comparison effort, more anticipated regret, more preference uncertainty → defer the choice or regret it.

```{note} Example
:class: dropdown
Jam tasting booth (24 vs 6 jams):
- Passers-by who stopped: 60% (145/242) w/ 24 jams vs 40% (104/260) w/ 6.
- Stoppers who bought: 3% (4/145) w/ 24 vs ≈30% (31/104) w/ 6.
```

```{attention} Q&A
:class: dropdown
*Is it real?*

- Contested {cite:p}`scheibehenne2010can,chernev2015choice`.
- Scheibehenne et al. (2010): 63 conditions, 50 experiments, N = 5,036 → mean effect ≈ 0 ($D=0.02$), large variance between studies.
- Chernev et al. (2015): 99 observations, N = 7,202 → reliable effect under 4 moderators: choice-set complexity, decision-task difficulty, preference uncertainty, effort-minimizing goal.
- → Conditional effect, not a general law.

*How does it relate to Hick-Hyman?*

- [Hick-Hyman](#hick-hyman-law): decision *time* grows w/ $\log N$. Choice overload: *motivation & satisfaction* fall. Different outcomes.

*Maximizers vs satisficers?*

- Maximizers (search for the best) report more regret & lower satisfaction than satisficers (Schwartz et al. 2002).
- Satisficing → [bounded rationality](foundations.md#bounded-rationality).
```

&nbsp;
