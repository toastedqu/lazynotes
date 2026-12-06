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
# Perception
Physical energy → sensation → inferred, organized, recognized world → action.
Attention failures → [attention](attention.md). Perceptual learning → [learning](learning.md#perceptual-learning).

Notations:
- $I$: Physical stimulus intensity.
- $\Delta I$: Difference threshold (JND) at intensity $I$.
- $S$: Sensation magnitude.
- $H$: Hit rate $P(\text{"yes"}\mid\text{signal})$.
- $F$: False-alarm rate $P(\text{"yes"}\mid\text{noise})$.
- $d'$: Sensitivity: separation of signal & noise means, in noise-SD units.
- $\Phi$: Standard normal CDF.
- $z=\Phi^{-1}$: Standard normal quantile.
- $s$: Distal world state (e.g., true size, true location).
- $x$: Noisy sensory measurement of $s$.

Overrides of global notation: $I$, $S$, $H$, $F$ are scalars, not matrices or random variables.

&nbsp;

## Psychophysics
- **What**: Quantitative relation between physical stimuli & sensations or judgments.

### Sensory Threshold
- **What**: Stimulus level at which detection or discrimination reaches a criterion rate.
    - **Absolute threshold**: weakest detectable stimulus.
    - **Difference threshold / JND**: smallest detectable change $\Delta I$.
- **Why**: Measure sensitivity in physical units → compare senses, people, conditions.
- **How**:
    1. Present stimuli near the expected threshold: method of limits, adjustment, or constant stimuli.
    2. Record yes/no or forced-choice responses.
    3. Fit the [psychometric function](#psychometric-function) → read off the criterion point (e.g., 50% yes/no, 75% 2AFC).

```{attention} Q&A
:class: dropdown
*Is a threshold a sharp boundary?*

- No. Detection probability rises smoothly with intensity ← internal noise.
- → Threshold = convention: one point on the psychometric function.

*Does a yes/no threshold measure pure sensitivity?*

- No. It mixes sensitivity & willingness to say "yes".
- → [SDT](#signal-detection-theory) separates the two.

*Why 75% for 2AFC, not 50%?*

- Chance in 2AFC = 50% → 75% = midpoint between chance & perfect.

*Absolute vs difference threshold?*

- Absolute = discrimination from zero (or from background).
- Difference threshold scales with the reference → [Weber's law](#webers-law).

*Subliminal = below threshold?*

- Depends on the threshold. Subjective threshold (report "saw nothing") ≠ objective threshold (forced choice at chance).
- Forced-choice accuracy can exceed chance below the subjective threshold → perception w/o report → consciousness theories (AC notes).
```

&nbsp;

### Weber's Law
- **What**: JND ∝ reference intensity: constant Weber fraction $\Delta I/I$. {cite:p}`weber1834de`
- **Why**: Sensitivity to *relative* change → one code covers many orders of magnitude.
- **How**: Internal noise grows ∝ magnitude → a constant *ratio* is needed to tell two stimuli apart.

```{note} Math
:class: dropdown
Notations:
- Misc:
    - $k$: Weber fraction.
    - $I_n$: Intensity equivalent of internal noise.

Law:

$$
\frac{\Delta I}{I}=k
$$

Generalized (fits low intensities):

$$
\Delta I=k\,(I+I_n)
$$

- $I\gg I_n$ → pure Weber.
- $I\to0$ → $\Delta I\to kI_n$ → noise floor dominates.
```

```{note} Example
:class: dropdown
Hypothetical lifted weights with $k=0.02$:
- 100 g reference → JND = 2 g → 102 g reaches the discrimination criterion (e.g., 75% correct).
- 1000 g reference → JND = 20 g → 1002 g falls far below criterion (near-chance discrimination, not "identical").
```

```{attention} Q&A
:class: dropdown
*Where does it fail?*

- Low intensities: Weber fraction ⬆️ ← noise floor (generalized form fixes it).
- Pure-tone intensity discrimination: fraction ⬇️ slowly as level ⬆️ ("near-miss" to Weber's law).

*Which mechanism produces it?*

- Two candidates, same discrimination data:
    - Log-compressed code + constant noise.
    - Linear code + noise SD ∝ magnitude (scalar variability).
- → Discrimination data alone cannot separate them.

*Why is it adaptive?*

- Illumination change scales all luminances by one factor → ratios stay constant → ratios carry the object property (reflectance) → [lightness constancy](#perceptual-constancy).

*Does it hold beyond sensory magnitudes?*

- Yes. Numerosity: discrimination depends on ratio → [approximate number system](representation.md#approximate-number-system).
- Interval timing: timing error ∝ interval length (scalar timing).

*How does this relate to ML features?*

- Log-amplitude (dB) & log-mel audio features: equal ratios → equal steps. Same compression idea.
```

&nbsp;

### Fechner's Law
- **What**: Sensation ∝ log of intensity above absolute threshold. {cite:p}`fechner1860elemente`
- **Why**: Turn Weber's law (a discrimination law) into a scale of sensation magnitude → first quantitative mind–matter law → founding move of psychophysics.
- **How**: Count JNDs above absolute threshold → treat each JND as one equal unit of sensation.

```{note} Math
:class: dropdown
Notations:
- Misc:
    - $I_0$: Absolute threshold.
    - $K$: Scale constant.

Law:

$$
S=K\ln\frac{I}{I_0}
$$

- $I=I_0$ → $S=0$.
- Multiply $I$ by a constant factor → add a constant to $S$.
```

```{tip} Derivation
:class: dropdown
*How does Weber's law become a log law?*

1. Weber: $\Delta I=kI$.
2. Fechner's assumption: every JND = same sensation step $\Delta S=c$.
3. Ratio: $\frac{\Delta S}{\Delta I}=\frac{c}{kI}$ → treat as differential: $dS=\frac{c}{k}\frac{dI}{I}$.
4. Integrate: $S=\frac{c}{k}\ln I+C$.
5. Set $S=0$ at $I=I_0$ → $S=K\ln(I/I_0)$, $K=c/k$.
```

```{attention} Q&A
:class: dropdown
*Which step is weak?*

- Step 2: "equal JND = equal sensation step". Discrimination data cannot test it.
- Replace it with "sensation step ∝ current sensation" (Ekman's law) → power law, not log → [Stevens' power law](#stevens-power-law).

*Fechner vs Stevens: which is right?*

- Both are consistent with Weber's law. They differ in the assumption about JND size in sensation units & in method (indirect JND counting vs direct magnitude estimation).
- → No measurement-free answer; the "sensation scale" depends on the scaling method.

*Why does it matter historically?*

- First claim that mental magnitude is measurable → experimental psychology starts here.
```

&nbsp;

### Stevens' Power Law
- **What**: Sensation magnitude = power function of intensity. {cite:p}`stevens1957on`
- **Why**: Fechner's JND-counting is indirect; direct magnitude ratings follow a power, not a log.
- **How**:
    1. **Magnitude estimation**: assign numbers ∝ perceived magnitude (e.g., standard = 10).
    2. Plot $\log S$ vs $\log I$ → straight line → slope = exponent.
    3. Exponent $<1$ → compressive. Exponent $>1$ → expansive.

```{note} Math
:class: dropdown
Notations:
- Misc:
    - $a$: Modality-specific exponent.
    - $c$: Scale constant.

Law:

$$
S=c\,I^{a}\quad\Leftrightarrow\quad\log S=\log c+a\log I
$$

- Equal stimulus *ratios* → equal sensation *ratios* (Fechner: equal sensation *differences*).
```

```{dropdown} Table: Classic exponents
| Continuum | Exponent | Condition |
|:--|:--|:--|
| Brightness | 0.33 | 5° target, dark-adapted eye |
| Length | 1.0 | Projected line |
| Heaviness | 1.45 | Lifted weights |
| Electric shock | 3.5 | Current through fingers |
```

```{attention} Q&A
:class: dropdown
*How is the law internally consistent?*

- Cross-modality matching: match loudness to brightness directly (no numbers) → log–log slope = ratio of the two exponents, as predicted.

*Criticisms?*

- Exponent depends on method: stimulus range, choice of standard, number-use biases.
- Number use is itself compressive → the response scale distorts the "sensation" scale.

*How do Fechner & Stevens connect?*

- Weber ($\Delta I\propto I$) + Ekman ($\Delta S\propto S$) → $dS/S=a\,dI/I$ → $\log S=a\log I+C$ → power law.

*Where does the 1/3 exponent show up in practice?*

- CIELAB lightness: $L^*\propto Y^{1/3}$ (plus a small linear segment near black) → approximately perceptually uniform lightness.
```

&nbsp;

### Psychometric Function
- **What**: Response probability (e.g., "yes", correct) vs stimulus level. {cite:p}`wichmann2001psychometric`
- **Why**: Estimate threshold & slope from all trials; make guess & lapse rates explicit.
- **How**:
    1. Choose stimulus levels in advance (constant stimuli) or adapt them trial by trial (staircase).
    2. Record binary responses.
    3. Fit a sigmoid by maximum likelihood → location = threshold, slope = precision.

```{note} Math
:class: dropdown
Notations:
- Params:
    - $\alpha$: Location (threshold).
    - $\beta$: Slope.
    - $\gamma$: Guess rate (lower asymptote).
    - $\lambda$: Lapse rate ($1-\lambda$ = upper asymptote).
- Misc:
    - $G$: Sigmoid CDF (cumulative Gaussian, logistic, Weibull).

Model:

$$
\psi(I)=\gamma+(1-\gamma-\lambda)\,G(I;\alpha,\beta)
$$

- Yes/no: $\gamma\approx$ false-alarm rate. $n$-AFC: $\gamma=1/n$.
- 2AFC under equal-variance SDT: $P_\text{correct}=\Phi(d'/\sqrt2)$.
```

```{attention} Q&A
:class: dropdown
*Why model the lapse rate?*

- Observers miss easy trials (blinks, attention lapses).
- Fix $\lambda=0$ → fit bends to explain those errors → biased threshold & slope.

*Where do adaptive staircases converge?*

- 1-up/2-down → $p^2=0.5$ → $p\approx70.7\%$.
- 1-up/3-down → $p^3=0.5$ → $p\approx79.4\%$.

*What does the slope mean?*

- Cumulative Gaussian $G$ → slope ∝ $1/\sigma$ of internal noise → steeper = less noise.

*Yes/no vs forced choice?*

- Yes/no function shifts with the criterion → mixes sensitivity & bias.
- Forced choice: an unbiased observer picks the stronger interval → less bias-prone.

*How does this relate to ML?*

- ≈ logistic regression of response on stimulus level, with floor $\gamma$ & ceiling $1-\lambda$.

*How does this relate to RT models?*

- [Drift-diffusion model](decision.md#drift-diffusion-model) predicts the psychometric & RT functions jointly from one drift rate.
```

&nbsp;

### Signal Detection Theory
- **What**: Detection as a decision on a noisy internal signal: sensitivity ($d'$) separate from criterion ($c$). {cite:p}`green1966signal`
- **Why**: Hit rate alone confounds "perceives better" with "says yes more often".
- **How**:
    1. Each trial → one internal evidence sample. Noise & signal+noise distributions overlap.
    2. Observer says "yes" iff evidence > criterion.
    3. Hit & false-alarm rates → infer separation ($d'$) & criterion ($c$).

```{note} Math
:class: dropdown
Notations:
- Misc:
    - $c$: Criterion relative to the midpoint of the two means.
    - $\beta$: Likelihood ratio at the criterion.

Model (equal-variance Gaussian): noise $\sim\mathcal{N}(0,1)$, signal $\sim\mathcal{N}(d',1)$.

$$
d'=z(H)-z(F)
\qquad
c=-\frac{z(H)+z(F)}{2}
\qquad
\ln\beta=c\,d'
$$

- $c>0$ → conservative (fewer "yes"). $c<0$ → liberal.
- Optimal criterion (expected payoff): $\beta^*=\frac{P(\text{noise})}{P(\text{signal})}\cdot\frac{V_\text{CR}+C_\text{FA}}{V_\text{H}+C_\text{M}}$.
    - $V_\text{CR}$, $V_\text{H}$: Value of a correct rejection / hit.
    - $C_\text{FA}$, $C_\text{M}$: Cost of a false alarm / miss.
```

```{dropdown} Table: Outcomes
| | Respond "yes" | Respond "no" |
|:--|:--|:--|
| Signal present | Hit ($H$) | Miss ($1-H$) |
| Signal absent | False alarm ($F$) | Correct rejection ($1-F$) |
```

````{important} Code
:class: dropdown
```python
import math
from statistics import NormalDist

class SDT:
    def __init__(self, hits, misses, fas, crs, correct=True):
        ## log-linear correction: +0.5 per count keeps rates off 0 & 1 -> finite z
        a = 0.5 if correct else 0.0
        self.H = (hits + a) / (hits + misses + 2 * a)
        self.F = (fas + a) / (fas + crs + 2 * a)

    def __call__(self):
        z = NormalDist().inv_cdf
        zH, zF = z(self.H), z(self.F)
        d = zH - zF                              ## mean separation in noise-SD units
        c = -(zH + zF) / 2                       ## criterion vs midpoint; > 0 = conservative
        beta = math.exp(c * d)                   ## likelihood ratio at the criterion
        auc = NormalDist().cdf(d / math.sqrt(2)) ## = unbiased 2AFC accuracy
        return d, c, beta, auc

## Example: H = 0.9, F = 0.3 -> good sensitivity, liberal bias
d, c, beta, auc = SDT(90, 10, 30, 70, correct=False)()
print(round(d, 2), round(c, 2), round(beta, 2), round(auc, 2))  ## 1.81 -0.38 0.5 0.9
```
````

```{attention} Q&A
:class: dropdown
*Why not use percent correct?*

- Yes/no: percent correct changes with criterion & base rate at fixed $d'$.
- Balanced 2AFC (equal variance, unbiased observer): $P_\text{correct}=\Phi(d'/\sqrt2)$ → criterion-resistant, so percent correct is usable there.

*What moves the criterion but not $d'$?*

- Base rates, payoffs, instructions → $c$ shifts.
- Stimulus strength, noise, attention → $d'$ shifts.
- Normative criterion = [Bayesian decision theory](../math/prob/bayes.md#bayesian-decision-theory) with a 0/1 action.

*Assumptions?*

- Gaussian evidence. Equal variances (test with the [z-ROC slope](#roc-curve)). Stable criterion across trials.

*What if $H=1$ or $F=0$?*

- $z=\pm\infty$ → add 0.5 to each count & 1 to each trial total (log-linear correction) {cite:p}`hautus1995corrections`.

*How does it differ from classical threshold theory?*

- High-threshold theory: detect all-or-none above threshold, guess below → linear ROC.
- Perceptual data give curved ROCs → SDT fits better.

*Where else does SDT apply?*

- Recognition memory (old/new) → [dual-process recognition](memory.md#dual-process-recognition).
- Confidence about one's own decisions (type-2 SDT) → [metacognitive sensitivity](execution.md#metacognitive-sensitivity).
- Diagnosis, eyewitness lineups, alarms.

*How does this relate to ML?*

- Binary classifier with a score threshold: $d'$ ≈ class separability of scores; $c$ ≈ decision threshold.
- Same ROC → [ROC-AUC](../ml/eval.md#roc-auc).
```

&nbsp;

#### ROC Curve
- **Name**: Receiver Operating Characteristic Curve
- **What**: $H$ vs $F$ as the criterion varies at fixed sensitivity.
- **Why**: One $(F,H)$ pair cannot test SDT's distribution assumptions → full curve can; area = bias-free sensitivity.
- **How**:
    1. Vary the criterion: payoffs, base rates, or confidence ratings (each rating cutoff = one point).
    2. Plot $(F,H)$ → curve bowed above the diagonal.
    3. Plot $(z(F),z(H))$ → straight line if evidence is Gaussian → slope & intercept.

```{note} Math
:class: dropdown
Notations:
- Misc:
    - $\mu_s$: Signal mean (noise $\sim\mathcal{N}(0,1)$).
    - $\sigma_s$: Signal SD.

z-ROC:

$$
z(H)=\frac{\mu_s}{\sigma_s}+\frac{1}{\sigma_s}\,z(F)
$$

- Equal variance ($\sigma_s=1$, $\mu_s=d'$) → slope 1: $z(H)=d'+z(F)$.

Area (equal variance):

$$
\text{AUC}=\Phi\!\left(\frac{d'}{\sqrt2}\right)=P_\text{correct}(\text{unbiased 2AFC})
$$
```

```{attention} Q&A
:class: dropdown
*What does a z-ROC slope ≠ 1 mean?*

- Unequal variances → $d'$ changes with the criterion → report a variance-corrected index ($d_a$) or the area.
- Recognition memory: slope ≈ 0.8 → debate: more variable old-item strength vs a second (recollection) process → [dual-process recognition](memory.md#dual-process-recognition).

*Why does the area equal 2AFC accuracy?*

- AUC = $P(\text{signal sample}>\text{noise sample})$ = what an unbiased 2AFC observer compares.

*Threshold theory vs SDT on the ROC?*

- High-threshold → straight-line ROC. SDT → curved ROC, linear z-ROC.

*Same as ML's ROC?*

- Same curve. ML reads it off a classifier's scores. SDT uses it to infer latent evidence distributions → [ROC-AUC](../ml/eval.md#roc-auc).
```

&nbsp;

## Perception as Inference
- **What**: Percept = best estimate of distal causes from ambiguous, noisy sensory data.

### Unconscious Inference
- **What**: Fast, automatic inference of the most likely distal cause of sensory input. {cite:p}`helmholtz1867handbuch`
- **Why**: Inverse problem: many 3D scenes → same 2D retinal image → knowledge must pick one.
- **How**:
    1. Sensory data = effect of an unknown world state.
    2. Past experience supplies assumptions (light from above, rigid objects, convex faces).
    3. Inference runs below awareness → result arrives as a perceived fact.

```{note} Example
:class: dropdown
- **Hollow-face illusion**: concave face mask → seen as convex ← "faces are convex" assumption overrides stereo depth.
- **Ames room**: trapezoidal room built to look rectangular → people in the far corner look tiny ← "rooms are rectangular" assumption.
```

```{attention} Q&A
:class: dropdown
*Why do illusions persist when you know the truth?*

- Müller-Lyer: knowing the lines are equal does not remove the illusion → inference is sealed off from beliefs → [modularity of mind](foundations.md#modularity-of-mind), [top-down effects](#top-down-effects).

*Is "inference" literal?*

- Contested. Computational-level description (what is computed) vs process claim (how) → [Marr's three levels](foundations.md#marrs-three-levels).
- Rival view: information is rich enough → no inference → [ecological approach](#ecological-approach).

*Is the percept a detailed internal copy of the scene?*

- No. Large scene changes go unnoticed → [change blindness](attention.md#change-blindness) → percept = sparse, on-demand model.

*Modern heirs?*

- [Bayesian observer](#bayesian-observer) (formal version).
- Predictive processing → consciousness theories (AC notes).

*How does this relate to ML?*

- Recognition model in the Helmholtz machine & [VAE](../dl/gen/vae.md#vae): an encoder that outputs latent causes = amortized unconscious inference.
```

&nbsp;

### Bayesian Observer
- **What**: Model of perception: posterior over world states ∝ likelihood × prior, then a loss-based decision. {cite:p}`kersten2004object`
- **Why**: Formalize unconscious inference → quantitative predictions of biases & thresholds; compare humans to an ideal.
- **How**:
    1. **Likelihood** $p(x\mid s)$: how noisy measurements arise from world state $s$.
    2. **Prior** $p(s)$: regularities of the world.
    3. Combine via [Bayes' rule](../math/prob/bayes.md#bayes-rule).
    4. Report the posterior summary that minimizes expected loss → [Bayesian decision theory](../math/prob/bayes.md#bayesian-decision-theory).

```{note} Math
:class: dropdown
Notations:
- Misc:
    - $\mu_0$: Prior mean.
    - $\sigma_0$: Prior SD.
    - $\sigma_x$: Measurement noise SD.

Posterior:

$$
p(s\mid x)\propto p(x\mid s)\,p(s)
$$

Gaussian prior & likelihood → posterior mean = reliability-weighted shrinkage:

$$
\hat s=\frac{\sigma_0^2}{\sigma_0^2+\sigma_x^2}\,x+\frac{\sigma_x^2}{\sigma_0^2+\sigma_x^2}\,\mu_0
$$

- $\sigma_x$⬆️ (weak, noisy input) → $\hat s$ pulled toward $\mu_0$.
```

```{note} Example
:class: dropdown
- **Slow-speed prior**: prior on velocity peaks at 0. Low contrast → noisier measurement → shrink toward 0 → low-contrast patterns look slower; same model explains direction illusions of moving rhombi {cite:p}`weiss2002motion`.
- **Light-from-above prior**: shaded disk lit from top → bump; flip it → dent. Assumed light source sits above, biased slightly to the left.
```

```{attention} Q&A
:class: dropdown
*Is a biased percept a suboptimal percept?*

- No. Bayes predicts bias toward the prior under uncertainty → many illusions = optimal percepts in an atypical scene.

*Where do priors come from?*

- Natural-scene statistics, evolution, experience.
- Priors adapt: haptic feedback that contradicts "light from above" shifts the assumed light direction.

*Critiques?*

- Flexibility: prior, likelihood & loss can be fit post hoc → "just-so" risk.
- Optimality claims say little about mechanism → focus on detailed observer models (see [cue combination](#cue-combination) Q&A).

*Do percepts always move toward the prior?*

- No. Some biases point *away* from the prior peak → [efficient coding](#efficient-coding-hypothesis) shapes the likelihood.

*What is ideal-observer analysis?*

- Compute the best possible performance with the same input.
- Statistical efficiency = ideal signal energy ÷ human signal energy at matched performance; equivalently $(d'_\text{human}/d'_\text{ideal})^2$ at matched signal.
- Efficiency < 1 → locates where information is lost (internal noise, suboptimal readout).

*Relation to cognition broadly?*

- Same framework for concepts, causality, language → [Bayesian models of cognition](foundations.md#bayesian-models-of-cognition).
```

&nbsp;

### Depth Perception
- **What**: Recovery of 3D distance & shape from 2D retinal images via multiple cues.
- **Why**: Projection discards depth → inverse problem; reaching & navigation need 3D layout.
- **How**:
    - **Oculomotor**: accommodation, vergence (near space only).
    - **Binocular**: retinal disparity → stereopsis.
    - **Pictorial**: occlusion, relative & familiar size, linear perspective, texture gradient, shading, aerial perspective, height in visual field.
    - **Motion**: motion parallax, optic flow, kinetic depth.
    - All cues merge → [cue combination](#cue-combination).

```{note} Example
:class: dropdown
Random-dot stereogram: each eye sees pure noise; a square region is shifted horizontally in one eye's image only.
- Monocular view → no square.
- Binocular view → square floats in depth.
- → Stereopsis can work before (& without) monocular form recognition.
```

```{attention} Q&A
:class: dropdown
*Which cues give which depth?*

- Occlusion → order only (ordinal).
- Disparity → relative depth; metric depth needs a distance estimate for scaling.
- Familiar size → absolute distance.

*Why does stereo weaken with distance?*

- Disparity of a fixed depth interval ∝ 1/distance² → far depth differences fall below disparity threshold.

*Link to illusions?*

- Misapplied depth cues → misjudged size (Ponzo, Ames room) → [size constancy](#perceptual-constancy).
```

&nbsp;

### Cue Combination
- **What**: Merge independent estimates of one property, each weighted ∝ its reliability (1/variance). {cite:p}`ernst2002humans`
- **Why**:
    - Every cue is noisy → combined estimate beats the best single cue.
    - Reliability changes (dark, blur) → fixed weights fail → reweight per situation.
- **How**:
    1. Each cue → estimate $\hat s_i$ & variance $\sigma_i^2$.
    2. Weight $w_i\propto1/\sigma_i^2$.
    3. Weighted average → variance below every single-cue variance.

```{note} Math
:class: dropdown
Notations:
- Misc:
    - $\hat s_i$: Estimate from cue $i$.
    - $\sigma_i$: Noise SD of cue $i$.
    - $w_i$: Weight of cue $i$.

Combination (independent Gaussian cues, flat prior):

$$
\hat s=\sum_i w_i\hat s_i,
\qquad
w_i=\frac{1/\sigma_i^2}{\sum_j1/\sigma_j^2},
\qquad
\sigma^2=\Big(\sum_i\frac{1}{\sigma_i^2}\Big)^{-1}
$$

- $\sigma^2$: Variance of the combined estimate; $\sigma^2\le\min_i\sigma_i^2$.
```

```{note} Example
:class: dropdown
Ernst & Banks: judge the height of a bar that is seen (stereo) & felt (haptics).
1. Measure visual-only & haptic-only discrimination thresholds.
2. Add noise to the visual display → visual reliability ⬇️.
3. Conflict trials (seen height ≠ felt height) → weight shifts from vision to touch as visual noise ⬆️.
4. Weights & combined thresholds ≈ the inverse-variance prediction.
```

````{important} Code
:class: dropdown
```python
import numpy as np

class CueCombiner:
    def __init__(self, sigmas):
        ## reliability = inverse variance
        self.r = 1 / np.asarray(sigmas, float) ** 2

    def __call__(self, estimates):
        w = self.r / self.r.sum()                 ## weights sum to 1, favor reliable cues
        s_hat = w @ np.asarray(estimates, float)
        sigma = np.sqrt(1 / self.r.sum())         ## combined SD < smallest single-cue SD
        return s_hat, sigma, w

## Example: vision (sigma=1) says 10 cm, touch (sigma=2) says 12 cm
s_hat, sigma, w = CueCombiner([1.0, 2.0])([10.0, 12.0])
print(round(s_hat, 2), round(sigma, 3), w)  ## 10.4 0.894 [0.8 0.2]
```
````

```{attention} Q&A
:class: dropdown
*How do you test optimality?*

- Measure single-cue thresholds → predict weights & combined threshold → compare with conflict & combined trials.

*Is human cue combination always optimal?*

- No. Misweighting is common; perceptual decisions show many suboptimalities → build observer models instead of testing "optimal or not" {cite:p}`rahnev2018suboptimality`.

*Assumptions?*

- Independent Gaussian noise. Unbiased cues. One common cause.
- Cues from different sources → fusion is wrong → [causal inference](#causal-inference-in-multisensory-perception).

*How does this relate to ML/engineering?*

- Inverse-variance weighting = Kalman filter measurement update = product of Gaussian experts = sensor fusion.
```

&nbsp;

#### Causal Inference in Multisensory Perception
- **What**: Infer whether cues share one cause → integrate if yes, segregate if no. {cite:p}`kording2007causal`
- **Why**: Forced fusion predicts integration at any conflict; observers fuse small conflicts & separate large ones.
- **How**:
    1. Compute posterior of a common cause from cue discrepancy & prior $p_c$.
    2. Estimate $s$ under each structure: fused (one cause) vs separate (two causes).
    3. Mix the two estimates by the posterior (model averaging).

```{note} Math
:class: dropdown
Notations:
- Misc:
    - $C\in\{1,2\}$: Number of causes.
    - $x_A$, $x_V$: Auditory / visual measurement.
    - $p_c$: Prior probability of a common cause.
    - $\hat s_{C=1}$: Fused estimate.
    - $\hat s_{A,C=2}$: Auditory-only estimate.

Posterior of a common cause:

$$
P(C{=}1\mid x_A,x_V)=\frac{p(x_A,x_V\mid C{=}1)\,p_c}{p(x_A,x_V\mid C{=}1)\,p_c+p(x_A,x_V\mid C{=}2)\,(1-p_c)}
$$

Auditory location estimate (model averaging):

$$
\hat s_A=P(C{=}1\mid x_A,x_V)\,\hat s_{C=1}+\big(1-P(C{=}1\mid x_A,x_V)\big)\,\hat s_{A,C=2}
$$
```

```{note} Example
:class: dropdown
Ventriloquism: voice heard at the puppet's mouth.
- Small audio–visual offset → common cause likely → fuse → vision dominates (more precise in space).
- Large offset or asynchrony → separate causes → no capture.
- Blur the visual stimulus heavily → sound captures the perceived visual location instead {cite:p}`alais2004ventriloquist`.
```

```{attention} Q&A
:class: dropdown
*Why not always fuse?*

- Fusing unrelated signals → biased estimates of both.

*Why partial capture at moderate discrepancy?*

- Model averaging → estimate lies between fused & separate estimates, in proportion to $P(C{=}1)$.

*Is model averaging the only readout?*

- No. Individuals differ: averaging, model selection, probability matching → [Bayes factors & model averaging](../math/prob/bayes.md#bayes-factors-model-averaging).

*Relation to other effects?*

- [McGurk effect](#mcgurk-effect) = fusion of speech cues under an inferred common cause.
```

&nbsp;

### McGurk Effect
- **What**: Auditory syllable + mismatched visible articulation → a different syllable is heard. {cite:p}`mcgurk1976hearing`
- **Why**: Speech perception is multisensory & automatic: vision changes what you *hear*.
- **How**: Auditory /ba/ + visual /ga/ → often heard /da/ → compromise consistent with both cues.

```{note} Example
:class: dropdown
- Dub audio "ba-ba" onto video of a face saying "ga-ga".
- Eyes open → many adults hear "da-da".
- Eyes closed → "ba-ba".
```

```{attention} Q&A
:class: dropdown
*Why /da/?*

- Acoustically close to /ba/; visually compatible with /ga/ (lips stay open) → best joint explanation → [cue combination](#cue-combination).

*Does knowing about it stop it?*

- No → automatic, not under belief control.

*Is it a good measure of audiovisual integration?*

- Contested. Susceptibility varies widely across people & studies; it does not predict audiovisual benefit in natural speech → use congruent words & sentences instead {cite:p}`vanengen2022audiovisual`.

*Relation to causal inference?*

- Large temporal or spatial mismatch → separate causes → effect ⬇️ → [causal inference](#causal-inference-in-multisensory-perception).
```

&nbsp;

### Efficient Coding Hypothesis
- **What**: Sensory systems encode natural inputs to maximize transmitted information under limited resources. {cite:p}`barlow1961possible`
- **Why**: Natural input is redundant (neighboring pixels correlate); neurons have limited range, noise, energy → remove redundancy → more information per spike.
- **How**:
    1. Match the code to natural-input statistics.
    2. Give more resolution to frequent input values.
    3. Remove predictable structure → decorrelated, sparse code.

```{note} Math
:class: dropdown
Notations:
- Misc:
    - $r$: Response, bounded in $[0,r_{\max}]$.
    - $p(I)$: Distribution of natural intensities.

Single unit, bounded output, small stimulus-independent output noise → maximize output entropy ≈ maximize information → histogram equalization:

$$
r(I)=r_{\max}\int_{-\infty}^{I}p(I')\,dI'
$$

- Uniform output → every resolvable response level used equally → max output entropy → ≈ max [mutual information](../math/info.md#mutual-information).
- Output noise is required: a noise-free continuous channel has infinite mutual information.
```

```{attention} Q&A
:class: dropdown
*Evidence?*

- Fly visual neurons: contrast-response curve ≈ cumulative distribution of natural contrasts.
- Oblique effect: best orientation discrimination at cardinal orientations ← cardinal edges dominate natural images.

*What does efficient coding predict for perception?*

- Discrimination best where stimuli are frequent.
- Efficient code shapes the likelihood → some biases point *away* from the prior peak ("anti-Bayesian" percepts) {cite:p}`wei2015bayesian` → refines the [Bayesian observer](#bayesian-observer).

*How does this relate to ML?*

- Sparse coding & [ICA](../ml/unsupervised.md#ica) on natural images → Gabor-like filters, like V1 & first-layer CNN filters.

*Limits?*

- Maximal information ≠ maximal usefulness → keep only task-relevant information → [information bottleneck](../math/info.md#information-bottleneck).

*Link to adaptation?*

- Code re-optimizes to current statistics → [perceptual adaptation](#perceptual-adaptation).
```

&nbsp;

## Perceptual Organization

### Gestalt Principles
- **What**: Rules that group elements into wholes; overall bias toward the simplest organization (Prägnanz). {cite:p}`wertheimer1923untersuchungen`
- **Why**: Image = unlabeled array of points → must decide which parts belong together.
- **How**:
    - **Proximity**: near elements group.
    - **Similarity**: similar color, shape, size group.
    - **Good continuation**: smooth contours continue.
    - **Closure**: gaps fill to form closed shapes.
    - **Common fate**: elements that move together group.
    - **Symmetry**: symmetric regions group & become figure.
    - Later additions: common region, element connectedness, synchrony.
    - Principles compete → strongest wins.

```{note} Example
:class: dropdown
Dot lattice:
- Horizontal spacing < vertical spacing → rows.
- Make columns alternate in color (similarity) → columns compete with rows.
```

```{attention} Q&A
:class: dropdown
*Are the principles explanations?*

- Originally descriptive, no strengths or mechanism.
- Modern grounding: grouping tracks natural-scene statistics; edge co-occurrence statistics predict human contour grouping {cite:p}`geisler2001edge`.

*Simplicity (Prägnanz) vs likelihood?*

- Historically opposed: "simplest" vs "most probable" interpretation.
- Code length $=-\log p$ ([surprisal](../math/info.md#information-surprisal)) → shortest description = most probable → the two principles converge.

*Does grouping need attention?*

- Unattended groupings often go unreported, yet still bias judgments → some grouping occurs without awareness → [inattentional blindness](attention.md#inattentional-blindness).

*How does this relate to ML?*

- Grouping ≈ segmentation by affinity (clustering pixels); common fate ≈ motion-based segmentation.
```

&nbsp;

### Figure-Ground Segregation
- **What**: Assign each border to one side → figure (shaped, in front) vs ground (shapeless, continues behind). {cite:p}`rubin1915synsoplevede`
- **Why**: Each edge has two sides; only one region owns the contour → defines object shape & depth order.
- **How**: Cues compete:
    - Smaller area, surroundedness, convexity, symmetry, lower region → figure.
    - Familiar shape → figure.
    - Balanced cues → reversals.

```{note} Example
:class: dropdown
Rubin's vase: white vase on black, or two black faces in profile on white.
- Only one is seen at a time.
- The shared contour belongs to whichever region is figure.
```

```{attention} Q&A
:class: dropdown
*Does figure-ground precede recognition?*

- Classic view: yes, a bottom-up first stage.
- Upright familiar shapes win figure status more often than inverted versions → object memory shapes figure assignment {cite:p}`peterson1994must`.

*What happens to the ground?*

- Ground seems to continue behind the figure (amodal completion); its shape is poorly remembered.

*Relation to bistability?*

- Vase/faces = bistable figure → [bistable perception](#bistable-perception).
```

&nbsp;

### Perceptual Constancy
- **What**: Stable perceived object properties despite changing retinal input.
- **Why**: Retinal image confounds the object property with viewing conditions (distance, slant, illumination) → behavior needs the object property.
- **How**: Factor out viewing conditions:
    - **Size**: retinal size × perceived distance.
    - **Shape**: retinal shape + perceived slant.
    - **Lightness**: luminance ratios relative to surround & estimated illumination.
    - **Color**: discount the estimated illuminant.

```{note} Example
:class: dropdown
- **Checker-shadow illusion**: square A (dark check, in direct light) & square B (light check, in the cylinder's shadow) are identical in luminance → B looks much lighter ← visual system discounts the shadow.
- **Moon illusion**: horizon moon looks larger than zenith moon at equal retinal size ← distance cues change perceived distance.
```

```{attention} Q&A
:class: dropdown
*Is constancy perfect?*

- No. Usually partial. Failures reveal the assumptions behind it.

*Why did people disagree about "the dress"?*

- Illumination is ambiguous → observers assume a warm vs a cool illuminant → white/gold vs blue/black {cite:p}`lafersousa2015striking`.

*Link to Weber's law?*

- Illumination scales all luminances → ratios survive → lightness from ratios → [Weber's law](#webers-law).

*How does this relate to ML?*

- Invariance to scale, color, lighting → trained by [data augmentation](../cv/image.md#data-augmentation); humans infer the viewing condition instead of only ignoring it.
```

&nbsp;

### Bistable Perception
- **What**: One unchanging stimulus → percept alternates between incompatible interpretations.
- **Why**: Stimulus fixed, experience changes → isolates the processes that build the percept & awareness.
- **How**:
    - **Ambiguous figures**: Necker cube, Rubin's vase, duck–rabbit.
    - **Binocular rivalry**: different images to the two eyes → alternation, not a blend.
    - Switches are stochastic; dominance durations are right-skewed (gamma-like).
    - Candidate mechanism: adaptation of the dominant percept + mutual inhibition + noise.

```{attention} Q&A
:class: dropdown
*Why alternate instead of average?*

- Interpretations are mutually exclusive → bimodal posterior.
- Sampling-based inference (MCMC) explores modes → gamma-like switching, patchy percepts, traveling waves in rivalry {cite:p}`gershman2012multistability` → [MCMC](../math/prob/sampling.md#mcmc).

*Can you control it?*

- Partly. Intention & attention bias switch rate & dominance, but cannot stop switching.

*Why is it central to consciousness research?*

- Constant input + changing conscious content → find correlates of content → consciousness theories (AC notes).

*How does this relate to ML?*

- A feed-forward classifier outputs one MAP answer; a sampler represents uncertainty as switching between hypotheses.
```

&nbsp;

### Top-Down Effects
- **What**: Influence of knowledge, context, expectation, or goals on perception.
- **Why**: Input often ambiguous or degraded → context resolves it.
- **How**: Higher-level hypotheses bias lower-level analysis:
    - **Context**: one ambiguous glyph read as H in "THE" & as A in "CAT".
    - **Prior knowledge**: a two-tone (Mooney) image becomes a recognizable object after you see the original.

```{attention} Q&A
:class: dropdown
*Does cognition change perception itself?*

- Contested. Many reported effects (desire, mood, action capability → hills look steeper with a heavy backpack) can come from judgment vs perception confusion, demand effects, memory, or attention shifts {cite:p}`firestone2016cognition`.

*Is attention a top-down effect on perception?*

- Attention changes which input is processed → usually counted as selection, not penetration of perception → [biased competition](attention.md#biased-competition).

*Why does the debate matter?*

- Cognitive penetrability vs encapsulated perceptual modules → [modularity of mind](foundations.md#modularity-of-mind).

*Online top-down effect vs perceptual learning?*

- Top-down: moment-to-moment. Learning: slow, durable change → [perceptual learning](learning.md#perceptual-learning).
```

&nbsp;

#### Word Superiority Effect
- **What**: Letter identified more accurately inside a word than alone or inside a nonword. {cite:p}`reicher1969perceptual`
- **Why**: Shows word knowledge improves letter perception, not only post-hoc guessing.
- **How** (Reicher–Wheeler paradigm):
    1. Flash WORD, ORWD, or D alone briefly → mask.
    2. 2AFC on the critical position: D or K? Both complete a word (WORD / WORK) → word knowledge cannot help guessing.
    3. Accuracy: word > single letter & word > nonword.

```{attention} Q&A
:class: dropdown
*Why must both alternatives form words?*

- Controls guessing: knowing "it was a word" does not favor either option.

*Do pseudowords show it?*

- Yes. Pronounceable nonwords (e.g., MAVE) also beat single letters → spelling regularities help, not only stored words.

*Mechanism?*

- Word units feed activation back to letter units → [interactive activation model](language.md#interactive-activation-model).
- Debate: top-down feedback vs feed-forward integration of letter & word evidence → both fit accuracy data.
```

&nbsp;

### Categorical Perception
- **What**: Continuous stimulus change perceived as discrete categories: equal physical steps are easier to discriminate across a boundary than within a category. {cite:p}`liberman1957discrimination`
- **Why**: Compress variation that does not change meaning → robust categories (phonemes) from variable input.
- **How**:
    1. Build a continuum: /b/ → /d/ → /g/ by varying the second-formant transition.
    2. Identification: labels switch sharply at a boundary.
    3. Discrimination (ABX): peaks at the boundary; within-category pairs near chance; discrimination ≈ predictable from labels.

```{attention} Q&A
:class: dropdown
*Is it speech-specific ("speech is special")?*

- No. Chinchillas trained on /d/ vs /t/ endpoints place the voicing boundary close to English listeners' boundary {cite:p}`kuhl1975speech` → general auditory mechanisms + learning.

*Is it truly categorical?*

- No. Sensitive measures (RT, eye movements, ratings) detect within-category differences → graded, not all-or-none.

*Consonants vs vowels?*

- Stop consonants: strongly categorical. Steady-state vowels: weaker, more continuous discrimination.

*Is it learned?*

- Partly. Infants discriminate many non-native contrasts; sensitivity to many of them declines by about the end of the first year → perceptual narrowing.

*How does this relate to ML?*

- Supervised training compresses within-class & expands between-class distances in embeddings → same warp of similarity.
```

&nbsp;

#### Color Categorical Perception
- **What**: Faster or more accurate discrimination of colors across a named category boundary than within one. {cite:p}`winawer2007russian`
- **Why**: Test of language shaping perception: Russian obligatorily splits blue into *goluboy* (light) & *siniy* (dark).
- **How**:
    1. Show three blue squares; choose which bottom square matches the top one.
    2. Russian speakers: faster when the two bottom squares straddle the goluboy/siniy boundary. English speakers: no boundary advantage.
    3. Verbal interference task → Russian advantage disappears. Spatial interference → advantage stays.

```{attention} Q&A
:class: dropdown
*Perceptual or label-driven?*

- Verbal interference removes the effect → online access to color words drives it, not a permanent warp of color space.
- → [linguistic relativity](language.md#linguistic-relativity) debate: language affects fast perceptual decisions, strength & depth contested.

*Is color categorization only linguistic?*

- No. Pre-linguistic infants show some color category effects → origin debated (language vs perceptual biology).
```

&nbsp;

## Recognition

### Object Recognition
- **What**: Identify objects despite identity-preserving variation in view, size, position, lighting, clutter. {cite:p}`dicarlo2012how`
- **Why**: One object → endless different images; different objects → similar images → need invariance & selectivity together.
- **How**: Hierarchical transformation:
    1. Local features (edges) → feature combinations → parts → object-level features.
    2. Pool over position & scale stage by stage → invariance grows.
    3. Final representation: object identities linearly separable ("untangled").

```{attention} Q&A
:class: dropdown
*How fast is it?*

- Animal/no-animal categorization of flashed photos: brain responses differ ≈150 ms after onset → first pass mostly feed-forward.

*Why not template matching?*

- One template per view, size, lighting → combinatorial explosion; fails on novel views.

*Main theories?*

- Structural descriptions → [recognition-by-components](#recognition-by-components).
- Stored views → [view-based recognition](#view-based-recognition).

*How does this relate to ML?*

- [CNNs](../cv/cnn.md#cnn) copy this hierarchy & predict visual-cortex responses well.
- Difference: ImageNet-trained CNNs rely on texture; humans rely on shape {cite:p}`geirhos2019imagenet`.
```

&nbsp;

#### Recognition-by-Components
- **What**: Recognize objects as arrangements of volumetric primitives (geons) defined by viewpoint-invariant edge properties. {cite:p}`biederman1987recognition`
- **Why**: Template matching fails under viewpoint change → need a view-invariant structural description.
- **How**:
    1. Extract edges → detect non-accidental properties: collinearity, curvature, symmetry, parallelism, cotermination.
    2. Split the object at concave regions → parts.
    3. Classify each part as one of ~36 geons (cylinder, brick, cone, ...).
    4. Match geons + spatial relations to memory.

```{note} Example
:class: dropdown
Contour deletion:
- Delete contour mid-segments (vertices intact) → geons recoverable → recognition survives.
- Delete vertices & concavities → geons not recoverable → recognition fails.
```

```{attention} Q&A
:class: dropdown
*Predictions?*

- Viewpoint invariance as long as the same geons stay visible.
- 2–3 geons suffice for fast basic-level recognition.

*Failures?*

- Within-category discrimination (faces, bird species): same geons → theory silent.
- Measured viewpoint costs for many objects → [view-based recognition](#view-based-recognition).
```

&nbsp;

#### View-Based Recognition
- **What**: Store objects as sets of 2D views; recognize by interpolating between stored views. {cite:p}`bulthoff1992psychophysical`
- **Why**: Novel views are recognized slower & less accurately, in proportion to distance from learned views → contradicts full view invariance.
- **How**:
    1. Learn an object from a few views.
    2. Novel view → compare with stored views.
    3. Views between trained views (interpolation) → better than views beyond them (extrapolation).

```{attention} Q&A
:class: dropdown
*Evidence?*

- Novel wire-like & amoeba-like objects: interpolated views recognized better than extrapolated views → 2D view interpolation, not a 3D model.

*Who won: RBC or views?*

- Both, in different domains: geon-distinct categories → near-invariant; fine within-category distinctions & novel objects → view-dependent.

*Relation to mental rotation?*

- Orientation costs resemble [mental rotation](representation.md#mental-rotation) → normalization toward a stored view.

*How does this relate to ML?*

- Radial-basis-function networks over stored views; adding views ≈ training-set augmentation.
```

&nbsp;

### Face Perception
- **What**: Processing faces for identity, expression, gaze & speech through partly separate routes. {cite:p}`bruce1986understanding`
- **Why**: Faces = homogeneous class (same parts, same layout) → identity lies in fine configural differences.
- **How**:
    1. Structural encoding → view-centered & expression-independent descriptions.
    2. Face recognition units → familiarity.
    3. Person identity nodes → semantic knowledge → name retrieval last.
    4. Expression & facial speech analysis → parallel, separate routes.

```{attention} Q&A
:class: dropdown
*What is holistic processing?*

- A face part (e.g., a nose) is recognized better inside the whole face than alone; no such gain for scrambled faces, inverted faces, or houses {cite:p}`tanaka1993parts`.

*Why "name last"?*

- People can recall who someone is but not the name; recalling a name without identity is rare → serial stages.

*Face-specific module or expertise?*

- Debate: domain-specific face system (fusiform face area) vs general expertise with any homogeneous class.

*Familiar vs unfamiliar faces?*

- Familiar faces: robust across photos. Unfamiliar face matching: error-prone even with two photos side by side.

*Evidence from patients?*

- Prosopagnosia (face recognition loss, object recognition spared) & the reverse pattern → [double dissociation](foundations.md#double-dissociation).
```

&nbsp;

#### Face Inversion Effect
- **What**: Inversion impairs face recognition much more than recognition of other objects. {cite:p}`yin1969looking`
- **Why**: Diagnostic of configural/holistic processing tuned to upright faces.
- **How**: Upright face → configural code → inverted face breaks the code → fallback to piecemeal features.

```{note} Example
:class: dropdown
Thatcher illusion: invert the eyes & mouth inside a face.
- Upright → grotesque.
- Whole image inverted → looks almost normal {cite:p}`thompson1980margaret`.
- → Inversion ⬇️ sensitivity to the mismatch between feature orientation & face orientation; the features themselves are still processed.
```

```{attention} Q&A
:class: dropdown
*What does inversion disrupt?*

- Mostly spacing & holistic integration of features; feature identity is less affected.

*Do experts show it for other categories?*

- Contested. Early dog-expert results suggested yes; later tests often found no face-like inversion effect.
```

&nbsp;

## Ecological Perception

### Ecological Approach
- **What**: Perception = direct pickup of invariant information in the ambient optic array, for action. {cite:p}`gibson1979ecological`
- **Why**: Lab displays (static, monocular, brief) are impoverished → a moving observer in a real scene gets rich, specifying information → no inference needed.
- **How**:
    1. Observer moves → optic array transforms.
    2. Invariants under transformation specify layout & events (texture gradients, optic flow).
    3. Perception tunes to invariants → controls action in a perception–action loop.

```{note} Example
:class: dropdown
Time-to-contact $\tau$: object approaching at constant speed, visual angle $\theta$.

$$
\tau=\frac{\theta}{d\theta/dt}
$$

- $\tau$ ≈ time until contact → no distance or speed estimate needed {cite:p}`lee1976theory`.
- Optic flow: pure observer translation in a rigid scene → focus of expansion = heading direction.
- Eye or head rotation adds rotational flow → retinal focus of expansion shifts away from heading → heading recovery needs flow decomposition or extra-retinal signals.
```

```{attention} Q&A
:class: dropdown
*Direct vs indirect perception?*

- Ecological: information is rich enough → resonate, do not infer.
- Constructivist: input is ambiguous → [unconscious inference](#unconscious-inference).
- Marr's critique: "direct pickup" hides hard information processing → [Marr's three levels](foundations.md#marrs-three-levels).

*Evidence?*

- Optic flow guides heading & locomotion.
- $\tau$-like variables in braking & catching; whether people use $\tau$ itself or other variables is contested.

*Legacy?*

- Affordances; embodied & enactive cognition → [4E cognition](foundations.md#id-4e-cognition).
```

&nbsp;

### Affordance
- **What**: Action possibility the environment offers an animal, relative to the animal's body & abilities. {cite:p}`gibson1979ecological`
- **Why**: Perception exists to guide action → perceive what can be done, not only geometry.
- **How**: Body-scaled ratio: environment property ÷ actor property → "climbable", "graspable", "passable".

```{note} Example
:class: dropdown
Stair climbing (riser height ÷ leg length):
- Judged climbable iff ratio < 0.88 → same ratio for short & tall people.
- Preferred ratio ≈ 0.26 → matches the energetic optimum {cite:p}`warren1984perceiving`.
```

```{attention} Q&A
:class: dropdown
*Is an affordance in the object or in the observer?*

- Neither alone. Relational: same step → climbable for an adult, not for a toddler.

*Gibson vs design usage?*

- Design (Norman): "perceived affordance" = cue that signals an action. Gibson: the action possibility itself, perceived or not.

*How does this relate to ML?*

- Robotics affordance detection: predict graspable/pushable regions directly from images.
```

&nbsp;

### Two Visual Streams
- **What**: Ventral stream = vision for perception (recognition); dorsal stream = vision for action (visuomotor control). {cite:p}`goodale1992separate`
- **Why**: Patient dissociations:
    - Visual form agnosia (patient D.F.): cannot report a slot's orientation, but posts a card through it accurately.
    - Optic ataxia: reverse pattern.
- **How**:
    - **Perception**: scene-relative, slower, conscious, feeds memory & recognition.
    - **Action**: body-relative, real-time metric, can run without awareness.

```{attention} Q&A
:class: dropdown
*Do illusions fool the hand less than the eye?*

- Early grasping studies: Ebbinghaus illusion affects size judgment more than grip aperture.
- Matched perception & grasp tasks → equal illusion effects → evidence for the dissociation contested {cite:p}`franz2000grasping`.

*Relation to "what vs where"?*

- Earlier split: what (object) vs where (location). This revision: what vs how (action).

*Strictly separate?*

- No. Streams interact heavily (e.g., tool use needs recognition + grasp).

*Relation to affordances?*

- Action stream ≈ direct visuomotor pickup; perception stream ≈ recognition & inference.
```

&nbsp;

## Adaptation

### Perceptual Adaptation
- **What**: Recalibration of perception to recent stimulus statistics or to persistent sensory distortion.
- **Why**:
    - Limited dynamic range → match the code to the current range.
    - Senses drift or get distorted (growth, new glasses) → keep calibration between senses & action.
- **How**:
    - **Sensory adaptation**: prolonged stimulus → response gain ⬇️ → sensitivity re-centers on the current range (light, contrast).
    - **Recalibration**: persistent conflict between senses → one sense's map shifts (prisms, ventriloquism aftereffect).

```{attention} Q&A
:class: dropdown
*How large can recalibration get?*

- Wearing inverting lenses for days → visuomotor behavior adapts {cite:p}`stratton1897vision`.
- Whether the visual world itself looks upright again is debated.

*Adaptation vs perceptual learning?*

- Adaptation: fast, reversible, aftereffects. Learning: slow, durable, improved discrimination → [perceptual learning](learning.md#perceptual-learning).

*Adaptation vs motor adaptation?*

- Prism adaptation has a sensorimotor part → [motor adaptation](execution.md#motor-adaptation).

*Why adapt?*

- Re-optimize the code to current statistics → [efficient coding](#efficient-coding-hypothesis).
```

&nbsp;

#### Aftereffect
- **What**: Perceptual bias after adaptation, usually away from the adapting stimulus.
- **Why**: Shows which features share coding channels → "psychologist's microelectrode".
- **How**: Channels tuned to the adaptor lose gain → population balance tilts → a neutral stimulus looks opposite to the adaptor.

```{note} Example
:class: dropdown
- **Motion aftereffect** (waterfall illusion): watch downward flow → static rocks seem to drift upward.
- **Tilt aftereffect**: adapt to right-tilted lines → vertical lines look tilted left.
- **Color afterimage**: stare at red → white surface looks green.
```

```{attention} Q&A
:class: dropdown
*Do high-level features adapt?*

- Yes. Adapt to an "anti-face" (opposite of a target identity relative to the average face) → the average face looks like the target → faces coded relative to a norm {cite:p}`leopold2001prototype` → [prototype theory](representation.md#prototype-theory).

*What does the motion aftereffect show?*

- Perceived motion without perceived change of position → motion & position coded separately.

*Are history effects always repulsive?*

- No. Serial dependence: recent stimuli can *attract* the current percept → stability vs sensitivity tradeoff.

*How does this relate to ML?*

- Analogy: test-time adaptation & running normalization statistics → re-centering on recent inputs shifts the output for a fixed input.
```

&nbsp;
