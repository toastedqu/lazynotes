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
# Learning
Animal & human learning: how experience changes behavior & knowledge. Non-associative → associative → social & implicit → skill → transfer → development.
ML/RL algorithms live in [RL](../rl/intro.md#rl). Spacing & testing → [Memory](memory.md#desirable-difficulties). Causal learning → [Reasoning](reasoning.md#causal-induction). Language acquisition → [Language](language.md#acquisition).

Notations:
- CS: Conditioned stimulus (initially neutral cue, e.g., tone).
- US: Unconditioned stimulus (biologically significant event, e.g., food, shock).
- CR: Conditioned response (learned response to the CS).
- UR: Unconditioned response (innate response to the US).
- $A+$: Cue $A$ followed by the US.
- $A-$: Cue $A$ presented w/o the US.
- $AB$: Compound of cues $A$ & $B$ presented together.
- $V_i$: Associative strength of cue $i$ (how strongly cue $i$ predicts the US).
- $\lambda$: Max associative strength the US on a trial supports; $\lambda=0$ on no-US trials.

Override: $V_i$ is a scalar (standard conditioning notation), not a matrix or random variable.

&nbsp;

## Non-Associative Learning
- **What**: Behavior change from repeated exposure to one stimulus; no pairing w/ another event.

### Habituation
- **What**: Response decrement to a repeated, inconsequential stimulus; not caused by fatigue or sensory adaptation. {cite:p}`thompson1966habituation`
- **Why**: Filter. Stimuli that predict nothing → stop responding → attention & energy go to new events.
- **How**:
    1. Stimulus repeats w/o consequence → response shrinks toward an asymptote.
    2. Stimulus withheld → response recovers (**spontaneous recovery**).
    3. Novel strong stimulus → response to the old stimulus returns (**dishabituation**).

```{attention} Q&A
:class: dropdown
*How do you tell habituation from fatigue or sensory adaptation?*

- Dishabituation: a different, strong stimulus restores the response → receptor & effector still work.
- Stimulus specificity: a slightly changed stimulus still evokes a full response → the change is in stimulus-specific processing.

*What are its parametric signatures?*

- Thompson & Spencer listed 9 characteristics. A 2009 revision kept them & added long-term habituation → 10 {cite:p}`rankin2009habituation`.
- Frequent stimulation → faster/deeper decrement & faster spontaneous recovery.
- Weaker stimulus → faster decrement. Very strong stimuli may not habituate.
- Repeated habituation–recovery series → faster habituation each time (**potentiation of habituation**).
- Dishabituation itself habituates with repetition.

*Is dishabituation the reverse of habituation?*

- No. Dual-process view: dishabituation = superimposed [sensitization](#sensitization). The habituated pathway stays depressed.

*Is it learning or only "getting used to"?*

- Learning. It is stimulus-specific, can last days (long-term habituation), & re-habituation is faster (savings).
- Comparator view (Sokolov): the organism stores a model of the stimulus → response ∝ mismatch → repetition → mismatch ⬇️ → response ⬇️.

*Why does it matter beyond reflexes?*

- Main method of infant research: habituate an infant to one display → show a new display → longer looking = infant discriminates or finds it unexpected.
- → Violation-of-expectation evidence against [Piaget's](#piagets-stages) timing rests on this method.

*How does it relate to ML/AI?*

- Same shape as a count-based novelty signal: repetition → novelty ⬇️ → response ⬇️.
- Intrinsic-motivation bonuses in [exploration](../rl/intro.md#exploration-exploitation) decay with visit count in the same way.
```

&nbsp;

### Sensitization
- **What**: Response increment after a strong or noxious stimulus; not specific to that stimulus. {cite:p}`groves1970habituation`
- **Why**: Alarm. After a threat, raise responsiveness to everything → faster defense.
- **How**: Dual-process theory.
    - **Habituation process**: in the specific stimulus→response pathway. Decrements w/ repetition.
    - **Sensitization process**: in a general "state" (arousal) system. Increments after intense input, then decays.
    - Observed response = net of both → intense stimuli often show an early rise, then a decline.

```{dropdown} Table: Habituation vs Sensitization
| | Habituation | Sensitization |
|:--|:--|:--|
| Trigger | Repeated weak/inconsequential stimulus | Intense or noxious stimulus |
| Direction | Response ⬇️ | Response ⬆️ |
| Specificity | Stimulus-specific | General across stimuli |
| Locus (dual-process) | S→R pathway | State/arousal system |
```

```{attention} Q&A
:class: dropdown
*Why are both "non-associative"?*

- Only one stimulus type is needed. No CS–US or response–outcome pairing.
- Contrast: [classical conditioning](#classical-conditioning) needs a pairing.

*Why must conditioning experiments control for it?*

- A US alone can sensitize responses to any cue → looks like conditioning (**pseudo-conditioning**).
- Fix: an unpaired control group gets the same CS & US, but not paired.
```

&nbsp;

## Pavlovian Conditioning

### Classical Conditioning
- **What**: Learning that a neutral cue (CS) predicts a significant event (US) → the cue alone evokes an anticipatory response (CR). {cite:p}`pavlov1927conditioned`
- **Why**: Prediction. Prepare for the US before it arrives (salivate before food, freeze before shock).
- **How**:
    1. US → UR innately (food → salivation).
    2. Pair CS → US repeatedly (metronome → food).
    3. CS alone → CR (metronome → salivation).
    - **Timing**: Forward CS → US w/ a short delay → usually strongest excitation. Simultaneous & backward (US → CS) pairings → excitation or inhibition, depending on timing & #pairings.

```{attention} Q&A
:class: dropdown
*Is pairing (contiguity) enough?*

- No. Contingency matters {cite:p}`rescorla1968probability`.
    - Same P(US) w/ & w/o the CS → no conditioning, even after many pairings.
    - P(US|CS) > P(US|no CS) → excitatory. P(US|CS) < P(US|no CS) → inhibitory.
- → Learning tracks the *information* in the CS, not co-occurrence counts. → [Causal induction](reasoning.md#causal-induction) in humans.

*What is learned: S–S or S–R?*

- Mostly S–S: the CS activates a representation of the US.
- Evidence: devalue the US after conditioning (e.g., pair food w/ illness) → CR to the CS ⬇️. A pure S–R link would not care.
- **Sensory preconditioning**: pair $A$ & $B$ w/o US → then $B+$ → $A$ now evokes a CR → association formed w/o any reinforcement.

*Is the CR a copy of the UR?*

- Not always. Shock UR = jump/flinch. CR to a shock-paired tone = freezing.
- → CR = preparatory response to a predicted US, not stimulus substitution.

*Does the CR occur only to the exact CS?*

- No. **Generalization**: stimuli similar to the CS also evoke a CR. Strength falls as similarity falls → **generalization gradient**.
- **Discrimination**: reinforce CS+ & not CS− → responding narrows to CS+.
- Operant analog: pigeons trained to peck at one wavelength peck less as the test wavelength moves away from it.

*Is backward pairing always useless?*

- No. Few backward or simultaneous pairings can produce excitatory fear. Many backward pairings → the CS becomes inhibitory.
- → The CS–US time relation shapes *what* is learned, not only *whether* learning occurs.

*How does it relate to RL?*

- Pavlovian = prediction w/o control (outcome independent of action). Instrumental = control.
- ↔ RL policy evaluation vs control. Error-driven models: [Rescorla-Wagner](#rescorla-wagner-model) → [TD learning](../rl/value.md#td-learning).
```

&nbsp;

#### Extinction & Renewal
- **What**: **Extinction**: CR fades after CS-alone trials. **Renewal**: CR returns when tested outside the extinction context. {cite:p}`bouton1979contextual`
- **Why**: Extinction ≠ unlearning.
    - Original CS–US memory survives. A new CS–no-US memory is added & gated by context.
- **How**:
    - **ABA renewal**: condition in context A → extinguish in B → test in A → CR returns.
    - Other recovery routes: **spontaneous recovery** (time passes), **reinstatement** (unsignaled US alone), **rapid reacquisition**.

```{attention} Q&A
:class: dropdown
*Why is extinction context-specific but conditioning less so?*

- Second-learned meaning of an ambiguous CS depends on context. First-learned meaning transfers more easily across contexts.

*Why does it matter clinically?*

- Exposure therapy for phobias = extinction. Relapse after therapy in a new context = renewal.

*What does it break in Rescorla-Wagner?*

- RW: CS-alone trials drive $V\to0$ → old learning erased → predicts no recovery. ❌ Renewal, spontaneous recovery, reinstatement.

*How does it relate to ML?*

- NN fine-tuning on new data overwrites old weights → [catastrophic forgetting](../dl/train/issues.md#catastrophic-forgetting).
- Extinction does the opposite: keeps the old memory & adds a context-gated inhibitory one → old knowledge comes back when the context changes.
```

&nbsp;

### Blocking
- **What**: Prior $A+$ training prevents learning about $B$ in later $AB+$ trials. {cite:p}`kamin1969predictability`
- **Why**: Learning needs surprise. $B$ adds no new information about the US → no learning.
    - First strong evidence that conditioning is not driven by contiguity alone → motivated error-driven models.
- **How**:
    1. Phase 1: $A+$ (noise → shock) until $A$ fully predicts the US.
    2. Phase 2: $AB+$ (noise + light → same shock).
    3. Test $B$ alone → weak CR vs a control group that received only phase 2.

```{note} Example
:class: dropdown
Kamin's conditioned-suppression (CER) procedure with rats:
- Rats press a lever for food. A 3-min CS (noise or light) ends w/ a brief foot shock.
- Fear of the CS → lever pressing stops during the CS.
- **Suppression ratio** $=r_\text{CS}/(r_\text{CS}+r_\text{pre})$.
    - $r_\text{CS}$: #presses during the CS.
    - $r_\text{pre}$: #presses in an equal period before the CS.
    - $0.5$ = no fear. $0$ = complete suppression.
- Blocking group → light alone gives much less suppression than in the compound-only control.
```

```{attention} Q&A
:class: dropdown
*What is unblocking?*

- Change the US in phase 2 (e.g., stronger shock) → $B$ is learned → surprise, not pairing, drives learning.
- A *weaker* US in phase 2 can also unblock $B$ as excitatory. RW predicts $B$ becomes inhibitory → evidence for attention-based models ([Pearce-Hall](#pearce-hall-model), Mackintosh).

*Learning failure or expression failure?*

- Associative accounts: $B$ is never learned.
- Comparator accounts: $B$ is learned but masked by $A$. Extinguishing $A$ restored responding to $B$ in some studies but not in others → contested.

*Is blocking robust?*

- Caveat: one lab reported 15 failures to observe blocking with standard procedures {cite:p}`maes2016elusive`. Critics attribute the failures to stimulus choice.
- → Well established in many preparations, but more fragile than textbooks imply.

*Do humans show it?*

- Yes, in predictive/causal judgment tasks (e.g., food–allergy tasks).
- Humans also show **backward blocking** ($AB+$ then $A+$ → $B$ weakens). RW cannot produce it: $B$ is absent in phase 2.

*How does it relate to ML?*

- Least squares on {$A$ alone → 1, $AB$ → 1} gives $w_A=1$, $w_B=0$ exactly → blocking = explaining away in a linear predictor.
```

&nbsp;

### Rescorla-Wagner Model
- **What**: Error-driven rule: each present cue changes in proportion to the error of the *summed* prediction. {cite:p}`rescorla1972theory`
- **Why**: Contiguity cannot explain blocking, contingency effects, or conditioned inhibition.
    - Fix: learning ∝ surprise = actual US − total prediction from all present cues.
- **How**:
    1. Sum $V$ over all present cues → prediction.
    2. Error = $\lambda$ − prediction.
    3. Change each present cue by error × its learning rate.
    4. Absent cues do not change.

```{note} Math
:class: dropdown
Notations:
- Hyperparams:
    - $\alpha_i\in(0,1]$: Salience of cue $i$ (CS-specific rate).
    - $\beta\in(0,1]$: US-specific rate.
- Misc:
    - $\mathcal{P}$: Set of cues present on the trial.
    - $t$: #trials so far.

Process (one trial):

$$
\Delta V_i=\alpha_i\beta\Big(\lambda-\sum_{j\in\mathcal{P}}V_j\Big)\quad\text{for } i\in\mathcal{P},\qquad \Delta V_i=0\quad\text{for } i\notin\mathcal{P}
$$

- Vector form w/ cue-presence vector $\mathbf{x}\in\{0,1\}^n$ & strengths $\mathbf{v}\in\mathbb{R}^n$:

    $$
    \Delta\mathbf{v}=\beta\,\mathrm{diag}(\boldsymbol{\alpha})\,\mathbf{x}\,(\lambda-\mathbf{v}^\top\mathbf{x})
    $$

    - $n$: #cues.
    - = one LMS (delta-rule) step on $\tfrac12(\lambda-\mathbf{v}^\top\mathbf{x})^2$ w/ per-cue step sizes $\alpha_i\beta$.
- Single cue, $V=0$ at start, constant $\lambda$: after $t$ trials $V=\lambda\big(1-(1-\alpha\beta)^t\big)$ → negatively accelerated curve.
```

```{note} Example
:class: dropdown
Single cue, $\alpha\beta=0.3$, $\lambda=1$:
- Trial 1: $0+0.3(1-0)=0.30$.
- Trial 2: $0.30+0.3(1-0.30)=0.51$.
- Trial 3: $0.51+0.3(1-0.51)\approx0.66$.

Asymptotes of classic designs:
- **Blocking** ($A+$ then $AB+$): $V_A\approx\lambda$ → error $\approx0$ → $V_B\approx0$.
- **Overshadowing** ($AB+$ only): $V_A+V_B\to\lambda$, split as $V_A/V_B=\alpha_A/\alpha_B$ → salient cue wins.
- **Conditioned inhibition** ($A+$ mixed w/ $AB-$): $V_A\to\lambda$, $V_A+V_B\to0$ → $V_B\to-\lambda$.
- **Overexpectation** ($A+$, $B+$ separately to $\lambda$, then $AB+$): prediction $2\lambda>\lambda$ → both $V_A$ & $V_B$ drop despite reinforcement.
- **Contingency**: context = a cue present on every trial → USs w/o the CS condition the context → context blocks the CS.
```

````{important} Code
:class: dropdown
```python
import numpy as np

class RescorlaWagner:
    def __init__(self, n_cues, alpha, beta=1.0):
        self.V = np.zeros(n_cues)                           ## associative strength per cue
        self.alpha = np.full(n_cues, alpha, dtype=float)    ## CS salience (scalar or per cue)
        self.beta = beta                                    ## US learning rate

    def step(self, x, lam):
        ## x: 0/1 cue-presence vector; lam: US magnitude (0 = no US)
        delta = lam - self.V @ x                            ## ONE shared error from the summed prediction
        self.V += self.alpha * self.beta * delta * x        ## absent cues (x=0) do not change
        return delta

## Example: blocking (A+ then AB+) vs control (AB+ only)
blk, ctl = RescorlaWagner(2, 0.3), RescorlaWagner(2, 0.3)
A, AB = np.array([1, 0]), np.array([1, 1])
for _ in range(20):
    blk.step(A, 1.0)                                        ## phase 1: A alone predicts the US
for _ in range(20):
    blk.step(AB, 1.0)
    ctl.step(AB, 1.0)
print(blk.V.round(2), ctl.V.round(2))                       ## [1. 0.] [0.5 0.5]
```
````

```{attention} Q&A
:class: dropdown
*Why the summed error, not each cue's own error?*

- Cues compete for one fixed amount of $\lambda$ → competition produces blocking & overshadowing.
- Per-cue error ($\lambda-V_i$) → each cue learns independently → no blocking.

*Where does it fail?*

- **Latent inhibition**: CS-alone preexposure → $\lambda=0$, $V=0$ → error 0 → predicts no effect. Data: slower later conditioning.
- **Extinction = unlearning** → predicts no spontaneous recovery, renewal, or reinstatement.
- **Extinction of inhibition**: inhibitor $B$ alone → error $=0-V_B>0$ → predicts $V_B\to0$. Data: $B$ stays inhibitory.
- **Backward blocking**: absent cues never change → cannot weaken $B$ when $B$ is absent.
- **Timing**: trial-level model → ignores within-trial timing (CS–US interval effects).

*How does it relate to the delta rule & TD?*

- Same update as the Widrow-Hoff LMS rule on binary inputs (see Math).
- [TD learning](../rl/value.md#td-learning) = RW extended across time steps inside a trial: target $\lambda$ → $r+\gamma V(\text{next state})$.
- Phasic dopamine firing resembles a TD prediction error: shifts from US to CS during learning & dips when a predicted reward is omitted {cite:p}`schultz1997neural`.

*What does $V$ mean?*

- Hypothetical variable. Not observed. Mapped to CR strength by a monotonic performance rule.
```

&nbsp;

### Latent Inhibition
- **What**: Slower conditioning to a CS after CS-alone preexposure. {cite:p}`lubow1959latent`
- **Why**: Irrelevance filter. A cue that predicted nothing before likely predicts nothing now → down-weight it.
- **How**:
    1. Preexpose the CS alone many times.
    2. Pair CS → US.
    3. Conditioning is slower than for a novel CS.

```{attention} Q&A
:class: dropdown
*Why is it a problem for Rescorla-Wagner?*

- CS-alone trials w/ $V=0$ & $\lambda=0$ → error 0 → no change → RW predicts no effect.
- → Fixed salience $\alpha$ is wrong. Cue processing must change with experience.

*Is "inhibition" the right name?*

- No. The preexposed CS is also *slower* to become a conditioned inhibitor → it lost attention/associability; it did not gain inhibitory strength.

*Is it context-specific?*

- Yes. Change context between preexposure & conditioning → latent inhibition ⬇️.

*How does it relate to habituation?*

- Same procedure (repeated CS alone). Habituation = loss of the response to the CS. Latent inhibition = loss of the CS's ability to enter new associations.
```

&nbsp;

#### Pearce-Hall Model
- **What**: CS associability = its recent absolute prediction error → well-predicted outcomes → less attention to the CS. {cite:p}`pearce1980model`
- **Why**: Fixed salience cannot explain latent inhibition or unblocking by a weaker US.
    - Fix: attention goes to cues whose consequences are still uncertain.
- **How**:
    1. Each trial: surprise = |actual US − summed prediction|.
    2. Set the CS's associability for the next trial = that surprise.
    3. Learning on a trial ∝ CS intensity × associability × US magnitude.
    4. CS-alone preexposure → surprise ≈ 0 → associability ⬇️ → slower later conditioning.

```{note} Math
:class: dropdown
Notations:
- Hyperparams:
    - $s_i$: Intensity of CS $i$ (fixed); $S$ in the original paper.
- Misc:
    - $t$: Trial index.
    - $\alpha_i^t$: Associability of CS $i$ on trial $t$.
    - $V_\Sigma^{t}$: Summed strength of all cues present on trial $t$.

Process (excitatory learning):

$$
\Delta V_i^{t}=s_i\,\alpha_i^{t}\,\lambda^{t},\qquad
\alpha_i^{t}=\big|\lambda^{t-1}-V_\Sigma^{t-1}\big|
$$

- Inhibitory learning uses a separate rule (omitted).
- vs RW: RW's error scales the *current* update. PH's error sets the *next* trial's attention. The update scales w/ $\lambda$, not w/ the error.
```

```{attention} Q&A
:class: dropdown
*Pearce-Hall vs Mackintosh?*

- Opposite attention rules:
    - Mackintosh: attention ⬆️ to the *best* predictor of the US.
    - Pearce-Hall: attention ⬆️ to cues whose outcomes are *uncertain*.
- Data support each in different designs → hybrid models combine them.

*What is wrong with the pure rule?*

- One fully predicted trial → $\alpha=0$. One surprising trial → $\alpha$ jumps back → latent inhibition would last only one trial.
- Fix: running average $\alpha^t=\gamma|\lambda^{t-1}-V_\Sigma^{t-1}|+(1-\gamma)\alpha^{t-1}$, $\gamma\in(0,1]$ {cite:p}`kaye1984strength`.

*How does it relate to Bayesian learning?*

- Kalman filter: gain ⬆️ w/ uncertainty about a weight → uncertain cues learn faster.
- PH associability ≈ a heuristic uncertainty signal → same qualitative behavior.
```

&nbsp;

### Conditioned Taste Aversion
- **What**: Avoidance of a flavor after one pairing w/ illness, even w/ a long CS–US delay; flavor associates w/ illness, audiovisual cues w/ shock. {cite:p}`garcia1966relation`
- **Why**: Biological preparedness. Toxins are detected by taste & act hours later → evolution tunes the learner for flavor → illness links.
    - Breaks **equipotentiality**: the assumption that any CS associates equally well with any US.
- **How**:
    1. Rats drink "bright-noisy-tasty" water: flavored water + light flash & click at each lick.
    2. Half get illness (X-ray or LiCl); half get foot shock.
    3. Test each cue type alone.

```{note} Example
:class: dropdown
Garcia & Koelling's 2 × 2 result:

| | Illness | Shock |
|:--|:--|:--|
| Flavor | Strong avoidance | Weak avoidance |
| Light + click | Weak avoidance | Strong avoidance |

- Same CSs, same groups → the CS–US *combination* decides learning.
```

```{attention} Q&A
:class: dropdown
*Why was it historically important?*

- Violated 3 general-process assumptions at once: equipotentiality, short CS–US delays, gradual acquisition.
- → **Preparedness** continuum: organisms are prepared, unprepared, or contraprepared for specific associations {cite:p}`seligman1970on`.

*Is it still classical conditioning?*

- Yes: flavor CS → illness US. But special parameters: one trial, long delays, selective cue–consequence pairing.

*Real-world case?*

- Chemotherapy patients can acquire aversions to foods eaten before treatment, even when they know the drug caused the nausea → not a reasoned belief.

*How does it relate to ML?*

- = Built-in [inductive bias](../ml/misc.md#inductive-bias): the learner prefers some hypotheses (flavor → illness) over others (light → illness) before any data.
```

&nbsp;

## Instrumental Learning
- **What**: Learning from action–outcome relations: behavior changes by its consequences.

### Law of Effect
- **What**: Responses followed by satisfaction get more strongly connected to the situation; responses followed by discomfort, less. {cite:p}`thorndike1898animal`
- **Why**: Explain adaptive behavior w/o insight or reasoning → selection by consequences.
- **How**:
    1. Hungry cat in a puzzle box; food outside.
    2. Random actions → one opens the latch → food.
    3. Repeat → escape time falls gradually → situation–response bond strengthened.

```{attention} Q&A
:class: dropdown
*Insight or trial and error?*

- Escape-time curves fall gradually & irregularly → Thorndike concluded trial and error, not insight.
- Contrast: sudden solutions in [insight](reasoning.md#insight) problems.

*What does the law leave out?*

- Content: it learns stimulus–response bonds only. No representation of the outcome.
- [Outcome devaluation](#outcome-devaluation) shows that animals often *do* represent the outcome.

*Is it circular ("satisfiers are what animals learn for")?*

- Reply: **transsituationality**. A reinforcer that works for one response also works for other responses → independent definition.

*How does it relate to RL?*

- Core idea of [RL](../rl/intro.md#rl): trial-and-error + selection by reward.
- Policy gradient = law of effect with math: ⬆️ probability of actions followed by high return.
```

&nbsp;

### Operant Conditioning
- **What**: Control of freely emitted behavior by its contingent consequences: reinforcement ⬆️ response rate; punishment ⬇️ it. {cite:p}`skinner1938behavior`
- **Why**: Make the law of effect measurable: response *rate* in a free-operant setting, not discrete trials.
- **How**:
    - **Skinner box**: lever or key; response rate = dependent variable.
    - **Three-term contingency**: discriminative stimulus ($S^D$) → response → consequence. $S^D$ signals when the contingency is active.
    - **Shaping**: reinforce successive approximations of the target behavior.
    - **Consequence types**: see table.

```{dropdown} Table: Consequence Types
| | Add stimulus | Remove stimulus |
|:--|:--|:--|
| Behavior ⬆️ | Positive reinforcement (food) | Negative reinforcement (shock stops) |
| Behavior ⬇️ | Positive punishment (shock) | Negative punishment (food removed) |
```

```{attention} Q&A
:class: dropdown
*Is negative reinforcement a punishment?*

- No. Negative reinforcement *increases* behavior by removing an aversive stimulus. "Negative" = removal, not "bad".

*Pavlovian vs operant: are they separate?*

- Defined by the contingency: Pavlovian = outcome independent of behavior. Operant = outcome depends on behavior.
- In practice they mix:
    - **Autoshaping**: pigeons peck a lit key that predicts food, though pecking changes nothing → Pavlovian.
    - **Omission**: pecking cancels the food, & pigeons still peck → Pavlovian control overrides the operant contingency.
    - **Misbehavior of organisms**: trained raccoons rub tokens like food instead of depositing them → Pavlovian intrusion into a trained response.

*How does shaping relate to RL?*

- Shaping ↔ [reward shaping](../rl/intro.md#potential-based-reward-shaping) & curricula: denser intermediate rewards → sparse target becomes learnable.
- Difference: Skinnerian shaping moves the criterion over time. Potential-based shaping keeps the optimal policy unchanged by construction.
```

&nbsp;

#### Reinforcement Schedules
- **What**: Rules for which responses earn reinforcement: by response count (ratio) or elapsed time (interval), fixed or variable. {cite:p}`ferster1957schedules`
- **Why**: Real rewards are intermittent → the schedule shapes response rate, pattern & persistence.
- **How**: See table.

```{dropdown} Table: Basic Schedules
| Schedule | Rule | Typical pattern |
|:--|:--|:--|
| FR $k$ (fixed ratio) | Every $k$-th response | High rate; pause after each reward, then run |
| VR $k$ (variable ratio) | On average every $k$-th response | Highest, steady rate; few pauses |
| FI $\tau$ (fixed interval) | First response after $\tau$ s | "Scallop": pause, then accelerate toward $\tau$ |
| VI $\tau$ (variable interval) | First response after a variable time, mean $\tau$ | Moderate, steady rate |
```

```{attention} Q&A
:class: dropdown
*Why does VR give the highest rate?*

- Ratio: reward rate ∝ response rate → every response pays.
- Interval: reward availability is time-limited → extra responses gain almost nothing.
- Variable → no predictable "safe" moment to pause.

*What is the partial reinforcement extinction effect?*

- Intermittent reinforcement → slower extinction than continuous reinforcement.
- One account: hard to detect that reward stopped when non-reward was already common.

*How do schedules relate to bandits?*

- Random-ratio schedule = a stationary Bernoulli [bandit](../rl/intro.md#bandits) arm.
- Interval schedule = an arm whose reward accumulates while unchosen → non-stationary → occasional sampling of every arm pays.
```

&nbsp;

### Matching Law
- **What**: Relative response rate matches relative reinforcement rate across options. {cite:p}`herrnstein1961relative`
- **Why**: Describe *choice* (allocation among options), not the strength of one response.
- **How**: Pigeon; two keys, each on its own VI schedule (concurrent VI VI) → share of pecks on a key ≈ share of food from that key.

```{note} Math
:class: dropdown
Notations:
- Misc:
    - $B_1,B_2$: Response rates on options 1 & 2.
    - $R_1,R_2$: Obtained reinforcement rates on options 1 & 2.

Override: uppercase $B$, $R$ are scalar rates, as in the matching-law literature.

Strict matching:

$$
\frac{B_1}{B_1+B_2}=\frac{R_1}{R_1+R_2}\iff\frac{R_1}{B_1}=\frac{R_2}{B_2}
$$

- Right form: reinforcers *per response* are equal across options → equal local returns.

Generalized matching:

$$
\log\frac{B_1}{B_2}=s\log\frac{R_1}{R_2}+\log b
$$

- $s$: Sensitivity. $s<1$ = undermatching; $s>1$ = overmatching.
- $b$: Bias toward option 1 not explained by reinforcement.
```

```{note} Example
:class: dropdown
- Left key: VI 1 min → up to 60 rewards/h. Right key: VI 3 min → up to 20 rewards/h.
- Prediction: $60/(60+20)=75\%$ of pecks on the left key.
```

```{attention} Q&A
:class: dropdown
*Matching or maximizing?*

- Concurrent VI VI: matching ≈ near-optimal. Rewards on the unchosen key accumulate → occasional switching pays.
- Concurrent VR VR: optimal = only the better key. Animals mostly do this. Exclusive choice also satisfies matching trivially.

*Does strict matching hold?*

- Often not: undermatching ($s<1$) & bias are common → generalized matching law {cite:p}`baum1974on`.
- A changeover delay (no reward just after a switch) reduces rapid switching.

*What mechanism produces matching?*

- **Melioration**: shift toward the option w/ the higher local return (reward per response) → equilibrium at equal local returns = matching (see Math).
- Melioration can trap choice in a suboptimal allocation when local & global returns diverge.

*Matching law vs probability matching?*

- Different. Probability matching: on repeated binary predictions, people choose each outcome w/ its probability → suboptimal vs always choosing the more likely one.
- Matching law: rate allocation under concurrent schedules, often near-optimal.
```

&nbsp;

### Goal-Directed vs Habitual Control
- **What**: Two controllers of instrumental action: goal-directed (action–outcome; sensitive to outcome value) vs habit (stimulus–response; insensitive). {cite:p}`dickinson1985actions`
- **Why**: Trade-off.
    - Goal-directed: flexible, but slow & effortful.
    - Habit: fast & cheap, but stale when outcome values change.
- **How**:
    - **Goal-directed**: choose an action by its expected outcome × the outcome's *current* value.
    - **Habit**: the stimulus triggers the response by its reinforcement history.
    - Limited training → goal-directed. Extended training → habit (in rats).
    - Ratio schedules keep a strong response–outcome rate correlation → goal-directed. Interval schedules weaken it → habit.
    - Diagnostic tests:
        - [Outcome devaluation](#outcome-devaluation).
        - **Contingency degradation**: deliver the outcome freely → goal-directed responding ⬇️; habit persists.

```{attention} Q&A
:class: dropdown
*How does it map onto RL?*

- Goal-directed ≈ [model-based RL](../rl/model.md#model-based-rl): plan through a learned outcome model.
- Habit ≈ model-free: cached action values.
- Proposal: the brain arbitrates by relative uncertainty of the two systems {cite:p}`daw2005uncertainty`.

*Why would extended training favor habits?*

- Model-free values become accurate → model-based advantage shrinks → the cheaper controller wins.

*Is the dichotomy clean?*

- No. Control is often mixed or hierarchical (habitual action sequences under goal-directed selection).
- Human evidence is weaker than rat evidence (see [Outcome Devaluation](#outcome-devaluation)).

*Relation to automaticity & action slips?*

- Habit ≈ one route to [automaticity](execution.md#automaticity). Habit capture → [action slips](execution.md#action-slips).
```

&nbsp;

#### Outcome Devaluation
- **What**: Test: reduce outcome value after training → responding drops (goal-directed) or persists (habit). {cite:p}`adams1981instrumental`
- **Why**: Response rate alone cannot show whether the action encodes its outcome.
- **How**:
    1. Train lever press → sucrose.
    2. Devalue the outcome: pair it w/ illness (LiCl) or feed it to satiety.
    3. Test in extinction (no outcomes delivered) → count presses.
    4. Fewer presses vs control → the action encodes its outcome → goal-directed.
    - Extinction test is critical: no new outcome experience → behavior must use a *stored* outcome representation.

```{attention} Q&A
:class: dropdown
*What did the rat studies show?*

- Moderate training → devalued group presses less → the action encodes the reinforcer.
- Extended training → pressing persists despite devaluation → habit.

*Does overtraining create habits in humans?*

- Caveat: 5 attempts w/ 4 published devaluation paradigms failed to show more habit after extended training {cite:p}`dewit2018shifting`.
- → Human habit induction in the lab is unreliable. Clinical devaluation failures may reflect weak goal-directed control, not strong habits.

*How does it test AI agents?*

- Change the reward function after training:
    - Model-free agent: cached $Q$ unchanged → keeps the old action until relearned.
    - Model-based agent: recomputes values immediately.
```

&nbsp;

### Latent Learning
- **What**: Learning w/o reinforcement that appears in behavior only once a reward is introduced. {cite:p}`tolman1930introduction`
- **Why**: Separate learning from performance. Contradicts S–R reinforcement theory (no reward → no learning).
- **How**:
    1. Groups run a 14-unit T-maze daily: always rewarded; never rewarded; rewarded from day 11.
    2. Day-11 group: errors drop sharply right after the first reward → below the always-rewarded group.
    3. → Rats learned the maze layout w/o food. Reward only gave a reason to use it.

```{attention} Q&A
:class: dropdown
*What was learned?*

- Spatial layout → [cognitive map](representation.md#cognitive-map).

*Was it accepted at once?*

- No. S–R theorists proposed hidden reinforcers (e.g., handling, exit from the maze) → long debate before the effect was accepted.

*How does it relate to RL?*

- [Model-based RL](../rl/model.md#model-based-rl): learn transitions w/o reward → new reward → replan at once.
- Model-free learner: needs many rewarded trials to propagate value → would show the slow curve.

*Pavlovian analog?*

- Sensory preconditioning (see [Classical Conditioning](#classical-conditioning) Q&A): $A$–$B$ link formed w/o any US.
```

&nbsp;

### Learned Helplessness
- **What**: Failure to escape avoidable aversive events after earlier uncontrollable aversive events. {cite:p}`seligman1967failure`
- **Why**: Original claim: animals learn that outcomes are independent of their responses → expect no control → passivity.
- **How**: Triadic design (dogs):
    1. **Escape group**: shocks in a harness; panel press ends the shock.
    2. **Yoked group**: identical shocks; own responses do nothing.
    3. **No-shock control**.
    4. Test: shuttle box w/ escapable shock → escape & control groups learn; yoked group often fails to escape.
    - Yoking equates shock exposure → deficit comes from uncontrollability, not shock.

```{attention} Q&A
:class: dropdown
*Has the original theory held up?*

- Caveat: its authors revised it 50 years later {cite:p}`maier2016learned`.
    - Passivity is the *default, unlearned* response to prolonged aversive events.
    - What is learned is *control*: detection of control (medial prefrontal cortex) inhibits the passivity response.
    - → "Learned helplessness" is closer to unlearned helplessness + learned control.

*Can it be prevented?*

- Yes. Prior escape experience → later inescapable shock causes less interference (**immunization**).

*How does it relate to RL?*

- If actions do not change outcomes, effort has no value → passivity is a rational default.
- Learning that actions matter (controllability) raises the value of acting.
```

&nbsp;

## Social Learning
- **What**: Learning from observing or interacting w/ other agents.

### Observational Learning
- **What**: Acquiring behavior by watching a model, w/o own practice or direct reinforcement. {cite:p}`bandura1961transmission`
- **Why**: Trial and error is slow & dangerous → copy what others already learned. Culture builds on it.
- **How**: Bandura's 4 subprocesses:
    1. **Attention**: notice the model's behavior.
    2. **Retention**: store it in symbolic/imaginal form.
    3. **Reproduction**: turn the stored form into action.
    4. **Motivation**: perform it if expected consequences are favorable.

```{note} Example
:class: dropdown
Bobo doll study:
- 72 nursery-school children, 37–69 months old.
- Groups: aggressive adult model (hits & kicks an inflatable Bobo doll w/ novel acts & phrases); non-aggressive model; no model.
- Then, mildly frustrated & left in a room w/ toys incl. Bobo; behavior observed through a one-way mirror.
- Aggressive-model group → copied the model's specific novel aggressive acts; other groups rarely did.
- Same-sex models had more influence, mainly for boys.
```

```{attention} Q&A
:class: dropdown
*Does seeing the model punished block learning?*

- No. It blocks *performance*. Children who saw the model punished imitated less, but reproduced the acts equally when offered incentives {cite:p}`bandura1965influence`.
- → Learning ≠ performance (same lesson as [latent learning](#latent-learning)).

*Limits of the Bobo doll evidence?*

- Hitting an inflatable toy ≠ real interpersonal aggression → limited ecological validity.

*Imitation vs emulation?*

- **Imitation**: copy the actions.
- **Emulation**: reproduce the outcome w/ own means. → [Overimitation](#overimitation).

*How does it relate to ML?*

- Imitation learning / behavior cloning ↔ imitation.
- Inverse RL (infer the demonstrator's goal, then optimize it) ↔ emulation.
```

&nbsp;

#### Overimitation
- **What**: Copying a demonstrator's causally irrelevant actions together w/ the relevant ones. {cite:p}`horner2005causal`
- **Why**: Puzzle: human children copy inefficient actions; chimpanzees drop them when irrelevance is visible.
    - Proposed reasons: assume opaque actions have causes; social affiliation & norm learning. Still debated.
- **How**:
    1. Model opens a puzzle box w/ irrelevant actions (e.g., poking a stick into a top compartment sealed off from the reward) + relevant ones (retrieving the reward through a front door).
    2. Opaque box: chimpanzees & children copy all actions.
    3. Transparent box (dead end visible): chimpanzees skip the irrelevant actions (emulation); children still copy them (imitation).

```{attention} Q&A
:class: dropdown
*Why can overimitation be adaptive?*

- High-fidelity copying preserves steps whose purpose is not yet understood → supports cumulative culture (ratchet effect).

*How does it relate to ML?*

- Behavior cloning also copies spurious features of demonstrations ("causal confusion") → same failure, no social motive.
```

&nbsp;

## Incidental Learning

### Statistical Learning
- **What**: Extraction of distributional regularities (e.g., transitional probabilities) from mere exposure, w/o instruction or feedback. {cite:p}`saffran1996statistical`
- **Why**: Fluent speech has no reliable pauses between words → the learner must find word boundaries from input statistics.
    - Challenges the view that language learning depends mostly on experience-independent mechanisms → [poverty of the stimulus](language.md#poverty-of-the-stimulus) debate.
- **How**:
    1. Track how often syllable $b$ follows syllable $a$.
    2. High transitional probability → inside a word. TP dip → word boundary.

```{note} Math
:class: dropdown
Transitional probability (forward):

$$
\text{TP}(b\mid a)=\frac{\text{freq}(ab)}{\text{freq}(a)}
$$

- $a,b$: Adjacent syllables, $a$ first.
- = bigram conditional probability. Segmentation rule: boundary at local TP minima.
```

```{note} Example
:class: dropdown
Saffran, Aslin & Newport (1996):
- 8-month-olds hear a synthesized, monotone stream of 4 trisyllabic nonsense words: *tupiro, golabu, bidaku, padoti*.
- No pauses or stress cues. Only 2 min of exposure.
- Within a word: TP = 1.0 (*bi* → *da* always). Between words: TP ≈ 0.33 (*ku* → 1 of 3 next words).
- Test: words vs nonwords/part-words → infants listen longer to the novel items → they segmented the stream.
```

````{important} Code
:class: dropdown
```python
import numpy as np
from collections import Counter

class TPSegmenter:
    def fit(self, syll):
        self.uni = Counter(syll[:-1])                       ## freq(a) as a left member of a pair
        self.bi = Counter(zip(syll[:-1], syll[1:]))         ## freq(ab)
        return self

    def tp(self, a, b):
        return self.bi[(a, b)] / self.uni[a]                ## forward TP(b | a)

    def segment(self, syll, thresh=0.5):
        words, cur = [], [syll[0]]
        for a, b in zip(syll[:-1], syll[1:]):
            if self.tp(a, b) < thresh:                      ## TP dip -> word boundary
                words.append("".join(cur))
                cur = []
            cur.append(b)
        words.append("".join(cur))
        return words

## Example: Saffran-style stream, 4 words in random order, no immediate repeats
rng = np.random.default_rng(0)
lex = [["tu", "pi", "ro"], ["go", "la", "bu"], ["bi", "da", "ku"], ["pa", "do", "ti"]]
order, prev = [], None
for _ in range(300):
    w = rng.choice([i for i in range(4) if i != prev])
    order.append(w)
    prev = w
stream = [s for w in order for s in lex[w]]
seg = TPSegmenter().fit(stream)
print(seg.tp("bi", "da"), round(seg.tp("ku", "pa"), 2))     ## 1.0 vs ~0.33
print(sorted(set(seg.segment(stream))))                     ## ['bidaku', 'golabu', 'padoti', 'tupiro']
```
````

```{attention} Q&A
:class: dropdown
*Is it language-specific?*

- No. Also found for tone sequences, visual shape sequences, & in non-human animals (e.g., tamarins, rats) → domain-general mechanism.

*Do learners compute TPs, or something else?*

- Debated. Chunking accounts: frequent syllable groups become memory chunks → same segmentation w/o explicit probability computation. → [Chunking](memory.md#chunking).

*Limits?*

- Lab streams are tiny & idealized: equal-length words, uniform frequencies, no noise.
- Real speech: variable word lengths, skewed frequencies, prosodic cues → how far TP alone scales is debated.

*How does it relate to tokenization?*

- [BPE](../nlp/token.md#bpe): merge frequent adjacent pairs → bottom-up chunking by *frequency*.
- TP segmentation: split at low *conditional* probability → boundaries from predictability.
- LM pretraining = statistical learning at scale, but w/ explicit next-token prediction & orders of magnitude more data.
```

&nbsp;

### Implicit Learning
- **What**: Learning complex structure w/o intent to learn & w/o reportable knowledge of that structure. {cite:p}`reber1989implicit`
- **Why**: Much knowledge (grammar, social cues, motor sequences) is used but cannot be stated → a learning mode that runs w/o awareness.
- **How**:
    - Incidental exposure to structured stimuli → later performance shows sensitivity to the structure → verbal report does not show the rule.
    - Paradigms: [artificial grammar learning](#artificial-grammar-learning), [serial reaction time task](#serial-reaction-time-task), [statistical learning](#statistical-learning).

```{attention} Q&A
:class: dropdown
*Is the knowledge really unconscious?*

- Contested. Awareness tests are often insensitive or probe different knowledge than the task uses → much "implicit" knowledge may be conscious fragments {cite:p}`shanks1994characteristics`.
- Proposed criteria for a valid awareness test:
    - **Information criterion**: test the same knowledge the task uses.
    - **Sensitivity criterion**: test as sensitively as the performance measure.

*Implicit learning vs implicit memory?*

- [Implicit memory](memory.md#implicit-memory): influence of a prior episode w/o recollection (e.g., priming).
- Implicit learning: abstraction of *structure* across many episodes.

*Evidence from amnesia?*

- Amnesic patients show sequence & grammar learning w/ impaired explicit memory → supports separate systems.
- Counter: single-system models (one memory signal drives both performance & report) fit many such dissociations → debate open.

*How does it relate to ML?*

- A trained network "knows" a grammar in its weights w/o explicit rules → classic [connectionist](foundations.md#connectionism) model of implicit knowledge.
```

&nbsp;

#### Artificial Grammar Learning
- **What**: Paradigm: memorize letter strings from a finite-state grammar → classify new strings as grammatical above chance, w/o stating the rules. {cite:p}`reber1967implicit`
- **Why**: Test implicit acquisition of rule-like structure under control. A novel grammar → no prior knowledge.
- **How**:
    1. Generate letter strings from a finite-state grammar (a small directed graph w/ letter-labeled edges).
    2. Study: memorize strings; no mention of rules.
    3. Inform participants that rules exist → classify new grammatical & ungrammatical strings.
    4. Result: above-chance accuracy, poor verbal rule report.

```{attention} Q&A
:class: dropdown
*Abstract rules or fragments?*

- Fragment account: knowledge of frequent bigrams/trigrams (chunks) can explain classification, & participants can partly report it {cite:p}`perruchet1990synthetic`.
- Abstraction account: transfer to a new letter set w/ the same structure stays above chance → some abstract structure.
- → Both kinds of knowledge likely contribute. Weighting is contested.

*How does it relate to ML?*

- Simple recurrent networks trained to predict the next letter learn Reber grammars → early connectionist model of implicit learning.
- Finite-state & formal grammars remain a standard probe of what sequence models can learn.
```

&nbsp;

#### Serial Reaction Time Task
- **What**: Paradigm: press the key matching a light at 1 of 4 positions; a hidden repeating sequence → RTs speed up specifically for that sequence. {cite:p}`nissen1987attentional`
- **Why**: Measure learning by *performance* (RT), not by report → detect learning w/o awareness.
- **How**:
    1. Cue appears at 1 of 4 positions → press the matching key fast.
    2. Sequence blocks: a 10-item sequence repeats.
    3. Switch to a random block → RT rises → the RT cost measures sequence learning.

```{attention} Q&A
:class: dropdown
*Key findings?*

- Patients w/ Korsakoff's amnesia learned the sequence (RT) despite poor awareness of the repetition.
- A concurrent tone-counting task impaired learning → implicit ≠ attention-free.

*Is it truly implicit?*

- Contested. Generation & recognition tests sometimes reveal partial explicit knowledge → same debate as [implicit learning](#implicit-learning).

*Relation to motor skill?*

- Sequence learning = core of motor skill → [serial order problem](execution.md#serial-order-problem).
```

&nbsp;

## Skill Acquisition
- **What**: Practice-driven improvement in speed, accuracy & efficiency of a task.

### Stages of Skill Acquisition
- **What**: 3 phases: cognitive → associative → autonomous. {cite:p}`fitts1967human`
- **Why**: Practice changes not only speed but the *kind* of processing: effortful, verbal control → automatic control.
- **How**:
    1. **Cognitive**: understand the task; rely on verbal instructions; slow; many errors; high [working memory](memory.md#working-memory-model) load.
    2. **Associative**: link cues to actions; errors ⬇️; learner starts to detect own errors.
    3. **Autonomous**: fast, low effort, little dual-task cost; hard to verbalize.

```{attention} Q&A
:class: dropdown
*What mechanism drives the shift?*

- [ACT-R](foundations.md#act-r) knowledge compilation: declarative facts → task-specific production rules → no retrieval of instructions.
- Instance theory: [automaticity](execution.md#automaticity) = direct retrieval of stored past solutions replaces the slow algorithm.

*Can autonomy be undone?*

- Yes. Explicit attention to an autonomous skill (e.g., under pressure) can disrupt it → "choking".

*Are the stages discrete?*

- No. Continuous gradient. Descriptive, not a mechanism.

*How does it relate to AI?*

- Slow search distilled into a fast policy: [AlphaZero](../rl/model.md#alphazero) trains its network toward MCTS outputs → deliberate → automatic.
```

&nbsp;

### Power Law of Practice
- **What**: Proposed regularity: task time ≈ power function of #practice trials. {cite:p}`newell1981mechanisms`
- **Why**: Ubiquity. Diminishing-returns curves appear across perceptual, motor & cognitive tasks → a common learning mechanism?
- **How**: Large early gains → ever-smaller gains → straight line on log-log axes.
    - Newell & Rosenbloom's chunking account: the learner builds ever-larger chunks; larger patterns recur less often → diminishing returns.

```{note} Math
:class: dropdown
Notations:
- Misc:
    - $N$: #practice trials so far.
    - $T_N$: Task time on trial $N$.
    - $a$: Asymptotic time.
    - $b$: Range of improvement.
    - $N_0$: Prior practice (trial equivalents).
    - $c$: Learning rate.

Override: uppercase $N$, $T_N$ are scalars (standard practice-law notation).

Power vs exponential:

$$
T_N=a+b(N+N_0)^{-c}\qquad\text{vs}\qquad T_N=a+be^{-cN}
$$

Relative learning rate:

$$
-\frac{dT_N/dN}{T_N-a}=\begin{cases}\dfrac{c}{N+N_0} & \text{power: falls w/ practice}\\[2mm] c & \text{exponential: constant}\end{cases}
$$
```

```{tip} Derivation
:class: dropdown
*Why can averaging exponential learners produce a power law?*

1. Each learner: $T_N-a=be^{-cN}$; learners differ in rate $c$.
2. Let $c\sim\text{Gamma}(k,\theta)$ across learners (shape $k$, scale $\theta$).
3. Group mean: $\mathbb{E}[be^{-cN}]=b\,\mathbb{E}[e^{-cN}]=b(1+\theta N)^{-k}$ (Gamma moment-generating function at $-N$).
4. $b(1+\theta N)^{-k}=b\theta^{-k}(N+1/\theta)^{-k}$ → power law w/ $N_0=1/\theta$, exponent $k$.
5. → A power-law group curve does not imply power-law individuals. Fast learners finish early → the mixture's relative rate falls.
```

```{note} Example
:class: dropdown
$T_N=2+8N^{-0.5}$ s ($N_0=0$):
- $N=1$: 10 s. $N=4$: 6 s. $N=100$: 2.8 s. $N=10{,}000$: 2.08 s.
- First 3 extra trials save 4 s. Trials 100 → 10,000 save 0.72 s.
```

```{attention} Q&A
:class: dropdown
*Is it really a power law?*

- Caveat: across 40 data sets (475 subjects), exponential functions fit individual learning series better; averaging biased fits toward the power function {cite:p}`heathcote2000power`.
- → "Law of practice" is robust as diminishing returns. The exact functional form is contested.

*Does practice improve without limit?*

- No. Curves approach $a$. Plateaus also occur, e.g., before a change of strategy.

*How does it relate to ML?*

- [Scaling laws](../nlp/models.md#scaling-laws): loss falls as a power law in data, params & compute → same diminishing-returns shape.
- Same mixture logic: many sub-skills learned at different rates can sum to a power-law curve.
```

&nbsp;

### Deliberate Practice
- **What**: Effortful practice designed to fix specific weaknesses, w/ immediate feedback & repetition, usually designed by a teacher. {cite:p}`ericsson1993role`
- **Why**: Ericsson's claim: differences in expert performance mainly reflect accumulated deliberate practice, not innate talent.
    - Mere experience ≠ improvement → *how* one practices matters, not only *how long*.
- **How**:
    1. Set a well-defined goal just beyond the current level.
    2. Get immediate, informative feedback.
    3. Repeat & refine; focus on errors.
    4. Effortful & not inherently enjoyable → only a limited amount per day is sustainable.

```{note} Example
:class: dropdown
Berlin music academy violinists (estimated cumulative solitary practice by age 18):
- Best violinists: ≈ 7,410 h.
- Good violinists: ≈ 5,301 h.
- Future music teachers: ≈ 3,420 h.
- Popular "10,000-hour rule" = an oversimplification of the best group's *average* estimate by age 20.
```

```{attention} Q&A
:class: dropdown
*How much performance variance does it explain?*

- Caveat: a meta-analysis found deliberate practice explained 26% (games), 21% (music), 18% (sports), 4% (education), <1% (professions) {cite:p}`macnamara2014deliberate`.
- → Important, but not the dominant factor. Other factors (e.g., starting age, abilities) also matter.
- Ericsson replied that the meta-analysis used too loose a definition of deliberate practice → definition debate is open.

*How does it relate to desirable difficulties?*

- Both: effortful, error-prone practice → better long-term learning than easy repetition → [desirable difficulties](memory.md#desirable-difficulties).

*How does it relate to expertise?*

- Practice builds domain-specific chunks & retrieval structures → [expertise](reasoning.md#expertise).

*ML analog?*

- Train on examples just beyond current competence (hard-example mining, adaptive curricula) → same as targeting the [zone of proximal development](#zone-of-proximal-development).
```

&nbsp;

### Perceptual Learning
- **What**: Long-lasting improvement in perceptual discrimination from practice or experience. {cite:p}`gibson1955perceptual`
- **Why**: Experts perceive differences novices miss (e.g., radiologists, wine tasters) → perception is tuned by experience.
    - Gibsons' view: learning = **differentiation** (find distinguishing features), not **enrichment** (add associations to a fixed percept).
- **How**:
    - Practice a discrimination → weight shifts to diagnostic features → thresholds ⬇️.
    - Often slow & specific to the trained stimulus parameters.

```{attention} Q&A
:class: dropdown
*Specific or general?*

- Texture-discrimination learning was local to the trained retinal position, specific to background orientation, & strongly monocular → change at an early visual level {cite:p}`karni1991where`.
- Later work: specificity varies w/ task difficulty & training regime → not fixed.

*Change in representation or in readout?*

- Debated. Early-representation change vs reweighting of a fixed representation by the decision stage.
- ML analogy: full fine-tuning vs linear probing on frozen features.

*Perceptual learning vs perceptual adaptation?*

- [Perceptual adaptation](perception.md#perceptual-adaptation): short-term recalibration (aftereffects).
- Perceptual learning: long-term improvement in discrimination.

*Relation to categorical perception?*

- Category training can sharpen discrimination across the learned boundary → acquired [categorical perception](perception.md#categorical-perception).
```

&nbsp;

## Transfer

### Transfer of Learning
- **What**: Effect of learning in one task or context on performance in another; positive or negative. {cite:p}`thorndike1901influence`
- **Why**: Education assumes it.
    - The **formal discipline** doctrine (e.g., Latin & geometry "train the mind") predicted broad transfer → Thorndike & Woodworth tested it.
- **How**: **Identical elements**: transfer ∝ shared stimulus–response elements between tasks.

```{note} Example
:class: dropdown
- Practice estimating areas of rectangles (10–100 cm²) → large gain on the trained items.
- Test on other sizes & shapes → much smaller gain.
- → Improvement is specific, not a general "estimation faculty".
```

```{attention} Q&A
:class: dropdown
*What is negative transfer?*

- Old learning hurts new learning (e.g., switching keyboard layouts or driving sides) → [interference](memory.md#interference).

*Are identical elements enough?*

- No. Understanding a general principle also transfers.
- Analogical transfer needs the learner to *notice* the analogy → [analogical transfer](reasoning.md#analogical-transfer).

*How does it relate to ML?*

- Transfer learning / fine-tuning: shared representations ↔ shared elements. Negative transfer also exists in ML.
```

&nbsp;

#### Far Transfer
- **What**: Transfer between dissimilar tasks or contexts, located on 9 dimensions of content & context. {cite:p}`barnett2002when`
- **Why**: A century of far-transfer debate stalled because "far" was undefined → a taxonomy to compare studies.
- **How**: Rate each study on each dimension from near to far (see table).

```{dropdown} Table: Barnett & Ceci Taxonomy
| Group | Dimension |
|:--|:--|
| Content (what transfers) | Learned skill |
| | Performance change |
| | Memory demands |
| Context (when & where) | Knowledge domain |
| | Physical context |
| | Temporal context |
| | Functional context |
| | Social context |
| | Modality |
```

```{attention} Q&A
:class: dropdown
*Does brain training transfer?*

- Extensive evidence for gains on trained tasks; less for closely related tasks; little for distant tasks or everyday cognition {cite:p}`simons2016do`.

*Why is far transfer rare?*

- Knowledge is encoded w/ its context → the new context lacks retrieval cues → [encoding specificity](memory.md#encoding-specificity).
- Surface features dominate retrieval; deep structure is often not noticed.
```

&nbsp;

### Learning to Learn
- **What**: Faster learning of new problems after experience w/ many problems of the same type (**learning set**). {cite:p}`harlow1949formation`
- **Why**: Experience changes the *learning process* itself, not only knowledge.
    - Bridges trial-and-error (early problems) & "insight" (late problems).
- **How**:
    1. Each problem: 2 new objects; one always covers food; left/right position varies.
    2. Few trials per problem; hundreds of different problems.
    3. Early problems: slow, gradual curves.
    4. Late problems: trial 1 is a guess → trial 2 near perfect.

```{note} Example
:class: dropdown
- 8 rhesus monkeys, 344 object-discrimination problems.
- Trial-2 accuracy rose from chance (50%) across blocks of problems to ≈ 95%.
- Learned strategy: **win-stay, lose-shift** w/ respect to the object, not the position.
```

```{attention} Q&A
:class: dropdown
*What is learned?*

- A strategy, not object values: use trial 1's outcome → stay or switch.
- Also suppression of error tendencies (e.g., position habits).

*How does it relate to ML?*

- = Meta-learning. A meta-RL recurrent network reproduced Harlow's learning-set behavior w/ new images {cite:p}`wang2018prefrontal`.
    - Outer loop (slow weight learning) → builds an inner learner (fast activation dynamics).
- LLM in-context learning has the same 2-timescale structure.
```

&nbsp;

## Development

### Piaget's Stages
- **What**: Cognitive development as 4 ordered, qualitatively different stages, built by the child's own activity. {cite:p}`piaget1969psychology`
- **Why**: Children are not adults w/ less knowledge → they reason w/ different structures.
- **How**:
    - **Mechanisms**:
        - **Assimilation**: fit new input into existing schemes.
        - **Accommodation**: change schemes to fit new input.
        - **Equilibration**: resolve conflict between the two → next level.
    - **Stages** (approx. ages):
        1. Sensorimotor (0–2 y): action-based knowledge; object permanence develops.
        2. Preoperational (2–7 y): symbols & language; egocentrism; no conservation.
        3. Concrete operational (7–11 y): logical operations on concrete objects; conservation.
        4. Formal operational (11+ y): abstract & hypothetical reasoning.

```{note} Example
:class: dropdown
- **Conservation of liquid**: pour equal water into a taller, thinner glass → preoperational child says "more" (attends to height only). Concrete-operational child says "same" (reversibility).
- **A-not-B error** (≈ 8–12 months): toy hidden at A several times → then hidden at B in full view → infant still searches at A.
```

```{attention} Q&A
:class: dropdown
*What holds up?*

- Active, constructive learner. Ordered progressions on many tasks replicate.

*What failed?*

- Caveat: Piaget underestimated infants. In violation-of-expectation studies, 5-month-olds looked longer when a screen appeared to rotate through a hidden box {cite:p}`baillargeon1985object`.
    - Interpretation contested: looking time may reflect perceptual novelty, not object knowledge.
- Development is more gradual & domain-specific than global stages → [core knowledge](representation.md#core-knowledge) view.
- Formal operations are not reached by all adults in all domains.

*Piaget vs Vygotsky?*

- Piaget: individual construction; development enables learning.
- Vygotsky: social construction; learning leads development → [ZPD](#zone-of-proximal-development).
```

&nbsp;

### Zone of Proximal Development
- **What**: Gap between what a learner achieves alone & what they achieve w/ guidance from a more capable person. {cite:p}`vygotsky1978mind`
- **Why**: Tests of independent performance measure only finished development → the ZPD shows *maturing* functions → where instruction helps most.
    - Vygotsky: learning leads development. Higher mental functions start social, then become internal.
- **How**:
    1. Assess the independent level.
    2. Assess the assisted level (hints, prompts, collaboration).
    3. Teach in between → support fades as the learner internalizes it → assisted level becomes the new independent level.

```{attention} Q&A
:class: dropdown
*What happens outside the zone?*

- Below: task already mastered → little growth.
- Above: learner cannot benefit even w/ help.

*Is it precisely measurable?*

- Loosely defined. Dynamic assessment (test → help → retest) operationalizes it. Critics call the concept vague.

*What is internalization?*

- Social speech → private speech (child talks aloud to self) → inner speech → self-regulation.
- Piaget saw such speech as egocentric. Vygotsky saw it as a tool for thought.

*How does it relate to ML?*

- Curriculum learning & automatic curricula: pick tasks of intermediate difficulty, where success is possible but not yet reliable → same principle.
```

&nbsp;

#### Scaffolding
- **What**: Tutor support that takes over task elements beyond the learner's current capacity, then fades. {cite:p}`wood1976role`
- **Why**: Specify *how* help inside the ZPD works.
    - The term is from Wood, Bruner & Ross, not from Vygotsky.
- **How**: 6 tutor functions:
    1. **Recruitment**: engage the learner's interest.
    2. **Reduction in degrees of freedom**: simplify the task.
    3. **Direction maintenance**: keep the learner on the goal.
    4. **Marking critical features**: point out what matters.
    5. **Frustration control**: reduce stress w/o creating dependence.
    6. **Demonstration**: model an idealized solution.

```{attention} Q&A
:class: dropdown
*What is the original task?*

- A tutor helped 3-, 4- & 5-year-olds build a pyramid from interlocking wooden blocks.

*How should support adapt?*

- Contingent tutoring: more help after failure, less after success → support tracks the current level.
```

&nbsp;
