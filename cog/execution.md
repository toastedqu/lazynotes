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
# Execution & Control
Intention → control → action plan → movement → self-monitoring.
Dual-task limits live in [Attention](attention.md#dual-task-interference). Choice-RT models live in [Judgment & Decision-Making](decision.md#drift-diffusion-model).

&nbsp;

## Cognitive Control
- **What**: Goal-directed regulation of thought & action against habit, distraction & conflict.

### Executive Functions
- **What**: Correlated but separable control abilities: shifting, updating, inhibition {cite:p}`miyake2000unity`.
- **Why**: "Executive" / "frontal" tasks are a grab bag.
    - **Task impurity**: every EF task also loads on non-EF processes (color naming, speed, verbal skill) → 1 task score ≠ 1 function.
- **How**:
    1. Give several simple tasks per putative function.
    2. Extract latent factors (confirmatory factor analysis) → task-specific variance drops out.
    3. Test structure: factors correlate (**unity**) but do not merge into 1 factor (**diversity**).
    4. Predict complex "frontal" tasks from the latent factors.

```{note} Example
:class: dropdown
Miyake et al. 2000: 137 college students.

| Function | Tasks |
|:--|:--|
| **Shifting** | Plus-minus (alternate +3 / −3), number-letter, local-global |
| **Updating** | Keep-track (last word per category), tone monitoring, letter memory |
| **Inhibition** | Antisaccade, stop-signal, Stroop |

Complex tasks:
- Wisconsin Card Sorting → Shifting.
- Tower of Hanoi → Inhibition.
- Random number generation → Inhibition & Updating.
- Operation span → Updating.
- Dual-tasking → none of the 3.
```

```{attention} Q&A
:class: dropdown
*How did the model change after 2000?*

- Bifactor "unity/diversity" model: **Common EF** + updating-specific + shifting-specific {cite:p}`friedman2017unity`.
- No inhibition-specific factor remains → inhibition ≈ common EF.
- Common EF ≈ ability to maintain a goal & use it to bias lower-level processing.

*Is EF the same as intelligence ($g$)?*

- No. Latent EFs correlate w/ $g$ but are separable.
- Updating-specific variance relates most to $g$.

*Why did dual-tasking load on none of the 3?*

- Coordination of 2 concurrent tasks ≠ shifting, updating or inhibition → candidate separate function.
- → [dual-task interference](attention.md#dual-task-interference).

*Why not measure EF with 1 good task?*

- Task impurity → 1 task mixes EF & non-EF variance.
- **Reliability paradox** (Hedge, Powell & Sumner 2018): robust effects (e.g., Stroop) ← low between-person variance → poor test-retest reliability → weak individual-difference correlations.
- → Use latent variables or many trials.

*How does it relate to working memory?*

- Updating ≈ maintain + replace WM content.
- Common EF ≈ "central executive" of the [working memory model](memory.md#working-memory-model).
```

&nbsp;

### Automaticity
- **What**: Fast, parallel, low-effort, hard-to-stop processing, produced by consistent practice {cite:p}`schneider1977controlled`.
- **Why**: Controlled processing is serial & capacity-limited.
    - Practice must convert costly control into cheap routines → frees capacity for new demands.
- **How**:
    1. **Controlled**: serial, effortful, flexible, capacity-limited.
    2. **Consistent mapping (CM)**: an item is always a target, never a distractor → practice → automatic detection.
    3. **Varied mapping (VM)**: items swap roles across trials → processing stays controlled.

```{note} Example
:class: dropdown
Schneider & Shiffrin search task:
- Memory set: 1–4 characters (e.g., `3 7`).
- Display frame: 1–4 characters (e.g., `K 3 M R`).
- Task: detect whether any memory-set item is present.

Result:
- CM after training → load (memory set × frame size) barely affects detection.
- VM → performance drops steeply w/ load → serial comparison.
```

```{attention} Q&A
:class: dropdown
*Can an automatic process be stopped?*

- Hard. After long CM training, reverse roles (old targets → distractors) → large, persistent interference {cite:p}`shiffrin1977controlled`.
- Old targets keep capturing attention → "automatic attention response".

*Is automaticity all-or-none?*

- No. The criteria (fast, effortless, unintentional, unconscious, uncontrollable) do not always co-occur.
- → Treat automaticity as graded & feature-specific (Moors & De Houwer 2006).

*Alternative account?*

- **Instance theory** (Logan 1988): automatic = direct retrieval of a stored past solution, not faster computation.
- Race among stored instances → RT ⬇️ as a power function of practice → [power law of practice](learning.md#power-law-of-practice).

*How does it relate to skills & habits?*

- Automatization = last stage of [skill acquisition](learning.md#stages-of-skill-acquisition).
- Habit vs goal-directed action → [learning](learning.md#goal-directed-vs-habitual-control).
- Type 1 vs Type 2 processing → [dual-process theory](reasoning.md#dual-process-theory).

*How does this relate to ML?*

- Automatization ≈ **amortization**: slow search result → cached fast policy.
- E.g., [AlphaZero](../rl/model.md#alphazero) distills MCTS into a policy net.
- Same cost: cached policy fails when the mapping changes ≈ CM reversal.
```

&nbsp;

### Response Conflict
- **What**: Slower, error-prone responses when an irrelevant stimulus feature activates a competing response.
- **Why**: Irrelevant information is processed up to the response stage → selection is incomplete.
    - → Standard probe of cognitive control.
- **How**:
    1. Relevant & irrelevant features activate responses in parallel.
    2. **Congruent**: same response → facilitation.
    3. **Incongruent**: competing responses → conflict must be resolved → RT⬆️, errors⬆️.
    4. **Congruency effect** = RT(incongruent) − RT(congruent).

```{dropdown} Table: Conflict Tasks
| Task | Relevant feature | Irrelevant feature | Overlap source |
|:--|:--|:--|:--|
| Stroop | Ink color | Word meaning | Word & ink both name colors; word also maps to a response |
| Flanker | Central item | Flanking items | Flankers map to a response |
| Simon | Non-spatial feature (e.g., color) | Stimulus location | Location ↔ response side |
```

```{attention} Q&A
:class: dropdown
*Why not ignore the irrelevant feature?*

- Practiced mappings run automatically & in parallel → irrelevant activation reaches the response stage before selection is complete.

*Is the conflict perceptual or response-level?*

- Mostly response-level: flankers from the *opposite* response set interfere more than flankers from the *same* response set.

*Do all conflict effects have the same time course?*

- No. Stroop & flanker effects grow for slower responses.
- Simon effect often shrinks for slower responses → location code decays fast (De Jong, Liang & Lauber 1994).

*Same mechanism for all 3?*

- Partly. Dimensional-overlap taxonomy (Kornblum, Hasbroucq & Osman 1990): Simon = stimulus–response overlap only; Stroop = stimulus–stimulus + stimulus–response overlap.
- Low correlations across tasks between people → no single "interference control" ability (Rey-Mermet, Gade & Oberauer 2018).
```

&nbsp;

#### Stroop Effect
- **What**: Slower naming of a word's ink color when the word names another color {cite:p}`stroop1935studies`.
- **Why**: Word reading is more practiced than color naming → the irrelevant word wins the race to the response.
- **How**: "RED" printed in blue → say "blue" → slower & more errors than for a blue patch.

```{note} Example
:class: dropdown
Stroop 1935 (100 items per card):
- Name ink: color squares 63.3 s vs incongruent color words 110.3 s → +47.0 s (+74%).
- Read words: black ink vs incongruent ink → +2.3 s (+5.6%) → not reliable.
- → Strong asymmetry: words disrupt color naming; colors barely disrupt reading.
```

```{attention} Q&A
:class: dropdown
*Why the asymmetry?*

- **Relative speed**: word code is ready first → interferes w/ slower color code.
- **Automaticity**: reading is more practiced → obligatory.
- Neither account fits all data; parallel graded-pathway models fit best {cite:p}`macleod1991half`.

*Facilitation vs interference?*

- Congruent vs neutral facilitation < incongruent vs neutral interference.

*Do non-color words interfere?*

- Yes, graded: color words > color-associated words (e.g., "sky") > neutral words.

*Computational model?*

- PDP model (Cohen, Dunbar & McClelland 1990): word pathway has stronger weights; task-demand units bias the color pathway.
- → Basis of [conflict monitoring theory](#conflict-monitoring-theory).
```

&nbsp;

#### Flanker Effect
- **What**: Slower responses to a central target when flanking items map to the other response {cite:p}`eriksen1974effects`.
- **Why**: Spatial attention cannot fully exclude nearby items → flankers activate their own responses.
- **How**: Respond to the center only: `<<<<<` (congruent) vs `<<><<` (incongruent) → incongruent slower.

```{note} Example
:class: dropdown
Eriksen & Eriksen 1974:
- Target letters: H, K → one lever; S, C → other lever.
- Display: target in the center, 3 noise letters on each side (e.g., `SSSHSSS`), 1 s exposure.
- Opposite-set noise → slowest; same-set noise → less slowing; noise from neither set but w/ set-related features → intermediate.
- RT ⬇️ as letter spacing ⬆️.
```

```{attention} Q&A
:class: dropdown
*What does spacing tell us?*

- Interference shrinks w/ distance → spatial selection has limited resolution.
- → [spotlight & zoom lens](attention.md#spotlight-zoom-lens).

*Why is it used so widely?*

- Simple, language-free, works across ages & species → standard probe of interference control & conflict adaptation.
```

&nbsp;

#### Simon Effect
- **What**: Faster responses when stimulus location matches response side, though location is task-irrelevant {cite:p}`simon1967auditory`.
- **Why**: Location automatically activates the spatially corresponding response.
- **How**: Left key for red, right key for green → red on the right → slower than red on the left.

```{note} Example
:class: dropdown
Simon & Rudell 1967:
- Word "left" or "right" played to 1 ear; press the key the word names.
- Ear = irrelevant.
- RT faster when ear matches word content.
- Ear made predictable → RT faster & effect smaller, but not gone.
```

```{attention} Q&A
:class: dropdown
*Why does it matter?*

- Conflict w/o semantic overlap → pure stimulus–response spatial compatibility.

*Mechanism?*

- **Dual route**: direct, unconditional route (location → same-side response) vs indirect, rule-based route (color → assigned response).
- Routes disagree → conflict.

*How does it relate to TEC?*

- Stimulus & response share a spatial feature code → overlap → [Theory of Event Coding](#theory-of-event-coding).
```

&nbsp;

### Conflict Monitoring Theory
- **What**: Detect response conflict → raise top-down control {cite:p}`botvinick2001conflict`.
- **Why**: Homunculus problem: what decides *when* to apply control?
    - → A conflict signal tells the system when control is needed, w/o an intelligent controller.
- **How**:
    1. Monitor computes conflict = co-activation of incompatible responses (Hopfield energy; for 2 mutually inhibitory units ∝ $a_1a_2$).
    2. High conflict → stronger task-relevant bias on the next trials.
    3. Bias ⬆️ → irrelevant-feature influence ⬇️ → conflict ⬇️ → closed feedback loop.
    4. Brain mapping (one fragment): monitor ↔ anterior cingulate; control ↔ lateral prefrontal cortex.

```{attention} Q&A
:class: dropdown
*What does it explain?*

- [Congruency sequence effect](#congruency-sequence-effect).
- Proportion-congruency effect: mostly incongruent blocks → smaller Stroop effect.
- Post-error slowing: errors = high-conflict events → more caution after them.

*Is the anterior cingulate a conflict detector?*

- Contested. Rival accounts: error-likelihood prediction, response–outcome prediction (PRO model), [EVC](#expected-value-of-control).

*Limits?*

- Explains *when* to raise control, not *which* control or *how much*.
- Conflict is one cost signal among many (errors, reward, effort) → EVC generalizes it.

*How does this relate to AI systems?*

- Design analogy: disagreement among sampled answers (self-consistency) → trigger more verification or compute.
```

&nbsp;

#### Congruency Sequence Effect
- **What**: Smaller congruency effect after an incongruent trial than after a congruent trial {cite:p}`gratton1992optimizing`.
- **Why**: Candidate signature of trial-by-trial control adjustment.
- **How**: Compare (cI − cC) vs (iI − iC). Lowercase = previous trial, uppercase = current trial.

```{attention} Q&A
:class: dropdown
*Is it really control?*

- Partly. Confounds: stimulus & response repetitions, feature-binding effects (Mayr, Awh & Laurey 2003; Hommel et al. 2004).
- Confound-minimized designs still show a CSE in some tasks (e.g., prime-probe) → control contributes, but less than first thought.

*Why does it matter?*

- Main behavioral evidence for conflict-driven adaptation → load-bearing for conflict monitoring theory.
```

&nbsp;

### Proactive vs Reactive Control
- **What**: 2 control modes: sustained goal maintenance before conflict (proactive) vs transient goal reactivation after conflict (reactive) {cite:p}`braver2012variable`.
- **Why**: Control varies within a person, between people & between groups.
    - 1 mode-switch dimension explains all 3 sources.
- **How**:
    - **Proactive**: hold context in WM → bias processing before the stimulus. Early, effective, costly.
    - **Reactive**: retrieve the goal only when interference appears. Late, cheap, error-prone.

```{note} Example
:class: dropdown
AX-CPT: cue letter, then probe letter. Target = A followed by X.

| Trial | Proactive (cue-driven) | Reactive (probe-driven) |
|:--|:--|:--|
| AX (target) | Fast, correct | Fast, correct |
| AY | Errors/slow ← expects X | Fine |
| BX | Fine ← cue says "no target" | Errors/slow ← X pulls "target" |
| BY | Fine | Fine |
```

```{attention} Q&A
:class: dropdown
*Why not always be proactive?*

- Sustained maintenance is costly & needs WM capacity.
- Rare conflict → reactive mode is cheaper → cost–benefit choice → [EVC](#expected-value-of-control).

*Who shifts?*

- Older adults & young children → more reactive.
- Higher WM capacity, reward incentives → more proactive.
```

&nbsp;

### Task Switching
- **What**: Performance cost of changing between tasks on the same stimuli {cite:p}`rogers1995costs`.
- **Why**: Measures **task-set reconfiguration**: how fast control reprograms the stimulus → response mapping.
- **How**:
    1. 2 tasks on the same stimulus (e.g., letter: vowel/consonant; digit: odd/even).
    2. Predictable alternating runs (AABB...) → compare switch vs repeat trials within 1 block.
    3. **Switch cost** = RT(switch) − RT(repeat).
    4. Vary the preparation interval → separate preparable from residual cost.

```{note} Example
:class: dropdown
Rogers & Monsell 1995, alternating-runs paradigm:
- 2×2 grid; character pair (e.g., `G7`) moves clockwise, 1 cell per trial.
- Top cells → classify the letter; bottom cells → classify the digit.
- → Task changes every 2nd trial, fully predictable.
```

```{attention} Q&A
:class: dropdown
*Why is there a residual cost?*

- Longer preparation → switch cost ⬇️, then plateaus above 0.
- **Reconfiguration**: part of the reconfiguration needs the stimulus (exogenous component).
- **Task-set inertia** (Allport, Styles & Hsieh 1994): the previous task set carries over as proactive interference.

*Where is the cost?*

- Mostly on the 1st trial of a new run → reconfiguration is a one-off step.

*Switch cost vs mixing cost?*

- Switch cost: switch vs repeat trials in mixed blocks.
- Mixing cost: repeat trials in mixed blocks vs pure blocks → cost of keeping 2 task sets ready.
- Jersild 1927 compared pure vs alternating lists → confounds both.

*Backward inhibition?*

- Sequence ABA slower than CBA → the abandoned task set is actively inhibited (Mayr & Keele 2000).

*Relation to EF?*

- Switch costs load on the **shifting** factor of [executive functions](#executive-functions).
```

&nbsp;

### Stop-Signal Paradigm
- **What**: Measure response inhibition: cancel a prepared response after a stop cue {cite:p}`logan1984on`.
- **Why**: Successful inhibition leaves no response → its latency is unobservable.
    - The race model infers it.
- **How**:
    1. **Go task**: choice RT on most trials.
    2. On a minority of trials (~25%), a stop signal follows the go stimulus after a delay (**SSD**).
    3. **Independent race model**: go process vs stop process (starts at SSD). The 1st to finish wins.
    4. Track SSD (success → SSD⬆️, failure → SSD⬇️) → $p(\text{respond}|\text{signal})\approx0.5$.
    5. Estimate **SSRT** (stop-signal reaction time) from the go-RT distribution.

```{note} Math
:class: dropdown
Notations:
- Misc:
    - $F_\text{go}$: CDF of go RT.
    - $t_\text{SSD}$: Stop-signal delay.
    - $p_r(t_\text{SSD})$: $p(\text{respond}|\text{signal})$ at that delay.

Race (constant SSRT simplification):

$$
p_r(t_\text{SSD})=F_\text{go}(t_\text{SSD}+\text{SSRT})
$$

Integration method:

$$
\widehat{\text{SSRT}}=F_\text{go}^{-1}\big(p_r(t_\text{SSD})\big)-t_\text{SSD}
$$

- $F_\text{go}^{-1}$: Quantile function of go RT; go omissions replaced by the max RT.
```

````{important} Code
:class: dropdown
```python
import numpy as np

class IndependentRace:
    def __init__(self, go_mu=500.0, go_sd=100.0, ssrt=200.0, seed=0):
        self.go_mu, self.go_sd, self.ssrt = go_mu, go_sd, ssrt
        self.rng = np.random.default_rng(seed)

    def go_rts(self, n):
        return self.rng.normal(self.go_mu, self.go_sd, n)

    def p_respond(self, ssd, n=100_000):
        ## stop runner finishes at SSD + SSRT; go wins if it finishes first
        return np.mean(self.go_rts(n) < ssd + self.ssrt)

    @staticmethod
    def ssrt_integration(go_rts, ssd, p_resp):
        ## p_resp quantile of go RTs = finishing time of the stop runner
        return np.quantile(go_rts, p_resp) - ssd

## Example
race = IndependentRace()
ssd = 250.0
p = race.p_respond(ssd)  ## P(go RT < 450) = Phi(-0.5) ~ 0.31
print(round(p, 2))
print(round(race.ssrt_integration(race.go_rts(100_000), ssd, p)))  ## ~200 -> true SSRT recovered
```
````

```{attention} Q&A
:class: dropdown
*Assumptions?*

- **Context independence**: go-RT distribution is the same on go & stop trials.
- **Stochastic independence**: go & stop finishing times are independent.
- Check: signal-respond RTs < mean go RT ← only fast go runners beat the stop runner.

*Which estimation method?*

- Integration w/ replacement of go omissions → least biased & most reliable in simulations {cite:p}`verbruggen2019consensus`.
- Mean method (mean go RT − mean SSD) → biased when the go-RT distribution is skewed.
- ❌Estimate SSRT when $p_r$ is far from 0.5 or go omissions are frequent.

*When does the race model fail?*

- Very short SSDs → context independence is violated (Bissett et al. 2021).
- Neural data show strong go–stop interaction → **interactive race** (Boucher et al. 2007): independent for most of the race, then brief strong inhibition → same behavior.

*Why stop signals on a minority of trials?*

- Frequent stops → participants wait for the signal → go RT⬆️ → SSRT estimate invalid.
```

&nbsp;

### Supervisory Attentional System
- **What**: 2-level action control: automatic competition among routines (contention scheduling) + a supervisor that biases it when routines fail {cite:p}`norman1986attention`.
- **Why**: Routine actions need no attention. Novel, dangerous or habit-opposing actions need deliberate control.
    - 1 model must cover both & the switch between them.
- **How**:
    1. Action **schemas** (routines) are activated by triggers (perception, other schemas).
    2. **Contention scheduling**: lateral inhibition among schemas → most active schema runs. Automatic.
    3. **SAS**: adds activation/inhibition to schemas for planning, error correction, novel sequences, danger, overcoming strong habits.
    4. SAS disengaged → behavior follows the strongest environmental triggers.

```{attention} Q&A
:class: dropdown
*Evidence?*

- Frontal-lobe patients: **utilization behavior** (use objects only because they are present), perseveration, distractibility.
- → Contention scheduling intact, supervision impaired.

*How does it relate to working memory?*

- Baddeley adopted the SAS as a model of the central executive → [working memory model](memory.md#working-memory-model).

*How does it relate to errors?*

- Routines w/o supervision at choice points → [action slips](#action-slips).

*Critique?*

- SAS = homunculus: it names the controller but does not explain it.
- Later work fractionated the SAS into separate supervisory processes (Shallice & Burgess 1996).
- [Conflict monitoring](#conflict-monitoring-theory) & [EVC](#expected-value-of-control) formalize *when* & *how much* to supervise.

*How does this relate to AI agents?*

- Same 2-level split: fast reactive policy (routine tool calls) + slow supervisor (planner/critic) that intervenes on novelty, errors or risk.
- Options in hierarchical RL ≈ schemas.
```

&nbsp;

### Expected Value of Control
- **What**: Allocate control by cost–benefit: pick the control signal w/ max expected payoff − effort cost {cite:p}`shenhav2013expected`.
- **Why**: Control is limited & feels costly.
    - → The system must decide *whether*, *which* & *how much* control to apply.
- **How**:
    1. Candidate control signal = identity (which task) + intensity (how much).
    2. Predict outcome probabilities under each signal.
    3. EVC = expected payoff − intrinsic cost (cost ⬆️ w/ intensity).
    4. Apply the max-EVC signal → monitor outcomes (conflict, errors, reward) → update estimates.

```{note} Math
:class: dropdown
Notations:
- Misc:
    - $s$: Control signal (identity + intensity).
    - $o_i$: $i$-th possible outcome.
    - $r(o)$: Immediate reward of outcome $o$.
    - $\gamma$: Discount factor.

Objective:

$$
\text{EVC}(s,\text{state})=\sum_i P(o_i|s,\text{state})\,V(o_i)-\text{Cost}(s)
$$

$$
s^*=\arg\max_s\text{EVC}(s,\text{state}),
\qquad
V(o)=r(o)+\gamma\max_{s'}\text{EVC}(s',o)
$$

- $V(o)$: Outcome value; recursive → Bellman-style.
```

```{attention} Q&A
:class: dropdown
*Why is control costly at all?*

- Open question. Candidates: opportunity cost of not doing other tasks; interference from shared representations.
- ❌Consensus.

*Is ego depletion real?*

- Resource-depletion model: prior self-control → later control failure.
- 23-lab preregistered replication: $d=0.04$, 95% CI $[-0.07,0.15]$, $N=2141$ {cite:p}`hagger2016multilab` → no detectable effect for that standardized protocol.
- Multisite "paradigmatic" test w/ 2 procedures (Vohs et al. 2021; 36 labs, $N=3531$): $d=0.06$, n.s.; data ≈ 4× more likely under the null than under an informed-prior alternative.
- → Strong challenge to the resource model; does not alone rule out every depletion manipulation.
- EVC reframes "fatigue" as a shift in cost–benefit, not an empty tank.

*How does it relate to RL?*

- $V$ recursion = [Bellman equation](../rl/intro.md#bellman-equations) w/ control signals as actions.
- Control allocation = meta-level decision → [resource-rational analysis](foundations.md#resource-rational-analysis).

*How does this relate to AI?*

- Adaptive computation: how many reasoning tokens or search steps to spend, given expected gain vs cost.
- Same structure as metareasoning: value of computation − cost of computation.

*Limits?*

- Cost & value are hard to measure independently → risk of post-hoc fits.
```

&nbsp;

## Action Planning
- **What**: Selecting, ordering & initiating actions to reach a goal.

### Ideomotor Theory
- **What**: Actions are selected & started by anticipating their sensory effects {cite:p}`james1890principles`.
- **Why**: How does a goal ("light on") reach the muscles?
    - → Learned action–effect links; no separate "motor command" language needed.
- **How**:
    1. **Learning**: random movement → observe effect → bidirectional link action ↔ effect.
    2. **Use**: anticipate the desired effect → the link activates the action.
    3. Revival: anticipated feedback ("response image") selects & controls performance {cite:p}`greenwald1970sensory`.

```{attention} Q&A
:class: dropdown
*Evidence?*

- **Action-effect learning** (Elsner & Hommel 2001): after key → tone training, hearing the tone primes its key.
- **Response-effect compatibility** (Kunde 2001): responses are faster when their predictable effects match them (e.g., left key → light on the left).

*Why was it neglected?*

- Behaviorism rejected "ideas" as causes → idea returned in the 1970s (Greenwald) & 1990s (Prinz, Hommel).

*How does it relate to internal models?*

- Effect → action link ≈ inverse model; action → effect link ≈ forward model → [internal models](#internal-models).

*How does this relate to ML?*

- Goal-conditioned policies: specify the desired outcome, not the action.
- Hindsight relabeling (treat the achieved outcome as the goal) ≈ action–effect learning.
```

&nbsp;

#### Theory of Event Coding
- **What**: Perceived events & planned actions share 1 code format: distal feature codes {cite:p}`hommel2001theory`.
- **Why**: Separate perception & action codes need a translation step.
    - Common codes → perception & action prime or interfere directly.
- **How**:
    1. Code events by distal features (left, red, loud), not by retinal or muscle codes.
    2. Bind features into **event files** for both perceived & planned events.
    3. Feature overlap → priming if compatible; interference if the feature is already bound to another plan.

```{attention} Q&A
:class: dropdown
*Evidence?*

- [Simon effect](#simon-effect): shared spatial code.
- Action–effect compatibility (see [Ideomotor Theory](#ideomotor-theory)).
- **Blindness to response-compatible stimuli** (Müsseler & Hommel 1997): planning a left press impairs perception of a left-pointing arrow.
- **Partial-repetition costs** (Hommel 1998): repeat 1 feature & change another → slower than full repeat or full change ← unbinding cost.

*Critique?*

- Very general → hard to falsify.
- Silent on motor implementation (timing, force, dynamics).
```

&nbsp;

### Serial Order Problem
- **What**: Sequential behavior cannot be explained by chains of stimulus–response associations {cite:p}`lashley1951problem`.
- **Why**: Behaviorism explained sequences by **associative chaining**: each act's feedback triggers the next act.
- **How**: Lashley's arguments:
    1. **Speed**: skilled sequences (piano, speech, typing) run too fast for each act's feedback to trigger the next.
    2. **Errors**: anticipations & spoonerisms → later items are active before earlier items are produced.
    3. **Reuse**: same elements in different orders ("tab" vs "bat") → order is not stored in the elements.
    4. → A central, hierarchical plan exists before execution.

```{attention} Q&A
:class: dropdown
*What replaced chaining?*

- Hierarchical plans, position/context codes, [competitive queuing](#competitive-queuing), recurrent networks.

*Evidence of advance planning?*

- Sequence-length effect (Sternberg et al. 1978): latency to start a rapid sequence ⬆️ w/ #elements.

*How does this relate to autoregressive LMs?*

- LM decoding conditions on the full prefix & hidden state → not pure stimulus–response chaining → avoids Lashley's critique.
- Whether LMs form an advance plan before emitting tokens = open interpretability question.
```

&nbsp;

#### Competitive Queuing
- **What**: Parallel activation gradient over planned items; the most active item runs, then is suppressed {cite:p}`houghton1990problem`.
- **Why**: Get serial order from a parallel plan.
    - → Explains Lashley's anticipation errors.
- **How**:
    1. **Plan layer**: all items active in parallel; **primacy gradient** (earlier → stronger).
    2. **Choice layer**: winner-take-all picks the most active item.
    3. Produce it → self-inhibit it → next strongest wins.
    4. Idea first proposed by Grossberg 1978; Houghton named it.

````{important} Code
:class: dropdown
```python
import numpy as np

class CompetitiveQueue:
    def __init__(self, n_items, gradient=0.8, noise=0.0, seed=0):
        ## primacy gradient: item k is planned w/ activation gradient**k
        self.plan = gradient ** np.arange(n_items)
        self.noise = noise
        self.rng = np.random.default_rng(seed)

    def __call__(self):
        n = len(self.plan)
        done = np.zeros(n, dtype=bool)
        order = []
        for _ in range(n):
            ## all unproduced items compete in parallel; noise perturbs the gradient
            act = self.plan + self.noise * self.rng.standard_normal(n)
            act[done] = -np.inf          ## produced items stay suppressed
            k = int(np.argmax(act))      ## winner-take-all choice layer
            order.append(k)
            done[k] = True
        return order

## Example
print(CompetitiveQueue(5)())  ## [0, 1, 2, 3, 4]
q = CompetitiveQueue(5, noise=0.1, seed=1)
print([q() for _ in range(3)])  ## errors, if any, are mostly swaps of neighbors
```
````

```{attention} Q&A
:class: dropdown
*Predictions?*

- Noise → **transpositions**, mostly between adjacent items ← their activations are closest.
- Geometric gradient → later items differ less → more errors late in the sequence.

*Limits?*

- Recency in serial recall needs an extra mechanism (e.g., end marker or position codes).
- Repeated items: a suppressed item cannot recur → needs separate tokens.

*Evidence?*

- Monkey prefrontal cortex during shape drawing: all segments active in parallel before drawing, strength ranked by order (Averbeck et al. 2002).
```

&nbsp;

### Action Slips
- **What**: Actions that deviate from a correct intention {cite:p}`norman1981categorization`.
- **Why**: Error patterns expose the control architecture: schemas, triggers & attention checks.
- **How**: Activation–trigger–schema (ATS) system:
    1. Intention → activates a parent schema → child schemas.
    2. Each schema fires when its activation is high & its trigger conditions match.
    3. Errors arise at 3 points: intention formation, schema activation, triggering.

```{note} Example
:class: dropdown
William James's capture slip: a person goes to the bedroom to dress for dinner, takes off clothes, and gets into bed.
- Routine "undress in bedroom" → captures control from the intended "change clothes".
```

```{dropdown} Table: Norman's Slip Categories
| Source | Slip type | Instance |
|:--|:--|:--|
| Intention formation | Mode error | Type a command while the editor is in the wrong mode |
| Intention formation | Description error | Toss a dirty shirt into the toilet instead of the laundry basket |
| Faulty activation | Capture error | Familiar routine takes over at a shared step |
| Faulty activation | Data-driven activation | Environmental stimulus triggers an unintended act |
| Faulty activation | Loss of activation | Forget why you entered the room |
| Faulty triggering | Spoonerism, blend, premature act | "You have hissed all my mystery lectures" |
```

```{attention} Q&A
:class: dropdown
*Slips vs mistakes?*

- **Slips/lapses**: correct plan, faulty execution or storage.
- **Mistakes**: wrong plan (rule-based or knowledge-based).
- **Violations**: deliberate deviations {cite:p}`reason1990human`.

*When do slips occur?*

- Familiar setting + attention elsewhere + strong competing routine at a shared step.
- → Missing supervisory check → [Supervisory Attentional System](#supervisory-attentional-system).

*Design implications?*

- Mode errors → remove hidden modes or make modes visible.
- Capture errors → make divergent steps distinct.
- Reason: accidents = active failures + latent failures in the system.
```

&nbsp;

### Implementation Intentions
- **What**: If–then plans that link a situational cue to a goal-directed response {cite:p}`gollwitzer1999implementation`.
- **Why**: **Intention–behavior gap**: goal intentions ("I intend to reach X") predict action weakly.
    - Causes: forgetting, missed opportunities, distraction, hesitation.
- **How**:
    1. Pick a critical cue (when/where) & a response.
    2. Link them: "If situation Y, then I do Z".
    3. Cue representation becomes highly accessible.
    4. Cue appears → response starts w/o fresh deliberation ("strategic automaticity").

```{note} Example
:class: dropdown
- Goal intention: "I will write more this week."
- Implementation intention: "If I finish dinner on Monday, then I write for 20 minutes at my desk."
```

```{attention} Q&A
:class: dropdown
*Effect size?*

- Meta-analysis: $d=0.65$ (95% CI 0.60–0.70), $k=94$ tests, $N=8461$ {cite:p}`gollwitzer2006implementation`.
- Process markers in the same meta-analysis: more immediate responding ($d=0.77$), efficient under load ($d=0.85$), effects w/o conscious intent ($d=0.72$).

*When does it fail?*

- Weak goal intention → little effect (Sheeran, Webb & Gollwitzer 2005).
- Rigid cue → missed alternative opportunities.

*How does it relate to memory?*

- Cue-based plan = strategy for [prospective memory](memory.md#prospective-memory).
- Deliberately built habit → [automaticity](#automaticity).
```

&nbsp;

## Motor Control
- **What**: Turning a movement goal into muscle commands under noise, delay & redundancy.

### Fitts' Law
- **What**: Aimed-movement time grows linearly w/ the log of the distance-to-width ratio {cite:p}`fitts1954information`.
- **Why**: Speed–accuracy tradeoff in aiming.
    - Fitts: motor system = information channel w/ fixed capacity.
- **How**:
    1. Difficulty = bits needed to specify the target among possible endpoints.
    2. Fixed motor capacity → time ∝ bits.
    3. Double distance or halve width → +1 bit → +constant time.

```{note} Math
:class: dropdown
Notations:
- Misc:
    - $MT$: Movement time.
    - $D$: Distance to target center.
    - $W$: Target width along the movement axis.
    - $a,b$: Empirical intercept & slope (s/bit).

Model:

$$
MT=a+b\cdot ID
$$

Original & Shannon formulations:

$$
ID_\text{Fitts}=\log_2\frac{2D}{W},
\qquad
ID_\text{Shannon}=\log_2\left(\frac{D}{W}+1\right)
$$

- Shannon form fits better & keeps $ID\geq0$ {cite:p}`mackenzie1992fitts`.
- Throughput $TP=ID_e/MT$ (bits/s).
    - $ID_e$: $ID$ w/ effective width $W_e=4.133\,\sigma$.
    - $\sigma$: SD of endpoints along the movement axis.
```

```{tip} Derivation
:class: dropdown
*Why logarithmic? (iterative-corrections sketch)*

1. Assume each submovement takes constant time $t_c$.
2. Each submovement leaves a fixed fraction $k\in(0,1)$ of the remaining distance.
3. After $n$ submovements, remaining distance $=k^nD$.
4. Stop at the 1st integer $n$ w/ $k^nD\leq W/2$ → $n=\left\lceil\log_2(2D/W)/\log_2(1/k)\right\rceil$.
5. Ignore rounding → $MT=nt_c\approx\frac{t_c}{\log_2(1/k)}\log_2\frac{2D}{W}$ → Fitts' law w/ $b=t_c/\log_2(1/k)$.

- Caveat: kinematics show 1–2 corrective submovements, not many → this is a rationale, not the mechanism.
- Stochastic optimized-submovement model (Meyer et al. 1988) fits kinematics better & approximates the log law.
```

```{note} Example
:class: dropdown
- $D=16$ cm, $W=1$ cm → $ID_\text{Fitts}=\log_2 32=5$ bits; $ID_\text{Shannon}=\log_2 17\approx4.09$ bits.
- $D=2$, $W=8$ → $ID_\text{Fitts}=\log_2 0.5=-1$ bit (nonsense); $ID_\text{Shannon}=\log_2 1.25\approx0.32$ bits.
- Screen-edge menus: the cursor stops at the edge → effective $W$ very large → $ID$ small → fast to hit.
```

```{attention} Q&A
:class: dropdown
*How does it relate to Hick-Hyman law?*

- Both: time linear in bits.
- Hick-Hyman: bits of choice uncertainty → [Hick-Hyman law](decision.md#hick-hyman-law).
- Fitts: bits of spatial precision.

*Is the motor system really a channel?*

- Analogy only. $1/b$ (bits/s) borrows [channel capacity](../math/info.md#channel-capacity), but no code or noisy-channel theorem applies.
- Noise-based account: motor noise SD ∝ command size (**signal-dependent noise**, Harris & Wolpert 1998) → faster → less accurate.

*When does it fail?*

- Rapid movements w/ a fixed time limit → effective width grows linearly w/ $D/MT$, not log (Schmidt et al. 1979).
- Very low $ID$ → original formulation fits poorly → motivates the Shannon form.

*Why should ML engineers care?*

- UI design: larger targets, nearer targets, edge & corner targets → lower $ID$.
```

&nbsp;

### Degrees-of-Freedom Problem
- **What**: The body has far more controllable DOF than a task needs → infinitely many ways to make 1 movement {cite:p}`bernstein1967coordination`.
- **Why**: Redundancy → the controller must choose 1 solution.
    - Central specification of every joint & muscle → intractable.
- **How**: Proposed solutions:
    1. **Freeze**: lock joints early in learning → release them as skill grows.
    2. **Synergies**: couple many DOF into few control variables.
    3. **Optimize**: a cost function picks 1 solution → [optimal feedback control](#optimal-feedback-control).

```{note} Example
:class: dropdown
- Arm: 7 joint DOF (shoulder 3, elbow 1, forearm 1, wrist 2) vs 3 DOF for hand position → 4-dimensional redundant space.
- Bernstein's blacksmiths: hammer-tip path consistent across strikes; joint paths vary → "repetition without repetition".
```

```{attention} Q&A
:class: dropdown
*Problem or benefit?*

- Both. Redundancy → flexibility: compensate perturbations, fatigue & injury.

*Evidence for freezing?*

- Ski-simulator learning (Vereijken et al. 1992): joints tightly coupled early, released later.

*How is variability structured?*

- **Uncontrolled manifold** (Scholz & Schöner 1999): variance larger along task-irrelevant joint combinations than along task-relevant ones.
- → Prediction of [optimal feedback control](#optimal-feedback-control).

*How does this relate to robotics?*

- Redundant manipulator inverse kinematics: pseudo-inverse solution + null-space projection for secondary goals (e.g., avoid joint limits).
```

&nbsp;

### Schema Theory of Motor Learning
- **What**: Learn a generalized motor program + rules that map parameters to outcomes {cite:p}`schmidt1975schema`.
- **Why**:
    - **Storage problem**: 1 program per movement → infinite storage.
    - **Novelty problem**: people make never-practiced variants.
- **How**:
    1. **Generalized motor program (GMP)**: stored movement class; invariant features = order, relative timing, relative force.
    2. **Parameters**: overall duration, overall force, effector.
    3. **Recall schema**: learned from past (initial conditions, parameters, actual outcome) → given (initial conditions, desired outcome) → parameters.
    4. **Recognition schema**: learned from past (initial conditions, sensory consequences, actual outcome) → given (initial conditions, desired outcome) → expected sensory consequences → error detection.
    5. Each trial stores (initial conditions, parameters, sensory consequences, outcome) → updates both schemas.

```{attention} Q&A
:class: dropdown
*Key prediction?*

- **Variability of practice**: practice many parameter values → better transfer to novel values.
- Evidence: stronger in children than adults (van Rossum 1990 review).

*Related practice effect?*

- **Contextual interference** (Shea & Morgan 1979): random practice order → worse acquisition, better retention & transfer → [desirable difficulties](memory.md#desirable-difficulties).

*Critique?*

- Relative-timing invariance holds only approximately.
- GMP describes behavior; it does not give a mechanism → computational work moved to internal models & OFC.

*How does it map to internal models?*

- Recall schema ≈ inverse model: desired outcome → parameters.
- Recognition schema ≈ predictor of sensory consequences, like a forward model, but indexed by desired outcome, not by the motor command.
- → [internal models](#internal-models).

*How does this relate to robotics?*

- Parameterized motor primitives (e.g., dynamic movement primitives) = GMP + parameters.
```

&nbsp;

### Internal Models
- **What**: Neural simulations of body & environment dynamics, used for control & prediction.
- **Why**: Sensory feedback is delayed (tens to hundreds of ms) & noisy → pure feedback control is slow & unstable.
    - → Predict instead of waiting.
- **How**:
    - **Forward model**: (state, motor command) → predicted next state & sensory feedback.
    - **Inverse model**: (state, desired next state) → motor command.
    - Inverse model → command; forward model → state estimate, sensory cancellation, training signal for the inverse model.

```{note} Math
:class: dropdown
Notations:
- Misc:
    - $\mathbf{s}_t$: Body/world state at time $t$.
    - $\mathbf{u}_t$: Motor command.
    - $\mathbf{s}^*_{t+1}$: Desired next state.

Model:

$$
\hat{\mathbf{s}}_{t+1}=f(\mathbf{s}_t,\mathbf{u}_t),
\qquad
\mathbf{u}_t=g(\mathbf{s}_t,\mathbf{s}^*_{t+1})
$$

- $f$: Forward model.
- $g$: Inverse model; ideal $g$ satisfies $f(\mathbf{s}_t,g(\mathbf{s}_t,\mathbf{s}^*_{t+1}))=\mathbf{s}^*_{t+1}$.
```

```{attention} Q&A
:class: dropdown
*Why is the inverse model harder to learn?*

- Redundant body → many commands reach 1 state → inverse is ill-posed.
- Fix: learn through the forward model (distal teacher, Jordan & Rumelhart 1992) or from feedback-controller output (feedback-error learning, Kawato).

*How does this relate to ML world models?*

- Forward model = learned dynamics model in [model-based RL](../rl/model.md#model-based-rl).
- [Dreamer](../rl/model.md#dreamer) = latent forward model used to imagine & train a policy.
- Inverse model = inverse-dynamics model in robotics.

*Rival view?*

- Equilibrium-point hypothesis (Feldman): the brain sets muscle equilibrium positions; limb mechanics do the rest → no explicit dynamics model.
- Force-field adaptation & aftereffects favor internal models → [motor adaptation](#motor-adaptation).
```

&nbsp;

#### Forward Model
- **What**: Predict the sensory consequences of a motor command from its efference copy {cite:p}`wolpert1995internal`.
- **Why**: Beat feedback delay; estimate the current state; separate self-caused from external input.
- **How**: Forward-model prediction + delayed sensory feedback → Kalman-filter-like state estimate.

```{note} Example
:class: dropdown
Wolpert, Ghahramani & Jordan 1995:
- Move the hand in the dark for varied durations, sometimes against assistive/resistive forces.
- Then estimate the final hand position.
- Bias & variance of the estimate change w/ duration in the pattern predicted by a Kalman filter w/ forward model.
- Pure sensory or pure motor-command estimators do not fit.
```

```{attention} Q&A
:class: dropdown
*What else does it explain?*

- [Sensory attenuation](#sensory-attenuation) & self-other attribution ([comparator model](#comparator-model)).
- Grip force anticipates load force when you move a held object → prediction, not reaction.
```

&nbsp;

#### Multiple Paired Models
- **What**: Many paired forward–inverse modules; forward-model accuracy gates each inverse model's share of control {cite:p}`wolpert1998multiple`.
- **Why**: 1 model cannot cover many contexts (empty vs full cup, tools).
    - Need fast context switching w/o interference between contexts.
- **How**:
    1. Each module = forward + inverse model for 1 context.
    2. **Responsibility** = softmax over modules of forward-model prediction likelihoods (× prior).
    3. Motor command = responsibility-weighted sum of inverse-model outputs.
    4. Learning in each module is also responsibility-weighted.
    5. Later named MOSAIC (Haruno, Wolpert & Kawato 2001).

```{attention} Q&A
:class: dropdown
*How does this relate to ML?*

- Mixture of experts w/ gating by each expert's prediction likelihood.
- Context inferred from prediction error ≈ online model selection.

*Prediction?*

- Context cues (e.g., object appearance) set priors before movement; prediction errors correct them during movement.
```

&nbsp;

### Efference Copy
- **What**: Internal copy of a motor command, used to predict & cancel its sensory consequences {cite:p}`vonholst1950reafferenzprinzip`.
- **Why**: Self-motion creates sensory input (**reafference**) that looks like external input (**exafference**).
    - → The system must tell them apart.
- **How**:
    1. Command → muscles; copy → sensory system.
    2. Predicted reafference is subtracted from actual input.
    3. Residual = external event.
    4. Sperry's **corollary discharge**: same idea, from fish w/ surgically rotated eyes {cite:p}`sperry1950neural`.

```{note} Example
:class: dropdown
- Saccade → retinal image jumps, but the world looks stable ← predicted shift cancelled.
- Push the eyeball gently w/ a finger → no command → no prediction → the world appears to move.
- Fish w/ eye rotated 180° (Sperry) → prediction has the wrong sign → turning amplifies the visual error → endless circling.
```

```{attention} Q&A
:class: dropdown
*Efference copy vs corollary discharge?*

- Often used as synonyms.
- Efference copy: exact copy of the command (von Holst).
- Corollary discharge: any command-derived signal sent to other brain areas (broader term).

*How does it relate to forward models?*

- Efference copy = input; [forward model](#forward-model) = predictor that turns it into expected sensation.
```

&nbsp;

#### Sensory Attenuation
- **What**: Self-generated sensations feel weaker than identical external ones {cite:p}`blakemore1998central`.
- **Why**: Predicted input carries little news → cancel it → keep salience for unexpected events.
- **How**: Forward model predicts touch from the efference copy → predicted part is subtracted → self-tickling fails.

```{attention} Q&A
:class: dropdown
*Evidence?*

- fMRI: self-produced touch → less somatosensory activity than the same touch produced externally.
- Robot-mediated self-touch w/ added delay (up to 300 ms) or trajectory rotation → ticklishness ⬆️ ← prediction error ⬆️ (Blakemore, Frith & Wolpert 1999).
- **Force escalation** (Shergill et al. 2003): when 2 people take turns matching each other's force, forces escalate ← each person attenuates own force.

*Relation to psychopathology?*

- Patients w/ passivity experiences or auditory hallucinations rate self- & externally-produced touch similarly → weaker prediction-based cancellation.

*Is attenuation universal?*

- Contested. Some studies find predicted stimuli perceived *more* sharply (sharpening vs cancellation debate) → predictive-processing accounts (AC notes).
```

&nbsp;

### Sense of Agency
- **What**: Experience of causing one's own actions & their outcomes.
- **Why**: Self–other distinction, responsibility & learning which outcomes one controls.
- **How**:
    - **Feeling of agency**: implicit, sensorimotor.
    - **Judgment of agency**: explicit belief "I did that".
    - Cues: sensorimotor prediction match, intention–outcome consistency, timing & exclusivity of the thought before the act.

```{attention} Q&A
:class: dropdown
*Can it be fooled?*

- Yes. **Apparent mental causation** (Wegner & Wheatley 1999): a primed thought just before a forced cursor stop → people feel they chose the stop.
- → Agency is partly inferred, not directly perceived.

*Cue-integration view?*

- Agency = weighted integration of sensorimotor & contextual cues by reliability (Synofzik, Vosgerau & Newen 2008; Moore & Fletcher 2012).

*How does it relate to consciousness?*

- Self-model & agency in consciousness theories → AC notes.

*How does this relate to AI agents?*

- Agents must separate self-caused from external change.
- Curiosity w/ inverse-dynamics features (Pathak et al. 2017) keeps only action-predictable features → ignores uncontrollable noise.
```

&nbsp;

#### Comparator Model
- **What**: Agency from matching predicted vs actual sensory feedback {cite:p}`frith2000abnormalities`.
- **Why**: 1 mechanism explains attenuation, self-other attribution & delusions of control.
- **How**:
    1. Intention → motor command + efference copy.
    2. Forward model predicts sensory feedback.
    3. Match → "I did it" + attenuation.
    4. Mismatch → correction, or attribution to an external cause.

```{attention} Q&A
:class: dropdown
*Evidence?*

- Delusions of control in schizophrenia: own actions feel externally caused ← faulty prediction.

*Critique?*

- Fits movements; fits thoughts & distal outcomes poorly.
- Ignores contextual & retrospective cues ([Sense of Agency](#sense-of-agency) Q&A) → multifactorial accounts.
```

&nbsp;

#### Intentional Binding
- **What**: A voluntary action & its outcome are perceived as closer together in time {cite:p}`haggard2002voluntary`.
- **Why**: Candidate indirect measure of agency: time reports, w/o any explicit agency judgment.
- **How**:
    1. Watch a fast rotating clock hand; report when a key press or a tone happened.
    2. Baseline: action alone, tone alone.
    3. Operant: key press → tone 250 ms later.
    4. Result: action judged later, tone judged earlier → perceived interval shrinks.
    5. Involuntary twitch (by magnetic brain stimulation) → events pushed apart.

```{attention} Q&A
:class: dropdown
*Is it a valid agency measure?*

- Debated.
- **Causal binding** (Buehner & Humphreys 2009): binding also occurs for causal sequences w/o intention.
- Implicit binding & explicit agency ratings show weak or no correlation (Dewey & Knoblich 2014).
- → May index causality or temporal prediction, not agency per se.
```

&nbsp;

### Optimal Feedback Control
- **What**: Motor control as a feedback policy that minimizes expected task error + effort under noise {cite:p}`todorov2002optimal`.
- **Why**: Trajectory-planning models (e.g., minimum jerk) fix a path, then track it.
    - → Cannot explain structured variability, redundancy use & goal-directed corrections.
- **How**:
    1. **Estimate**: forward model + delayed noisy feedback → state estimate.
    2. **Act**: command = feedback law on the estimated state, optimized for task cost + effort.
    3. **Minimal intervention principle**: correct only deviations that hurt the task; leave task-irrelevant deviations alone.
    4. → Variability large in task-irrelevant directions, small in task-relevant ones.

```{note} Math
:class: dropdown
Notations:
- IO:
    - $\mathbf{x}_t$: Body/world state, expressed relative to the goal state (error state; overrides $x$ = input).
    - $\mathbf{y}_t$: Sensory feedback (overrides $y$ = output).
    - $\mathbf{u}_t$: Motor command.
- Params:
    - $A,B$: Dynamics matrices.
    - $H$: Observation matrix.
- Hyperparams:
    - $Q$: State cost (task-relevant dimensions only).
    - $R$: Effort cost.
- Misc:
    - $\boldsymbol{\xi}_t$: Motor noise; SD ∝ $|\mathbf{u}_t|$ (signal-dependent).
    - $\boldsymbol{\omega}_t$: Sensory noise.

Model:

$$
\mathbf{x}_{t+1}=A\mathbf{x}_t+B\mathbf{u}_t+\boldsymbol{\xi}_t,
\qquad
\mathbf{y}_t=H\mathbf{x}_t+\boldsymbol{\omega}_t
$$

Objective:

$$
J=\mathbb{E}\left[\sum_t\mathbf{x}_t^TQ\mathbf{x}_t+\mathbf{u}_t^TR\mathbf{u}_t\right]
$$

Policy & estimator:

$$
\mathbf{u}_t=-L_t\hat{\mathbf{x}}_t,
\qquad
\hat{\mathbf{x}}_{t+1}=A\hat{\mathbf{x}}_t+B\mathbf{u}_t+K_t(\mathbf{y}_t-H\hat{\mathbf{x}}_t)
$$

- $L_t$: Feedback gain.
- $K_t$: Filter gain.
- $\hat{\mathbf{x}}_t$: One-step predicted estimate of $\mathbf{x}_t$ from feedback up to $\mathbf{y}_{t-1}$ (predictor form, as in Todorov 2005).
- $A\hat{\mathbf{x}}_t+B\mathbf{u}_t$ = forward-model prediction; $K_t(\mathbf{y}_t-H\hat{\mathbf{x}}_t)$ = correction by the new feedback.
- $\mathbf{x}_t=\mathbf{0}$ = goal reached → the cost penalizes deviation from the goal, not the raw state.
- $Q$ zero along task-irrelevant directions → $L_t$ ignores deviations there → minimal intervention.
- Additive noise → standard LQG (Kalman filter + LQR; separation holds). Signal-dependent noise → estimator & controller must be optimized jointly.
```

```{attention} Q&A
:class: dropdown
*Why not plan a trajectory first?*

- Tracking a planned path corrects *all* deviations → wastes effort & fights useful redundancy.
- OFC predicts flexible, goal-directed corrections (e.g., to target jumps) & structured variability ([DOF problem](#degrees-of-freedom-problem)).

*How does it relate to LQR & MPC?*

- Linear dynamics + quadratic cost + Gaussian noise → OFC = LQG.
- [MPC](../rl/model.md#mpc) approximates the same closed-loop optimum by re-solving a finite-horizon plan at every step.

*What does it not explain?*

- Where the cost function comes from.
- Nonlinear, high-DOF bodies → only approximate solutions (e.g., iterative LQG).

*How does it explain Fitts' law?*

- Signal-dependent noise: faster movement → larger commands → more endpoint noise → speed–accuracy tradeoff.
```

&nbsp;

### Motor Adaptation
- **What**: Trial-by-trial recalibration of motor commands to a systematic perturbation {cite:p}`shadmehr1994adaptive`.
- **Why**: Body & tools change (loads, fatigue, growth) → internal models must track them.
- **How**:
    1. Perturb: robot handle applies a velocity-dependent force field during reaching.
    2. Early trials: curved, hooking paths.
    3. Practice: paths straighten ← error-driven internal-model update.
    4. **Catch trial** (field off): mirror-image **aftereffect** → the system learned a model of the field.

```{attention} Q&A
:class: dropdown
*Why an internal model and not just stiffening?*

- Aftereffects on catch trials → prediction of the field, not general co-contraction.
- Adaptation in 1 region transfers to untrained regions in joint-like (intrinsic) coordinates → broadly tuned model, not a look-up table.

*Other perturbations?*

- Visuomotor rotation, prism goggles → [perceptual adaptation](perception.md#perceptual-adaptation).

*Explicit vs implicit?*

- Rotation adaptation = explicit aiming strategy + implicit recalibration.
- Implicit part keeps adapting even when it hurts performance (Mazzoni & Krakauer 2006).

*Savings & interference?*

- **Savings**: faster relearning.
- **Anterograde interference**: learning field B impairs later learning of A.
- → [Two-State Model](#two-state-model).
```

&nbsp;

#### Two-State Model
- **What**: Adaptation = fast process (learns fast, forgets fast) + slow process (learns slowly, retains) {cite:p}`smith2006interacting`.
- **Why**: 1 learning rate cannot explain savings, anterograde interference & spontaneous recovery.
- **How**:
    1. Both processes learn from the same error on each trial.
    2. Fast: high learning rate, poor retention. Slow: low learning rate, high retention.
    3. Adapt → de-adapt to net 0: fast goes negative, slow stays positive → net 0 hides 2 opposing states.
    4. **Error clamp** (error forced to 0): fast decays first → output rebounds toward the old adaptation = **spontaneous recovery**.

```{note} Math
:class: dropdown
Notations:
- IO:
    - $f(n)$: Perturbation on trial $n$.
    - $x(n)$: Net adaptive motor output (overrides $x$ = input).
- Params:
    - $A_f,A_s$: Retention factors.
    - $B_f,B_s$: Learning rates.
- Misc:
    - $x_f,x_s$: Fast & slow states.
    - $e(n)$: Error.

Model:

$$
\begin{align*}
x(n)&=x_f(n)+x_s(n),\qquad e(n)=f(n)-x(n)\\
x_f(n+1)&=A_fx_f(n)+B_fe(n)\\
x_s(n+1)&=A_sx_s(n)+B_se(n)
\end{align*}
$$

- Constraint: $A_f<A_s$, $B_f>B_s$.
- Simulation values in the paper: $A_f=0.92$, $A_s=0.996$, $B_f=0.03$, $B_s=0.004$.
- Best fit to the paper's force-field data: slow $A=0.992$, $B=0.02$; fast $A=0.59$, $B=0.21$.
```

````{important} Code
:class: dropdown
```python
import numpy as np

class TwoStateModel:
    def __init__(self, Af=0.92, Bf=0.03, As=0.996, Bs=0.004):
        self.Af, self.Bf, self.As, self.Bs = Af, Bf, As, Bs
        self.xf, self.xs = 0.0, 0.0

    @property
    def x(self):
        return self.xf + self.xs  ## net motor output

    def step(self, f, clamp=False):
        out = self.x
        e = 0.0 if clamp else f - out  ## error clamp: error forced to 0
        ## both states learn from the same error; they differ in retention & rate
        self.xf = self.Af * self.xf + self.Bf * e
        self.xs = self.As * self.xs + self.Bs * e
        return out

## Example: adapt -> de-adapt to 0 -> error clamp
m = TwoStateModel()
for _ in range(300):
    m.step(+1.0)                  ## adapt to field +1
while m.x > 0:
    m.step(-1.0)                  ## opposite field until net output reaches 0
print(m.xf < 0, m.xs > 0)         ## True True -> hidden opposing states
clamp = np.array([m.step(0.0, clamp=True) for _ in range(30)])
print(clamp.max() > 0)            ## True -> spontaneous recovery
```
````

```{attention} Q&A
:class: dropdown
*Was the prediction confirmed?*

- Yes. Error-clamp trials after adapt → de-adapt → output rebounds toward the 1st adaptation.

*Limits?*

- Does not fully explain savings (Zarahn et al. 2008) → extra mechanisms, e.g., memory of errors, context-dependent states.
- Real adaptation likely has >2 timescales.

*How does this relate to ML?*

- Fast & slow weights (Hinton & Plaut 1987); complementary learning systems in continual learning.
- Same tradeoff: fast plasticity for new tasks vs slow consolidation against forgetting.
```

&nbsp;

## Metacognition
- **What**: Cognition about one's own cognition: monitoring it & controlling it.

### Metacognitive Monitoring & Control
- **What**: Meta-level model monitors object-level cognition & controls it {cite:p}`nelson1990metamemory`.
- **Why**: Learning & remembering need decisions: what to study, how long, when to stop searching, whether to answer.
- **How**:
    1. **Object level**: ongoing cognition (encoding, retrieval).
    2. **Monitoring**: information flows object → meta (e.g., JOL, FOK, confidence).
    3. **Control**: meta → object (e.g., allocate study time, stop search, withhold an answer).
    4. Meta level holds a model of the object level → its monitoring can be wrong.

```{dropdown} Table: Monitoring & Control by Stage
| Stage | Monitoring | Control |
|:--|:--|:--|
| Before study | Ease-of-learning judgment | Select processing type |
| During study | Judgment of learning (JOL), FOK | Allocate study time; stop study |
| Retrieval | FOK, confidence | Choose search strategy; stop search; report or withhold answer |
```

```{attention} Q&A
:class: dropdown
*Is monitoring direct access to memory?*

- No. It is a cue-based inference (fluency, familiarity) → systematic illusions → [JOL](#judgments-of-learning).

*How do people allocate study time?*

- **Discrepancy reduction**: more time to harder items.
- **Region of proximal learning** (Metcalfe 2002): study items just beyond current mastery, esp. under time pressure.

*How does it relate to cognitive control?*

- Same loop as [conflict monitoring](#conflict-monitoring-theory): monitor → signal → adjust.

*Is metacognition consciousness?*

- Higher-order theories treat metacognitive representation as the basis of consciousness → AC notes.
- Here: a monitoring & control function only.

*How does this relate to AI agents?*

- Agent harness = meta level.
- Monitoring: self-evaluation, test results, confidence.
- Control: retry, re-plan, call a tool, abstain, stop.
- Report-or-withhold decision = selective prediction (abstention).
```

&nbsp;

### Metacognitive Sensitivity
- **What**: How well confidence discriminates one's own correct from incorrect responses {cite:p}`fleming2014how`.
- **Why**: Raw confidence mixes 3 things: **bias** (overall confidence level), **sensitivity** (discrimination) & task performance.
    - Need to separate them to compare people, tasks or systems.
- **How**:
    1. **Type 1 task**: the decision (e.g., which stimulus?).
    2. **Type 2 task**: confidence that the type 1 decision is correct.
    3. Sensitivity = type 2 discrimination (e.g., area under the type 2 ROC).
    4. **Efficiency** = sensitivity relative to type 1 performance → [meta-d'](#meta-d).

```{note} Math
:class: dropdown
Notations:
- Misc:
    - $c$: Confidence criterion.

Type 2 rates:

$$
\text{HR}_2(c)=P(\text{conf}\geq c\,|\,\text{correct}),
\qquad
\text{FAR}_2(c)=P(\text{conf}\geq c\,|\,\text{error})
$$

- Sweep $c$ → type 2 ROC; area under it = $\text{AUROC}_2$.
- $\text{AUROC}_2=0.5$ → confidence carries no information about accuracy.
```

```{attention} Q&A
:class: dropdown
*Why not just correlate confidence w/ accuracy?*

- Gamma & phi correlations depend on bias & type 1 performance → confounded.

*Calibration vs resolution?*

- **Calibration** (bias): mean confidence vs accuracy → over/underconfidence → [overconfidence](decision.md#overconfidence).
- **Resolution** (sensitivity): higher confidence on correct than on incorrect trials.
- Perfect calibration w/ 0 resolution is possible: always say 70% on a task w/ 70% accuracy.

*How does it relate to SDT?*

- Type 2 analysis applies [signal detection theory](perception.md#signal-detection-theory) to one's own correctness.

*Is metacognitive ability domain-general?*

- Mixed evidence: some shared variance across perception & memory; also domain-specific components.

*How does this relate to LLMs?*

- Expected calibration error ≈ type 2 bias; AUROC of confidence for correct vs incorrect answers ≈ type 2 sensitivity.
- Large LMs: well calibrated on multiple-choice & true/false questions in a suitable format; can be trained to predict P(IK) ("I know") w/ partial cross-task generalization {cite:p}`kadavath2022language`.
```

&nbsp;

#### Meta-d'
- **What**: The type 1 $d'$ that an ideal SDT observer needs to produce the observed type 2 ROC {cite:p}`maniscalco2012signal`.
- **Why**: Express metacognitive sensitivity in $d'$ units → compare it directly w/ type 1 sensitivity.
- **How**:
    1. Collect type 1 decisions + confidence ratings.
    2. Fit the SDT model → find meta-$d'$ that best reproduces the type 2 hit & false-alarm rates.
    3. **M-ratio** = meta-$d'$ / $d'$ = metacognitive efficiency.

```{note} Math
:class: dropdown
Notations:
- Misc:
    - $d'$: Type 1 sensitivity.
    - $\text{meta-}d'$: Type 1 sensitivity implied by the type 2 data.

Definition:

$$
\text{M-ratio}=\frac{\text{meta-}d'}{d'}
$$

- $=1$: confidence uses all type 1 information (ideal observer).
- $<1$: information lost between decision & confidence.
- $>1$: confidence uses extra information (e.g., post-decision evidence).
```

```{attention} Q&A
:class: dropdown
*Assumptions?*

- Equal-variance Gaussian SDT; confidence & decision use the same evidence axis.

*Practical issues?*

- Ratio unstable when $d'$ is small → keep type 1 performance moderate (e.g., staircase).
- Few trials → noisy estimates → hierarchical Bayesian fits.
```

&nbsp;

### Judgments of Learning
- **What**: Predictions of later recall, inferred from cues during study {cite:p}`koriat1997monitoring`.
- **Why**: JOLs drive study control: what to restudy, when to stop.
- **How**: **Cue-utilization**:
    1. **Intrinsic cues**: item properties (e.g., related pair "dog–cat" vs unrelated "dog–spoon").
    2. **Extrinsic cues**: study conditions (#presentations, study time, encoding strategy).
    3. **Mnemonic cues**: internal experience (encoding & retrieval fluency).
    4. JOL = inference from these cues → accurate only when the cues predict recall.

```{attention} Q&A
:class: dropdown
*Systematic errors?*

- Extrinsic cues are discounted: #presentations affects JOLs less than recall.
- **Underconfidence-with-practice**: over study–test cycles, recall rises more than JOLs, but resolution improves.
- **Font-size illusion** (Rhodes & Castel 2008): large font → higher JOLs, same recall ← fluency.

*Delayed-JOL effect?*

- JOL made after a delay, given only the cue → much better resolution than an immediate JOL (Nelson & Dunlosky 1991).
- ← Delayed retrieval attempt samples long-term memory, not short-term fluency.

*Why does this matter for studying?*

- Fluency misleads → learners prefer rereading & massed study, though spacing & testing work better → [desirable difficulties](memory.md#desirable-difficulties).
```

&nbsp;

#### Feeling of Knowing
- **What**: Judgment that a currently unrecalled item would be recognized later {cite:p}`hart1965memory`.
- **Why**: Decides whether to keep searching memory or give up.
- **How**: **Recall–judgment–recognition (RJR)**:
    1. Attempt recall.
    2. For failed items, rate FOK.
    3. Recognition test → high-FOK items are recognized more often than low-FOK items.

```{attention} Q&A
:class: dropdown
*What is FOK based on?*

- **Cue familiarity** (Reder & Ritter 1992; Metcalfe, Schwartz & Joaquim 1993): familiar question → high FOK.
- **Accessibility** (Koriat 1993): amount of partial information retrieved.
- Both contribute.

*Tip-of-the-tongue state?*

- Strong FOK + partial access (first letter, #syllables) w/o the word (Brown & McNeill 1966).

*Control role?*

- Fast pre-retrieval FOK → choose retrieve vs compute (Reder 1987, game-show paradigm).

*How does this relate to AI?*

- Decide to search or call a tool when internal knowledge seems insufficient ≈ FOK-gated retrieval.
```

&nbsp;

### Dunning-Kruger Effect
- **What**: Low performers overestimate their performance; top performers slightly underestimate it {cite:p}`kruger1999unskilled`.
- **Why**: Original claim: **dual burden**.
    - The skill to do the task = the skill to judge the answers.
    - → Incompetence also hides itself.
- **How**: Original evidence:
    1. Tests of humor, grammar & logic.
    2. Self-estimate percentile of test score & ability.
    3. Group by actual quartile: bottom quartile scores ~12th percentile, estimates ~62nd.
    4. Logic training → low performers' self-assessments improve.

```{attention} Q&A
:class: dropdown
*Status?*

- Contested. The quartile pattern replicates; its interpretation does not.
- See [Statistical Artifact Critique](#statistical-artifact-critique).

*Evidence for a real effect?*

- ~4,000 participants in each of 2 studies + rational model → low performers less able to judge whether each answer is correct (grammar, logic) {cite:p}`jansen2021rational`.

*Common misconceptions?*

- The "Mount Stupid" curve (confidence peak at low knowledge) is not in the paper.
- Low performers still rate themselves lower than high performers do → the self-rating line is compressed, not inverted.

*How does it relate to metacognitive sensitivity?*

- Claim = lower type 2 sensitivity in low performers.
- Quartile plots measure bias, not sensitivity → need [type 2 measures](#metacognitive-sensitivity).
```

&nbsp;

#### Statistical Artifact Critique
- **What**: The DK quartile pattern can arise from measurement noise & regression to the mean alone {cite:p}`nuhfer2016random`.
- **Why**: Grouping by measured score creates regression effects.
    - Bounded percentile scale → room to err is mostly upward at the bottom & downward at the top.
- **How**:
    1. Self-assessment correlates imperfectly w/ performance.
    2. Group by actual score → self-estimates regress toward the mean → bottom over, top under.
    3. Add a uniform better-than-average shift (Krueger & Mueller 2002) → large gap at the bottom, small gap at the top → DK picture.

```{note} Example
:class: dropdown
Pure noise: actual & self-assessed percentiles drawn independently & uniformly.
- Bottom quartile: actual ≈ 12.5, self ≈ 50 → "overestimate" by ≈ 37 points.
- Top quartile: actual ≈ 87.5, self ≈ 50 → "underestimate" by ≈ 37 points.
- → DK-like plot w/o any psychology.
```

```{attention} Q&A
:class: dropdown
*Does this refute DK?*

- Not fully. A valid test needs individual-level methods: heteroscedasticity tests & nonlinear regression.
- Self-assessed IQ vs Raven's matrices, $N=929$ → no significant heteroscedasticity → "mostly a statistical artefact" {cite:p}`gignac2020dunningkruger`.
- Other datasets & models still find a residual effect → debate open.
```

&nbsp;
