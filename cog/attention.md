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
# Attention
Human selective attention: which part of the input gets full processing, & what happens to the rest.
Transformer attention → [Attention](../nlp/attn.md). Stroop, flanker, task switching, control → [Execution & Control](execution.md). Attention–consciousness theories (incl. Attention Schema Theory) → AC notes.

&nbsp;

## Frameworks

### Attention Networks
- **What**: 3 separable attention functions: alerting, orienting, executive control. {cite:p}`posner1990attention`
- **Why**: "Attention" is not 1 process. 1 word covers several functions with different mechanisms.
- **How**:
    - **Alerting**: reach & keep a ready state → a warning signal speeds RT.
    - **Orienting**: select a location or modality → [Spatial Cueing](#spatial-cueing).
    - **Executive control**: detect targets & resolve conflict between responses → [Response Conflict](execution.md#response-conflict).

```{attention} Q&A
:class: dropdown
*Evidence for separate functions?*

- Each function has its own manipulation: warning cue (alerting), spatial cue (orienting), conflict trial (executive).
- Lesion & imaging data map them onto partly separate brain networks.
- The attention system is separate from the systems that process the input itself.

*How does this page map onto the 3 functions?*

- Orienting → Selection, Spatial & Object Attention, Visual Search.
- Alerting → [Vigilance Decrement](#vigilance-decrement).
- Executive control → [Execution & Control](execution.md).

*Is the 3-way split settled?*

- No. It is a framework, not a proven partition.
- Other taxonomies cut the same space differently: selective vs divided vs sustained attention.
```

&nbsp;

## Selection

### Cocktail Party Effect
- **What**: Follow 1 voice among many; the other voices yield little content. {cite:p}`cherry1953some`
- **Why**: Real scenes mix many sound sources. The mind must select 1. → What does selection keep, & what does it drop?
- **How**: Dichotic listening & shadowing.
    1. Play a different message to each ear.
    2. Participant repeats the attended-ear message aloud (**shadowing**) → attention stays locked on it.
    3. Probe what the participant can report about the unattended ear.

```{note} Example
:class: dropdown
Cherry 1953, unattended ear:
- English → German in mid-message → change generally not noticed; no word or phrase reported.
- Male → female voice → nearly always noticed.
- 400 Hz pure tone → always noticed.
- Reversed speech → only a few report "something queer" about it.
- → Physical features get through. Meaning & language do not.
```

```{attention} Q&A
:class: dropdown
*What gets through from the unattended ear?*

- Physical properties: voice sex, pitch, tones, location. Reliably.
- Meaning: mostly not. Exceptions → [Own-Name Effect](#own-name-effect), [Late Selection Theory](#late-selection-theory).

*Who notices their own name more often?*

- Low working-memory-capacity people: 65% vs 20% of high-capacity people {cite:p}`conway2001cocktail`.
- → Strong goal maintenance → better blocking of distractors → [Working Memory Capacity](memory.md#working-memory-capacity).

*How does this relate to the ML "cocktail party problem"?*

- ML: separate a sound mixture into all its sources → blind source separation, e.g., [ICA](../ml/unsupervised.md#ica).
- Human: select 1 source; the rest stay degraded → selection, not full separation.
```

&nbsp;

#### Own-Name Effect
- **What**: Own name in the unattended message breaks through shadowing. {cite:p}`moray1959attention`
- **Why**: Counterexample to a strict early filter: the meaning of an unattended word reaches awareness.
- **How**: Shadow 1 ear. Insert the participant's name into the other ear. Ask what they heard.

```{attention} Q&A
:class: dropdown
*How often does the name get through?*

- ≈1/3 of participants. Preregistered replication: 29% {cite:p}`roer2021preregistered`.
- → ≈2/3 miss their own name. Breakthrough is the exception, not the rule.

*Do other meaningful words get through?*

- Moray 1959: other content of the rejected message → not reported.
- Röer & Cowan 2021: semantically unexpected words → rarely detected, no cost to shadowing.

*Does detection cost anything?*

- Yes. Participants who notice their name make more shadowing errors around the name → capture takes resources from the main task.

*What does it imply?*

- Some unattended input is analyzed to the level of identity.
- 2 readings: low detection threshold for important words ([Attenuation Theory](#attenuation-theory)) or full analysis of all input ([Late Selection Theory](#late-selection-theory)).
```

&nbsp;

### Filter Model
- **What**: Early, all-or-none selection by physical features, before meaning. {cite:p}`broadbent1958perception`
- **Why**: 1 limited-capacity channel cannot process all inputs → a filter must protect it.
- **How**:
    1. Sensory buffer holds all inputs briefly.
    2. Filter selects 1 channel by a physical feature: ear, location, pitch.
    3. Selected channel → limited-capacity channel → meaning, memory, response.
    4. Unselected channels decay in the buffer → no meaning extracted.

```{note} Example
:class: dropdown
Split-span task:
- Left ear: 7, 2, 6. Right ear: 4, 9, 3. Each left digit is simultaneous with 1 right digit.
- Free recall → ear by ear (7 2 6, 4 9 3) is preferred over pair by pair (7 4, 2 9, 6 3).
- → Filter reads 1 channel, then the other; switching between ears is slow & costly.
```

```{attention} Q&A
:class: dropdown
*What evidence breaks the strict version?*

- [Own-Name Effect](#own-name-effect): meaning gets through.
- Shadowers briefly follow a story when it switches ears → [Attenuation Theory](#attenuation-theory).
- Split-span variants with words split across ears → recall by meaning beats recall by ear.

*Why does the model matter historically?*

- First flowchart model of the mind → [Information-Processing Approach](foundations.md#information-processing-approach).
- "Limited-capacity channel" comes from Shannon's information theory → [Channel Capacity](../math/info.md#channel-capacity).

*How does it relate to ML?*

- Strict filter ≈ hard attention: keep 1 input, drop the rest.
- Attenuation ≈ soft attention: every input keeps a nonzero weight.
```

&nbsp;

### Attenuation Theory
- **What**: Early selection turns unattended input down, not off. {cite:p}`treisman1960contextual`
- **Why**: The filter model cannot explain why meaning sometimes breaks through (own name, story context).
- **How**:
    1. Filter attenuates unattended channels by physical features.
    2. The weak signal still reaches a dictionary of word detectors.
    3. Each detector has a threshold. Threshold is low for important or expected words (own name, "fire", words that context predicts).
    4. Weak signal + low threshold → word recognized. Weak signal + high threshold → word lost.

```{note} Example
:class: dropdown
Treisman 1960:
- Shadow the left ear. In mid-passage, the 2 stories swap ears.
- At the switch, shadowers repeat 1–2 words from the wrong ear, then return to the correct ear.
- More predictable continuation (higher transition probability) → more intrusions.
- → Context lowers thresholds → the attenuated message is partly processed for meaning.
```

```{attention} Q&A
:class: dropdown
*Why is attenuation hard to falsify?*

- Thresholds are free parameters → any breakthrough can be explained as "low threshold".
- → Strong fit to data, weak predictions.

*How does this relate to transformer attention?*

- Shared: graded weighting; no input is fully blocked.
- Different: transformer weights come fresh from query–key match for every token; no fixed word thresholds.
- Different: no capacity limit forces the down-weighting → [Scaled Dot-Product Attention](../nlp/attn.md#scaled-dot-product-attention).
```

&nbsp;

### Late Selection Theory
- **What**: All inputs get full meaning analysis; selection acts only on response & memory. {cite:p}`deutsch1963attention`
- **Why**: The meaning of unattended input can affect behavior → selection must come after identification.
- **How**:
    1. Every input is identified automatically → its meaning is activated.
    2. Each identified input gets an importance weight.
    3. Most important input → controls the response & enters memory. Other inputs fade fast.

```{attention} Q&A
:class: dropdown
*Evidence for late selection?*

- City names paired with shock, later played to the unattended ear → skin conductance responses w/o awareness. Other city names also gave responses {cite:p}`corteen1972autonomic`.
- → Meaning (category "city") is extracted from unattended input.

*Evidence against?*

- Most unattended content cannot be reported ([Cocktail Party Effect](#cocktail-party-effect)).
- Late selection reads this as fast forgetting, not absent processing → report data alone cannot decide.
- High perceptual load → distractors leave no trace → [Perceptual Load Theory](#perceptual-load-theory).

*Early vs late selection: which won?*

- Neither. The locus of selection moves with load → [Perceptual Load Theory](#perceptual-load-theory).
```

&nbsp;

### Perceptual Load Theory
- **What**: Perceptual load sets the locus of selection: high load → early, low load → late. {cite:p}`lavie1995perceptual`
- **Why**: Resolve the early vs late debate: both occur, under different loads.
- **How**:
    1. Perception has limited capacity. It processes all it can, automatically.
    2. High-load task → uses all capacity → no spare capacity → distractors are not perceived.
    3. Low-load task → spare capacity spills onto distractors → distractor interference.

```{note} Example
:class: dropdown
Letter search + response-competition distractor:
- Task: find target X or N in the central display. Press the matching key.
- A distractor letter outside the display is compatible (same as target) or incompatible (the other target).
- Low load: target alone. High load: target among several non-target letters.
- Result: incompatible distractor slows RT under low load only.
```

```{dropdown} Table: Selection Theories
| Theory | Selection point | Unattended input | Explains | Fails on |
|:--|:--|:--|:--|:--|
| [Filter](#filter-model) | Before meaning, all-or-none | Blocked | No content from unattended ear | Own name, story-switch intrusions |
| [Attenuation](#attenuation-theory) | Before meaning, graded | Weakened; important words pass | Selective breakthrough | Free thresholds |
| [Late selection](#late-selection-theory) | After meaning | Identified, then forgotten | Unconscious semantic effects | Lack of report; exclusion under high load |
| Perceptual load | Early under high load, late under low load | Depends on spare capacity | Both data sets | Dilution confound |
```

```{attention} Q&A
:class: dropdown
*Is the mechanism settled?*

- No. High-load displays also contain more letters → extra letters may dilute the distractor.
- With dilution displays as control: interference disappears under dilution; high load gives *more* interference, not less {cite:p}`tsal2010diluting`.
- → Load vs dilution remains contested.

*How is interference measured?*

- With the flanker logic: incompatible − compatible RT → [Flanker Effect](execution.md#flanker-effect).

*What does it predict for awareness?*

- High load → fewer resources for unexpected objects → more [Inattentional Blindness](#inattentional-blindness).
```

&nbsp;

#### Cognitive Load
- **What**: High working-memory load ⬆️ distractor interference: opposite to perceptual load. {cite:p}`lavie2004load`
- **Why**: A perceived distractor still needs active control to be ignored. Control uses working memory.
- **How**:
    1. Low perceptual load → distractor is perceived.
    2. Cognitive control keeps task priorities active → suppresses the distractor's response.
    3. Working memory busy → weak control → more interference.

```{attention} Q&A
:class: dropdown
*Why are the 2 load effects opposite?*

- Perceptual load removes capacity for distractor *perception*.
- Cognitive load removes capacity for distractor *rejection*.

*How many selection mechanisms does load theory claim?*

- 2: passive perceptual exclusion + active cognitive control → [Executive Functions](execution.md#executive-functions).
```

&nbsp;

## Spatial & Object Attention

### Spatial Cueing
- **What**: Cue a location → faster, more accurate processing there, w/o eye movement. {cite:p}`posner1980orienting`
- **Why**: Measure covert attention: orienting that gaze does not show.
- **How**: Posner cueing task.
    1. Fixate the center.
    2. Cue: central arrow, or flash at a peripheral box.
    3. Target appears at the cued location (valid) or elsewhere (invalid). Neutral cue = baseline.
    4. RT: valid < neutral < invalid.
    - **Benefit** = neutral − valid. **Cost** = invalid − neutral. **Validity effect** = invalid − valid.

```{attention} Q&A
:class: dropdown
*Covert vs overt attention?*

- Covert: attention moves; eyes stay.
- Overt: eye movement to the location.
- Normally coupled: attention reaches the saccade target before the eyes move.

*Why is it the workhorse paradigm?*

- Pure RT subtraction → clean cost/benefit split → [Mental Chronometry](foundations.md#mental-chronometry).

*Does cueing change perception or only the decision?*

- RT alone cannot tell.
- Separate sensitivity from criterion with accuracy data → [Signal Detection Theory](perception.md#signal-detection-theory).
```

&nbsp;

#### Endogenous vs Exogenous Attention
- **What**: Voluntary, goal-driven orienting vs automatic, stimulus-driven orienting. {cite:p}`jonides1981voluntary`
- **Why**: Central & peripheral cues give different time courses & different resistance to interruption → 2 control modes.
- **How**:
    - **Endogenous**: symbolic central cue (arrow) → slow build-up, sustained; follows the cue's meaning & validity.
    - **Exogenous**: peripheral flash → fast, transient; works even when the cue is uninformative.

```{attention} Q&A
:class: dropdown
*Time courses?*

- Peripheral cue: peak facilitation at ≈100–175 ms SOA, then decline.
- Central cue: maximum at ≈400–725 ms SOA {cite:p}`muller1989reflexive`.

*Which wins in conflict?*

- Exogenous. Random peripheral flashes interrupt voluntary orienting to a central cue.

*Is the dichotomy clean?*

- No. Some central cues (e.g., eye gaze) shift attention fast even when non-predictive.

*How does this map onto search models?*

- Exogenous ≈ bottom-up salience; endogenous ≈ top-down weights → [Guided Search](#guided-search), [Attentional Capture](#attentional-capture).
```

&nbsp;

#### Inhibition of Return
- **What**: After attention leaves a cued location, responses there are slower than elsewhere. {cite:p}`posner1984components`
- **Why**: Bias orienting toward new locations → avoid re-inspecting old ones.
- **How**:
    1. Uninformative peripheral cue → brief facilitation at the cued location.
    2. Attention leaves (e.g., a central event pulls it back), or the cue–target SOA grows (≳300 ms).
    3. Cued location becomes inhibited → slower RT there. Lasts ≥1.5 s.

```{attention} Q&A
:class: dropdown
*What is its function?*

- **Foraging facilitator**: bias attention toward novel locations → efficient search of the scene {cite:p}`klein2000inhibition`.

*Does voluntary orienting alone cause it?*

- No. Orienting is not sufficient. Inhibition arises from the sensory event at the cued location.

*How does it relate to ML?*

- [Salience Map](#salience-map) models suppress the current winner → attention moves to the next peak.
- Analogy: penalize revisits → push search to new states, as in count-based exploration.
```

&nbsp;

### Spotlight & Zoom Lens
- **What**: Attention as 1 contiguous region of enhanced processing; the zoom lens adds a variable size. {cite:p}`eriksen1986visual`
- **Why**: Describe the spatial shape of covert attention: where it is, & how large.
- **How**:
    - **Spotlight**: a beam that moves across space; it enhances whatever falls inside.
    - **Zoom lens**: size set by cue or task. Wide focus → more area, less processing per location. Narrow focus → less area, more per location.

```{note} Example
:class: dropdown
Eriksen & St. James 1986:
- Search an 8-letter circular display for 1 of 2 target letters.
- A precue marks the positions where the target can appear.
- More cued positions → slower RT → wider focus = lower efficiency per location.
```

```{attention} Q&A
:class: dropdown
*Can the spotlight split into 2?*

- Contested. Some studies report 2 separate foci w/o enhancement between them. Others find 1 focus that moves fast.
- No consensus.

*What does the spotlight metaphor miss?*

- Objects → [Object-Based Attention](#object-based-attention).
- Features: attending "red" enhances red across the field.
- Time → [Attentional Blink](#attentional-blink).

*How does it relate to transformer attention?*

- [Sliding Window](../nlp/attn.md#sliding-window) ≈ a fixed local spotlight per token.
- Different: every token has its own window, & many heads run in parallel → no single focus.
```

&nbsp;

### Object-Based Attention
- **What**: Attention selects whole objects, not only regions of space. {cite:p}`duncan1984selective`
- **Why**: Space-only models predict a cost by distance. Data show a cost by object membership.
- **How**:
    1. Perceptual grouping parses the scene into objects → [Gestalt Principles](perception.md#gestalt-principles).
    2. Attention to 1 part of an object spreads to the whole object.
    3. → 2 judgments about 1 object ≈ free. 2 judgments about 2 objects → cost.

```{note} Example
:class: dropdown
Duncan 1984:
- Brief, small (<1°) display: a box with a line struck through it. Both objects overlap in space.
- Box attributes: size, side of a gap. Line attributes: tilt, texture.
- Report 2 attributes of the same object → no loss of accuracy.
- Report 1 attribute of each object → accuracy drops.
- → Same location, different objects → cost. Selection unit = object.
```

```{attention} Q&A
:class: dropdown
*Does object-based replace space-based attention?*

- No. Both components exist. Cueing tasks show a spatial cost & an extra object cost → [Same-Object Advantage](#same-object-advantage).

*What counts as an object?*

- Whatever grouping produces: connected regions, closed contours, common motion.
- → Attention operates on the output of perceptual organization.
```

&nbsp;

#### Same-Object Advantage
- **What**: Invalidly cued targets are found faster in the cued object than in another object at equal distance. {cite:p}`egly1994shifting`
- **Why**: Separate object from space: hold distance fixed, vary object membership.
- **How**: Two-rectangles paradigm.
    1. 2 parallel outline rectangles. Cue 1 end (75% valid).
    2. Invalid target: other end of the cued rectangle, or the equidistant end of the other rectangle.
    3. Same-object invalid RT < different-object invalid RT → object-based component.

```{attention} Q&A
:class: dropdown
*How robust is the effect?*

- Small & variable across studies.
- Excess-success analysis: many articles in this literature report more significant results than their power supports {cite:p}`francis2022excess`.
- → Treat single-study effect sizes with caution.
```

&nbsp;

### Multiple Object Tracking
- **What**: Track several identical moving objects at once, by identity, not by features. {cite:p}`pylyshyn1988tracking`
- **Why**: Test if attention can index several objects in parallel.
- **How**:
    1. Flash a subset of identical items as targets.
    2. All items move randomly.
    3. Targets stop flashing; participant tracks them → identifies them at the end.

```{note} Example
:class: dropdown
Pylyshyn & Storm 1988:
- Track up to 5 of 10 identical, randomly moving objects.
- Display speed set so a serial scan-and-update model gives ≤≈40% accuracy.
- Observed accuracy: 87%.
- → Parallel tracking of several objects.
```

```{attention} Q&A
:class: dropdown
*What mechanism do they propose?*

- **FINST** ("fingers of instantiation"): a small set of pointers that stick to objects & follow them.
- Pointers carry identity via spatiotemporal continuity, not via features.

*Why ≈4?*

- Typical tracking limit ≈ capacity of the focus of attention in memory, ≈4 items {cite:p}`cowan2001magical` → [Embedded-Processes Model](memory.md#embedded-processes-model).
- Limit is not fixed: it trades off with object speed & spacing.

*How does it relate to ML multi-object tracking?*

- ML trackers usually match appearance features + motion.
- Humans track identical objects → spatiotemporal continuity alone can carry identity.
```

&nbsp;

### Attentional Capture
- **What**: Involuntary shift of attention to a stimulus that is irrelevant to the current goal. {cite:p}`yantis1984abrupt`
- **Why**: Goals do not fully control attention. → Which stimuli override goals, & when?
- **How**:
    - **Abrupt onset**: a new object appears → found fast in search, even when it is not predictive of the target.
    - **Salient singleton**: an irrelevant unique color slows search for a unique shape, & vice versa {cite:p}`theeuwes1992perceptual`.
    - Attention focused on the location in advance → no onset advantage.

```{attention} Q&A
:class: dropdown
*Is capture purely bottom-up?*

- Debated. 3 positions:
    - Stimulus-driven: the most salient item always captures first.
    - Goal-contingent: only items that match the search set capture → [Contingent Capture](#contingent-capture).
    - Suppression: salient items can be suppressed before they capture.
- No consensus.

*How does it relate to everyday distraction?*

- Notifications use abrupt onsets & salient colors → strong capture cues.
```

&nbsp;

#### Contingent Capture
- **What**: Only stimuli that match the current attentional control setting capture attention. {cite:p}`folk1992involuntary`
- **Why**: Explain why salient singletons capture in some tasks but not in others.
- **How**: Spatial cueing with the cue property varied.
    1. Search for a color target → color cues capture; onset cues do not.
    2. Search for an onset target → onset cues capture; color cues do not.
    3. → Capture depends on the match between cue & task-relevant property.

```{attention} Q&A
:class: dropdown
*How can goal-contingent & stimulus-driven data both be true?*

- **Signal suppression hypothesis**: a salient item generates a priority signal, but it can be suppressed before it captures.
- Evidence (capture-probe paradigm): brief letters inside search shapes. Under conditions that avoid capture, letter report at the singleton < at nonsingleton distractors {cite:p}`gaspelin2015direct`.
- → Singleton location is actively suppressed, not merely ignored.

*Where does the control setting live?*

- As top-down weights in a priority map → [Guided Search](#guided-search).
```

&nbsp;

### Biased Competition
- **What**: Objects compete for limited representation; top-down & bottom-up biases decide the winner. {cite:p}`desimone1995neural`
- **Why**: Explain the capacity limit & selection as 1 process. No separate filter needed.
- **How**:
    1. Many objects drive overlapping neural populations → mutual suppression.
    2. Bottom-up bias: salience & novelty favor some objects.
    3. Top-down bias: an attentional template (target held in working memory) favors matching objects.
    4. Winner dominates the representation → controls behavior & memory. Losers are suppressed.
    - Neural fragment: 2 stimuli in 1 receptive field → response ≈ response to the attended stimulus alone.

```{attention} Q&A
:class: dropdown
*How does it relate to transformer attention?*

- Shared: competition for a fixed total. Softmax weights sum to 1 per query.
- Shared: query ≈ top-down template; key ≈ item features; query–key match ≈ top-down bias.
- Different: every query reads all values in parallel, over many heads & layers → no global bottleneck. Losers still contribute small weights.
- Different: human competition outcome gates awareness, memory & action globally.
- Different: softmax conserves the total; the [Normalization Model of Attention](#normalization-model-of-attention) has $\sigma$ → total not fixed.
- → [Scaled Dot-Product Attention](../nlp/attn.md#scaled-dot-product-attention).

*Where does the top-down template come from?*

- From working memory → [Visual Working Memory](memory.md#visual-working-memory).

*What does it explain?*

- Set-size costs: more items → more competition.
- Why attention & capacity limits are the same phenomenon, seen from 2 sides.
```

&nbsp;

#### Normalization Model of Attention
- **What**: Attention multiplies the stimulus drive before divisive normalization. {cite:p}`reynolds2009normalization`
- **Why**: Unify the different reported attention effects (response gain, contrast gain, competition) in 1 computation.
- **How**:
    1. Stimulus drive per unit × attention field (gain) → attended input boosted.
    2. Divide by the pooled drive of neighbors + constant $\sigma$.
    3. Boost 1 input → its share ⬆️ & its suppression of rivals ⬆️ → biased competition emerges.

```{note} Math
:class: dropdown
Notations:
- IO:
    - $e_i\geq0$: Stimulus drive to unit $i$ (neuron or item).
    - $r_i$: Output response of unit $i$.
- Params:
    - $a_i>0$: Attention gain on unit $i$ ($a_i>1$ attended, $a_i=1$ neutral).
    - $w_{ij}\geq0$: Weight of unit $j$ in the suppressive pool of unit $i$.
- Hyperparams:
    - $\sigma\geq0$: Semi-saturation constant.

Override: $i,j$ index units, not samples or features.

Model (discretized; exponents omitted):

$$
r_i=\frac{a_i e_i}{\sigma+\sum_j w_{ij}\,a_j e_j}
$$

- Softmax = special case: $a_je_j=\exp(z_j)$, $\sigma=0$, $w_{ij}=1$ → $r_i=\mathrm{softmax}(\mathbf{z})_i$.
    - $z_j$: Logit of unit $j$.
- Gain in softmax form: $a_ie^{z_i}=e^{z_i+\ln a_i}$ → attention gain = additive logit bias.
```

````{important} Code
:class: dropdown
```python
import numpy as np

class NormalizationModel:
    def __init__(self, W, sigma=1.0):
        self.W = W          ## (N, N) suppressive pool weights
        self.sigma = sigma  ## semi-saturation: total response is NOT conserved

    def __call__(self, e, a):
        drive = a * e  ## attention multiplies drive BEFORE normalization
        ## divide by pooled (attention-weighted) drive -> rivals compete
        return drive / (self.sigma + self.W @ drive)

## Example: 2 stimuli in 1 pool; attend stimulus 0
nm = NormalizationModel(np.ones((2, 2)), sigma=0.5)
e = np.array([1.0, 1.0])
print(nm(e, np.array([1.0, 1.0])))  ## [0.4 0.4]
print(nm(e, np.array([2.0, 1.0])))  ## ~[0.571 0.286] -> attended up, rival suppressed

## Softmax as special case: drive = exp(logits), sigma = 0, uniform pool
z = np.array([2.0, 1.0])
print(NormalizationModel(np.ones((2, 2)), sigma=0.0)(np.exp(z), np.ones(2)))  ## ~[0.731 0.269]
```
````

```{attention} Q&A
:class: dropdown
*Why does $\sigma$ matter?*

- $\sigma\gg$ pooled drive → $r_i\approx a_ie_i/\sigma$ → linear gain, no competition.
- $\sigma\ll$ pooled drive → $r_i\approx$ share of the pool → competition.
- $\sigma>0$ → weak total input → low total response. Softmax ($\sigma=0$) must always distribute a total of 1, even over noise.

*Is this a cognitive or a neural model?*

- Neural: it fits single-neuron data in visual cortex.
- It links cognitive biased competition to divisive normalization, a computation found across many brain areas.
```

&nbsp;

## Visual Search
- **What**: Find a target among distractors; measure RT as a function of set size.

### Feature Integration Theory
- **What**: Features register in parallel; binding them into objects needs serial focused attention. {cite:p}`treisman1980feature`
- **Why**: Explain why some targets pop out & others need slow search.
- **How**:
    1. **Preattentive stage**: parallel feature maps (color, orientation, size, ...) over the whole field.
    2. Target with 1 unique feature → detected from its feature map → **pop-out**: RT ≈ flat in set size.
    3. Target defined by a conjunction (green AND T-shaped) → features must be bound at 1 location.
    4. **Focused attention** visits locations 1 at a time → binds features → RT linear in set size.

```{note} Math
:class: dropdown
Notations:
- IO:
    - $N$: Set size (#items in display).
- Params:
    - $a$: Intercept (non-search time).
    - $b$: Search slope (ms/item).
    - $t$: Time to inspect 1 item.

Model:

$$
\text{RT}(N)=a+bN
$$

Serial self-terminating search, random order, no re-inspection:

$$
\mathbb{E}[\#\text{inspected}\mid\text{present}]=\frac{N+1}{2},
\qquad
\mathbb{E}[\#\text{inspected}\mid\text{absent}]=N
$$

- → $b_\text{present}=t/2$, $b_\text{absent}=t$ → slope ratio present : absent = 1 : 2.
```

```{note} Example
:class: dropdown
Treisman & Gelade 1980, Exp. 1:
- Distractors: brown T's & green X's.
- Feature target: blue letter, or letter S → target-present RT ≈ flat in set size.
- Conjunction target: green T → target-present slope ≈29 ms/item.
- Present : absent slope ratio ≈0.43 ≈ 1/2 → fits serial self-terminating search.
- Implied inspection time ≈60 ms/item.
```

```{attention} Q&A
:class: dropdown
*Is search really either parallel or serial?*

- No. Across ≈2,500 sessions: median target-present slope 8.4 ms/item, target-absent 20.1 ms/item. Median ratio ≈2.4; regression of absent on present slopes: slope 1.8 ($r^2=.785$) {cite:p}`wolfe1998what`.
- Slope distributions of feature, conjunction & spatial-configuration searches overlap → a continuum, not 2 classes.
- → A slope does not tell you the task type.

*Does a linear slope with a 2:1 ratio prove serial search?*

- No. Limited-capacity parallel models can mimic both patterns.

*Which problem does FIT solve?*

- **Binding problem**: features coded in separate maps must be joined to the correct object.
- FIT's answer: shared location + focused attention.
- Key evidence → [Illusory Conjunction](#illusory-conjunction).

*How does it relate to CNNs?*

- CNNs compute every feature at every location in parallel. Conjunctions are higher-layer features → no serial binding stage.
- FIT claims human vision has few dedicated conjunction detectors → attention must bind.
```

&nbsp;

#### Illusory Conjunction
- **What**: Wrong binding: features of different objects perceived as 1 object. {cite:p}`treisman1982illusory`
- **Why**: FIT predicts it: w/o focused attention, features are free of their location.
- **How**: Brief display + attention loaded elsewhere → correctly detected features recombine wrongly.

```{note} Example
:class: dropdown
Flanking-digits task:
- Brief display: 2 black digits flank 3 colored letters.
- Report the digits first (primary task) → attention is loaded.
- Then report the letters & their colors.
- Errors such as "red X" when the X was green & another letter was red.
```

```{attention} Q&A
:class: dropdown
*What does it show?*

- Features are coded separately before binding. Binding is a process that can fail.

*Does it occur in normal viewing?*

- Rarely, with full attention & long exposure.
- Bilateral parietal damage → frequent illusory conjunctions even with long exposure.
```

&nbsp;

### Salience Map
- **What**: Topographic map of conspicuity that merges all feature contrasts; attention goes to its peak. {cite:p}`koch1985shifts`
- **Why**: Bottom-up selection needs 1 common currency across features to pick 1 location.
- **How**:
    1. Parallel feature maps: color, intensity, orientation, motion.
    2. Center-surround contrast per map → local conspicuity.
    3. Sum the maps → salience map.
    4. Winner-take-all → attend the maximum.
    5. [Inhibition of Return](#inhibition-of-return) at the winner → next maximum → scan path.
    - Implementation for natural images {cite:p}`itti1998model`.

```{attention} Q&A
:class: dropdown
*Does salience predict where people look?*

- Partly. Free-viewing fixations land on salient regions above chance.
- In real tasks, goals & scene meaning often predict fixations better than salience.

*Salience map vs ML saliency map?*

- Cognitive salience: stimulus-driven conspicuity, computed w/o any task.
- ML [Saliency Map](../dl/repr/interp.md#saliency-map): attribution of a model's output to input pixels.
- Same word, different object.

*Salience map vs priority map?*

- Priority = salience + goals + selection history → [Guided Search](#guided-search).
```

&nbsp;

### Guided Search
- **What**: Parallel feature processing builds a priority map that guides serial selection. {cite:p}`wolfe1989guided`
- **Why**: FIT predicts slow conjunction search. But many conjunction targets are found fast → parallel information must guide serial search.
- **How**:
    1. Preattentive feature maps → bottom-up salience + top-down match to the target template.
    2. Weighted sum + noise → **priority map**.
    3. Attention visits items in descending priority. Each visit → bind & identify → target? → stop.
    4. Strong guidance → target visited early → shallow slope. Noise → some distractors first → nonzero slope.
    - Guided Search 6.0: 5 guidance sources: top-down features, bottom-up features, selection history (priming), reward, scene syntax & semantics {cite:p}`wolfe2021guided`.

````{important} Code
:class: dropdown
```python
import numpy as np

class GuidedSearch:
    def __init__(self, w_bu=1.0, w_td=1.0, noise=0.5, t_item=0.05, base=0.4, seed=0):
        self.w_bu, self.w_td, self.noise = w_bu, w_td, noise
        self.t_item, self.base = t_item, base  ## sec per inspected item; non-search time
        self.rng = np.random.default_rng(seed)

    def priority(self, feats, template):
        ## feats: (N, F) binary features; template: (F,) target features
        bu = np.abs(feats - feats.mean(axis=0)).sum(axis=1)  ## bottom-up: deviation from display average
        td = -np.abs(feats - template).sum(axis=1)           ## top-down: match to target template
        return self.w_bu * bu + self.w_td * td + self.noise * self.rng.standard_normal(len(feats))

    def __call__(self, feats, template, target_idx):
        ## serial, self-terminating inspection in descending priority (target-present trials)
        order = np.argsort(-self.priority(feats, template))
        n_inspected = int(np.flatnonzero(order == target_idx)[0]) + 1
        return self.base + self.t_item * n_inspected

## Example: conjunction search, target = red(1) & vertical(1)
rng = np.random.default_rng(1)
def display(N):
    ## distractors: red-horizontal [1,0] or green-vertical [0,1]; target at index 0
    return np.vstack([[1, 1], np.array([[1, 0], [0, 1]])[rng.integers(0, 2, N - 1)]])

template = np.array([1, 1])
for name, gs in [("unguided", GuidedSearch(w_bu=0.0, w_td=0.0)), ("guided", GuidedSearch())]:
    rt = {N: np.mean([gs(display(N), template, 0) for _ in range(2000)]) for N in (8, 32)}
    print(name, round(1000 * (rt[32] - rt[8]) / 24, 1), "ms/item")
## unguided -> ~25 ms/item (= t_item/2, random order); guided -> a few ms/item
```
````

```{attention} Q&A
:class: dropdown
*Key evidence against pure FIT?*

- Triple conjunction (color × orientation × size), each distractor wrong on 2 features → RT ≈ independent of set size.
- → 2 sources of guidance beat 1. FIT predicts serial search here.

*How does it relate to FIT?*

- FIT ≈ Guided Search with zero guidance for conjunctions.

*How does a target-absent search end?*

- It needs a quitting rule. Models set a quitting threshold & trade it against the miss rate.

*How does it relate to ML?*

- Cheap parallel scoring of all items → expensive serial check of the top candidates.
- ≈ retrieval → reranking; ≈ region proposals → classifier in two-stage detectors.
```

&nbsp;

## Temporal Attention
- **What**: Selection across time: which items in a rapid stream get processed.

### Attentional Blink
- **What**: A 2nd target in a rapid stream is often missed if it comes ≈200–500 ms after the 1st. {cite:p}`raymond1992temporary`
- **Why**: Shows a temporal bottleneck: processing 1 item blocks the next for hundreds of ms.
- **How**: RSVP (rapid serial visual presentation): items at 1 location, ≈10 per second.
    1. T1: identify (e.g., the white letter among black letters).
    2. T2: detect or identify (e.g., an X) at lag $k$ items after T1.
    3. Plot T2 accuracy (given T1 correct) vs lag → U-shaped dip.
    - **Lag-1 sparing**: T2 directly after T1 → often reported.

```{note} Example
:class: dropdown
Raymond, Shapiro & Arnell 1992:
- Probe (T2) poorly detected in a 270 ms window that starts 180 ms after T1.
- Probe directly after T1, or late in the stream → detected well.
- No blink when T1 need not be identified, or when a blank follows T1.
- → The blink needs (a) a T1 task & (b) a stimulus that interrupts T1 processing.
```

```{attention} Q&A
:class: dropdown
*Why does the blink happen?*

- **Two-stage model** {cite:p}`chun1995twostage`:
    1. Stage 1: fast parallel detection of all items. Fragile; the next item overwrites it.
    2. Stage 2: slow, capacity-limited consolidation into working memory.
    3. T1 occupies stage 2 → T2 waits in stage 1 → decays or is overwritten.

*Why lag-1 sparing?*

- The attentional gate opens for T1 & closes slowly → T2 at lag 1 enters with T1.
- Sparing disappears when T1 → T2 needs a spatial shift.

*How does it relate to dual-task limits?*

- Proposed shared cause with the [Psychological Refractory Period](#psychological-refractory-period): 1 slow, serial central stage.
```

&nbsp;

## Capacity & Divided Attention

### Capacity Theory
- **What**: Attention = 1 general pool of mental effort, allocated flexibly across tasks. {cite:p}`kahneman1973attention`
- **Why**: Explain dual-task costs w/o a fixed structural bottleneck. Tasks interfere when total demand > capacity.
- **How**:
    1. Each task demands effort. Demand ⬆️ with difficulty.
    2. Arousal sets available capacity: more capacity at moderately high arousal than at low arousal.
    3. Allocation policy: enduring dispositions (novel signal, own name), momentary intentions, evaluation of demands.
    4. Total demand > capacity → performance drops on 1 or both tasks.
    - Effort is measurable: pupil dilates as memory load ⬆️ & constricts during report {cite:p}`kahneman1966pupil`.

```{attention} Q&A
:class: dropdown
*Main weakness?*

- Circular risk: capacity is inferred from interference, & interference is explained by capacity.
- 1 pool cannot explain why some hard task pairs barely interfere → [Multiple Resource Theory](#multiple-resource-theory).

*Does effort follow intention or demand?*

- Kahneman: mainly demand. Effort rises with the demands of the current task, not by will alone.

*How does it relate to modern control theories?*

- Effort as a cost to trade against reward → [Expected Value of Control](execution.md#expected-value-of-control).
```

&nbsp;

### Multiple Resource Theory
- **What**: Several separate resource pools; interference ⬆️ when 2 tasks draw on the same pool. {cite:p}`wickens2002multiple`
- **Why**: Time-sharing depends on *which* resources 2 tasks share, not only on total difficulty.
- **How**: 4 dichotomous dimensions. Same level on a dimension → more interference.
    - **Stages**: perceptual/cognitive vs response.
    - **Modalities**: visual vs auditory.
    - **Codes**: verbal vs spatial.
    - **Visual channels**: focal vs ambient.

```{note} Example
:class: dropdown
Driving + phone (Strayer & Johnston 2001):
- Simulated driving (tracking) + occasional red/green lights; red → brake.
- Phone conversation → 2× more missed red lights, slower braking.
- Hand-held phone & hands-free phone → same cost. Listening to the radio → no such cost.
- → The cost comes from shared central (cognitive) resources, not from the hands {cite:p}`strayer2001driven`.
```

```{attention} Q&A
:class: dropdown
*Where is it used?*

- Human factors: interface design, workload prediction (e.g., auditory alerts for a visually loaded operator).

*Limits?*

- Many dimensions → many free parameters.
- Central conflict persists across modalities → [Dual-Task Interference](#dual-task-interference).
```

&nbsp;

### Dual-Task Interference
- **What**: Performance drop when 2 tasks run concurrently vs alone. {cite:p}`pashler1994dualtask`
- **Why**: Locate the limit: input, central decision, or output?
- **How**: Even simple tasks interfere. Main source = a central bottleneck, + limits on preparation.
    1. Perception of both stimuli runs in parallel.
    2. Response selection (deciding what to do) handles 1 task at a time.
    3. Stages after the bottleneck (motor execution) can overlap.

```{attention} Q&A
:class: dropdown
*Can practice remove the cost?*

- For some people, nearly. After practice, dual-task RT within ≈11 ms of single-task RT for 1 task pair {cite:p}`schumacher2001virtually`.
- Other participants kept high interference → structural bottleneck vs strategic scheduling: contested.

*Is everyday multitasking parallel?*

- Mostly rapid switching between tasks → [Task Switching](execution.md#task-switching).

*How do cognitive architectures model it?*

- [ACT-R](foundations.md#act-r): 1 production fires at a time → built-in central bottleneck.
- Other architectures allow parallel rule firing → the bottleneck becomes a scheduling strategy.
```

&nbsp;

#### Psychological Refractory Period
- **What**: RT to the 2nd of 2 stimuli ⬆️ as the onset gap (SOA) between them ⬇️. {cite:p}`welford1952psychological`
- **Why**: Cleanest probe of the central bottleneck.
- **How**:
    1. S1 → R1 (e.g., tone → key). S2 → R2 (e.g., letter → voice). Vary SOA.
    2. Short SOA → task-2 response selection waits for task-1 response selection → RT2 ⬆️.
    3. Long SOA → no wait → RT2 = single-task RT.

```{note} Math
:class: dropdown
Notations:
- IO:
    - $\text{SOA}$: Onset gap between S1 & S2.
    - $\text{RT}_2$: RT to S2, measured from S2 onset.
- Params:
    - $\tau^\text{P}_1$: Task-1 perceptual (pre-bottleneck) stage duration.
    - $\tau^\text{C}_1$: Task-1 central (bottleneck) stage duration.
    - $\tau^\text{P}_2$: Task-2 perceptual stage duration.
    - $\tau^\text{C}_2$: Task-2 central stage duration.
    - $\tau^\text{M}_2$: Task-2 motor (post-bottleneck) stage duration.

Model (central bottleneck):

$$
\text{RT}_2=\max\left(\tau^\text{P}_2,\ \tau^\text{P}_1+\tau^\text{C}_1-\text{SOA}\right)+\tau^\text{C}_2+\tau^\text{M}_2
$$

- Short SOA: $\text{RT}_2=\tau^\text{P}_1+\tau^\text{C}_1+\tau^\text{C}_2+\tau^\text{M}_2-\text{SOA}$ → slope $-1$.
- Long SOA: $\text{RT}_2=\tau^\text{P}_2+\tau^\text{C}_2+\tau^\text{M}_2$ → single-task RT.
- Longer $\tau^\text{P}_2$ → absorbed by the $\max$ while $\text{SOA}+\tau^\text{P}_2\leq\tau^\text{P}_1+\tau^\text{C}_1$ ("locus of slack").
    - Past that point → RT2 ⬆️ → effect of $\tau^\text{P}_2$ smaller at short SOA than at long SOA (underadditive).
- Longer $\tau^\text{C}_1$ → RT2 ⬆️ at short SOA.
- Longer task-1 post-bottleneck stage → RT2 unchanged.
```

```{tip} Derivation
:class: dropdown
*Where does the max come from?*

1. Measure time from S1 onset. S2 arrives at $\text{SOA}$.
2. Task-1 central stage ends at $\tau^\text{P}_1+\tau^\text{C}_1$.
3. Task-2 central stage starts when both its input & the bottleneck are ready: $\max(\text{SOA}+\tau^\text{P}_2,\ \tau^\text{P}_1+\tau^\text{C}_1)$.
4. R2 occurs at that start $+\tau^\text{C}_2+\tau^\text{M}_2$.
5. Subtract $\text{SOA}$ → $\text{RT}_2$ formula.
```

```{attention} Q&A
:class: dropdown
*Is the bottleneck structural?*

- Slope $-1$ & locus-of-slack patterns fit a strict bottleneck.
- Capacity-sharing models (graded parallel response selection) fit some data too → debate remains.

*How does it relate to the attentional blink?*

- Both show a slow serial central stage → [Attentional Blink](#attentional-blink).
```

&nbsp;

## Failures of Awareness

### Inattentional Blindness
- **What**: Failure to notice a fully visible but unexpected object while attention is on another task. {cite:p}`mack1998inattentional`
- **Why**: Test if conscious seeing requires attention.
- **How**: Mack & Rock paradigm.
    1. Each trial: judge which arm of a briefly flashed cross is longer.
    2. Critical trial: an extra, unexpected shape appears.
    3. Ask: "Did you see anything else?" → many say no.
    4. 1 critical trial per participant ← after the question, the object is expected.

```{attention} Q&A
:class: dropdown
*What do Mack & Rock claim?*

- No conscious perception of the visual world w/o attention to it.

*Not seen, or seen & forgotten?*

- Retrospective report cannot separate "never seen" from "seen, then forgotten before the question".

*What makes noticing more likely?*

- Similarity to the attended items.
- Lower load on the primary task → [Perceptual Load Theory](#perceptual-load-theory).

*What does it tell us about consciousness?*

- Central data for the question "Is attention necessary for consciousness?" → consciousness theories (AC notes).
```

&nbsp;

#### Sustained Inattentional Blindness
- **What**: Inattentional blindness for a salient, extended, dynamic event. {cite:p}`simons1999gorillas`
- **Why**: Show that the effect is not limited to brief flashes. It occurs for events that last seconds, in plain view.
- **How**: Count passes in a basketball video. A person in a gorilla suit, or a woman with an umbrella, walks through the scene.

```{note} Example
:class: dropdown
Simons & Chabris 1999, 192 observers:
- Overall: 46% did not notice the unexpected event.
- Easy count (total passes): 64% noticed. Hard count (bounce & aerial passes separately): 45%.
- Umbrella woman: 65% noticed. Gorilla: 44%.
- Opaque video: 67% noticed. Transparent, superimposed video: 42%.
```

```{attention} Q&A
:class: dropdown
*Are experts immune?*

- No. Gorilla 48× the size of an average nodule, inserted in a lung CT → 83% of radiologists missed it.
- Eye tracking: most who missed it looked directly at its location {cite:p}`drew2013invisible`.
- → Looking ≠ seeing.

*Why can't you test it twice?*

- Once people know about the gorilla, it is expected → the effect disappears.
```

&nbsp;

### Change Blindness
- **What**: Failure to notice large changes between views when the change signal is masked. {cite:p}`rensink1997see`
- **Why**: Test how much of a scene is stored & compared across views.
- **How**: Flicker paradigm.
    1. Image A (240 ms) → blank (80 ms) → modified image A′ (240 ms) → blank → repeat.
    2. The blank masks the local motion signal that normally draws attention to a change.
    3. Observer presses a key on detecting the change → count alternations.

```{note} Example
:class: dropdown
Rensink, O'Regan & Clark 1997:
- Change to a marginal-interest object → mean 17.1 alternations (10.9 s). Some images > 80 alternations (50 s).
- Change to a central-interest object → mean 7.3 alternations (4.7 s).

Real world (Simons & Levin 1998):
- Experimenter asks a pedestrian for directions. A door passes between them; a different person takes the experimenter's place.
- Only half of the pedestrians noticed the swap {cite:p}`simons1998failure`.
```

```{attention} Q&A
:class: dropdown
*Why does attention matter?*

- A change is seen only when focused attention is on the changing object during the change.
- → Attention is the bottleneck for comparison across views.

*What does it say about scene representation?*

- 2 readings:
    - Sparse: little detail stored; the world serves as its own memory.
    - Rich but not compared: detail stored, comparison fails.
- Change blindness alone cannot decide between them.
- → Related debate on whether experience overflows report → consciousness theories (AC notes).

*How does it relate to visual working memory?*

- Detection needs the pre-change object to be held across the blank → limited by [Visual Working Memory](memory.md#visual-working-memory).

*Inattentional blindness vs change blindness?*

- Inattentional: an unexpected object is never noticed → failure to notice.
- Change: observer looks for a change & still misses it → failure to store or compare.
```

&nbsp;

### Vigilance Decrement
- **What**: Detection of rare signals drops with time on a monotonous watch. {cite:p}`mackworth1948breakdown`
- **Why**: Radar, air traffic control, security & medical screening depend on long monitoring of rare events.
- **How**: Mackworth Clock Test.
    1. A pointer steps around a blank clock face, 1 step per second.
    2. Rare signal: a double jump.
    3. Report each double jump over a long watch (≈2 h).
    4. Hit rate falls; much of the drop occurs in the first ≈30 min.

```{attention} Q&A
:class: dropdown
*Sensitivity loss or criterion shift?*

- Both are reported: $d'$ ⬇️ in some tasks; a more conservative criterion in others → [Signal Detection Theory](perception.md#signal-detection-theory).

*Why does it happen?*

- Contested.
    - Resource account: vigilance is hard mental work & stressful → resources decline {cite:p}`warm2008vigilance`.
    - Underload / mind-wandering accounts: monotony → attention drifts off task.

*Which attention function fails?*

- Alerting: the ability to keep a ready state → [Attention Networks](#attention-networks).
```

&nbsp;
