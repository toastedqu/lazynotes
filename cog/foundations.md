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
# Foundations
What kind of thing is a mind, as an information processor, & how do we study it?
Frameworks, methods, rationality standards & architectures that the other `cog/` pages assume.
Normative choice → [Decision & Game Theory](../math/decision.md). [Dual-process theory](reasoning.md#dual-process-theory) & [metacognition](execution.md#metacognition) live on their own pages.

&nbsp;

## Levels & Approaches

### Marr's Three Levels
- **What**: 3 levels to explain an information-processing system: computational, algorithmic, implementational {cite:p}`marr1982vision`.
- **Why**: Neural or behavioral data alone does not tell *what* a system computes or *why*.
    - Marr: study only neurons to explain perception ≈ study only feathers to explain bird flight.
- **How**:
    1. **Computational**: What problem does the system solve? Why this solution? Which world constraints make it solvable?
    2. **Algorithmic**: Which representation for input & output? Which algorithm maps one to the other?
    3. **Implementational**: Which physical substrate runs the algorithm?

```{note} Example
:class: dropdown
Cash register (Marr's own example):
- **Computational**: addition.
    - Why addition: buying nothing costs nothing; item order does not change the bill; splitting items into 2 piles does not change the total; buying & returning an item costs nothing.
    - → Identity, commutativity, associativity, inverse = the rules of addition.
- **Algorithmic**: decimal numerals + carry rule. Binary numerals = a 2nd valid algorithm.
- **Implementational**: gears or transistors.
- 1 computation ← many algorithms ← many substrates.
```

```{attention} Q&A
:class: dropdown
*Are the levels independent?*

- No. Loosely coupled. Each level constrains the others but does not determine them.
- 1 computation → many algorithms. 1 algorithm → many substrates → multiple realizability.

*Which level comes first?*

- Marr: computational ← you cannot judge an algorithm w/o knowing what it must compute.
- Critique: pure top-down is risky. Limits of time & memory change which computation is plausible → [Resource-Rational Analysis](#resource-rational-analysis) puts these limits into the computational level.

*What happens if you study only the implementation?*

- Standard neuroscience methods (lesions, tuning curves, connectomics, dimensionality reduction) applied to a simulated MOS 6502 chip that runs video games did not reveal how the chip processes information {cite:p}`jonas2017could`.
- Some transistor "lesions" broke only 1 game. → A local lesion effect ≠ a component dedicated to that function.

*How does this relate to interpreting neural nets?*

- Computational level of an LM = task, success criterion & why (e.g., predict the next token of web text; cross-entropy).
- Algorithmic level = architecture, weights, learned features & [circuits](../dl/repr/interp.md#circuit), inference ops. → Mechanistic interpretability works mostly here.
- Implementational level = numerical kernels, memory hierarchy, hardware.
- Behavioral evals constrain computational & algorithmic accounts. Circuit analysis targets algorithmic mechanisms. Neither replaces the other.
- Caveat: this mapping is debated; some authors put weights at the implementational level.
```

&nbsp;

### Information-Processing Approach
- **What**: Model the mind as a system that encodes, transforms, stores & retrieves representations in stages {cite:p}`neisser1967cognitive`.
- **Why**: Behaviorism excluded internal states → could not explain language, memory, planning.
    - Computers & information theory → precise vocabulary for internal processes.
- **How**:
    1. Split a task into stages (e.g., encode → compare → decide → respond).
    2. Give each stage a limited capacity & a duration.
    3. Draw a flowchart model.
    4. Test it with RT, accuracy, capacity limits & error patterns.

```{note} Example
:class: dropdown
- Neisser's definition: "cognition refers to all the processes by which the sensory input is transformed, reduced, elaborated, stored, recovered, and used."
- Flowchart models built in this style: [filter model](attention.md#filter-model) of attention, [modal model](memory.md#modal-model) of memory.
```

```{attention} Q&A
:class: dropdown
*Assumptions?*

- Internal representations carry information about the world.
- Processing = discrete stages, often serial.
- Each stage has limited capacity.
- Behavior is explained by internal processes, not by stimulus-response links only.

*Limits?*

- Strict serial stages fail: many processes run in parallel & cascade → [Connectionism](#connectionism).
- Lab tasks (isolated stimuli, key presses) → low ecological validity. Neisser later made this critique himself.
- Body, environment & real time are absent → [Dynamical Systems Approach](#dynamical-systems-approach), [4E Cognition](#id-4e-cognition).

*Is "information" here Shannon information?*

- Only in early work: e.g., [Hick-Hyman law](decision.md#hick-hyman-law) (RT linear in bits), [channel capacity](../math/info.md#channel-capacity) of the senses.
- Bits failed for memory span: span is limited by meaningful units, not bits → [chunking](memory.md#chunking).
- Later models use "information" informally = content of representations.

*How does it relate to ML?*

- Same stance as a hand-built ML pipeline: stage boxes w/ typed interfaces.
- End-to-end deep learning drops designed stages. Stages, if present, are learned & must be found by interpretability.
```

&nbsp;

### Computational Theory of Mind
- **What**: Mind = computational system; thinking = computation over representations {cite:p}`putnam1967psychological`.
- **Why**: Explains how a physical system can be rational.
    - Rules that act on the form of representations can also preserve their truth.
    - Mental states defined by functional role, not by substrate → 1 mental state can have many physical realizations.
- **How**:
    1. Mental states = states of a computing system.
    2. Mental processes = rule-governed transitions between these states.
    3. Same computation on brain, silicon, or other substrate → same mind-relevant properties.

```{attention} Q&A
:class: dropdown
*Classical vs connectionist CTM?*

- Classical: symbols + structure-sensitive rules → [Language of Thought](#language-of-thought-hypothesis), [PSSH](#physical-symbol-system-hypothesis).
- Connectionist: computation over activation vectors → [Connectionism](#connectionism).
- Both are CTM in the broad sense. They disagree on the algorithmic level.

*Does the Church–Turing thesis prove CTM?*

- No. The [Church–Turing thesis](../math/compute.md#church-turing-thesis) is about effective procedures, not minds.
- CTM is an empirical hypothesis: the mind's processes are computations. It needs evidence.

*Is CTM empty because every physical system "computes"?*

- Objection: under some mapping, any physical system implements any computation.
- Reply: require that the mapping preserves causal & counterfactual structure → not every system implements every computation.

*Does computation give meaning?*

- Not by itself. Syntax ≠ semantics → Chinese Room argument & [symbol grounding problem](representation.md#symbol-grounding-problem).
- CTM explains how representations are processed, not how they get content.

*Does CTM explain consciousness?*

- Not as such. CTM is a theory of cognition. Whether computation is sufficient for experience → consciousness theories (AC notes).
```

&nbsp;

#### Language of Thought Hypothesis
- **What**: Thought runs in an inner language ("Mentalese") w/ combinatorial syntax & compositional semantics {cite:p}`fodor1975language`.
- **Why**: Thought is **productive** (unbounded new thoughts) & **systematic** (related thoughts come together) → needs recombinable, structured representations.
- **How**:
    1. Atomic concepts = symbols.
    2. Symbols combine into sentence-like structures.
    3. Processes act on structure (syntax) → inference that preserves truth.

```{attention} Q&A
:class: dropdown
*Is Mentalese a natural language?*

- No. It comes before natural language. Prelinguistic infants & animals also think.

*Evidence?*

- Mostly an inference to the best explanation: productivity, systematicity & inference need structured representations.
- Rivals: distributed vector representations ([Connectionism](#connectionism)), imagery ([imagery debate](representation.md#imagery-debate)).

*How does it relate to LLMs?*

- Open question: do LLM activations implement structured, recombinable representations?
- [Linear representations](../dl/repr/interp.md#linear-representation-hypothesis) show structure in vectors. They do not show classical constituent structure.
```

&nbsp;

#### Physical Symbol System Hypothesis
- **What**: A physical symbol system has the necessary & sufficient means for general intelligent action {cite:p}`newell1976computer`.
- **Why**: Turns "Can machines think?" into an empirical hypothesis that AI programs can test.
- **How**:
    - **Symbol system**: symbols (physical patterns) → expressions (symbol structures) → processes that create, modify, copy & destroy expressions.
    - **Designation**: expressions stand for objects & processes; the system can run an expression as a process.
    - **Heuristic Search Hypothesis** (same paper): symbol systems solve problems by heuristic search through symbol structures → [problem space](reasoning.md#problem-space).

```{attention} Q&A
:class: dropdown
*What do "necessary" & "sufficient" claim?*

- Necessary: every generally intelligent system, incl. humans, is a physical symbol system.
- Sufficient: a suitably organized symbol system can be generally intelligent.

*Status?*

- Sufficiency: classical symbolic AI did not reach general intelligence; systems were brittle outside their hand-coded domains.
- Necessity: challenged by deep nets that act intelligently w/o explicit symbols. Defenders reply: the nets may implement symbols implicitly. Open.

*How does it relate to LLMs?*

- Tokens are symbols at input & output. Internal computation is over continuous vectors.
- → LLMs fit neither side cleanly.
- Tool-using LLM agents are hybrids: neural model + symbolic tools (code interpreters, search).
```

&nbsp;

### Connectionism
- **What**: Cognition = parallel, distributed activation in networks of simple units; learning = weight change {cite:p}`rumelhart1986parallel`.
- **Why**: Symbolic models are brittle & hand-coded.
    - No graceful degradation, no natural similarity-based generalization, little account of learning.
    - Brains compute with many slow units in parallel.
- **How**:
    1. Represent a concept as a pattern over many units; each unit takes part in many patterns.
    2. Spread activation in parallel through weighted connections.
    3. Learn by weight change from error (backprop) or co-activation (Hebbian).
    4. Store knowledge in weights, not in symbol structures.

```{attention} Q&A
:class: dropdown
*Pros?*

- Graceful degradation: damage → gradual loss, not crash.
- Content-addressable memory: partial cue → completed pattern.
- Similarity-based generalization for free.
- Soft constraint satisfaction: many weak constraints combine.
- Gradual learning curves from data.

*Cons?*

- [Systematicity](#systematicity) challenge.
- Catastrophic interference: new learning overwrites old weights → complementary learning systems (fast hippocampal + slow neocortical learning) {cite:p}`mcclelland1995why`.
- A trained net that fits human data is a 2nd system to explain, not yet a theory.

*Is deep learning connectionism?*

- Same family: distributed representations, gradient learning.
- Differences: scale, architectures (convolution, attention), goal.
    - PDP models: small; fit human errors & RT.
    - Deep learning: maximize task performance.

*Is connectionism only an implementation-level theory?*

- Fodor & Pylyshyn: yes, if it explains systematicity, it implements a classical architecture.
- Connectionists: no. Distributed representations make different algorithmic-level predictions (graded similarity, frequency effects).
```

&nbsp;

#### Systematicity
- **What**: Capacity to think *aRb* comes with the capacity to think *bRa* {cite:p}`fodor1988connectionism`.
    - E.g., anyone who can think "John loves Mary" can think "Mary loves John".
- **Why**: Classical symbol systems explain it by construction. Connectionist nets do not guarantee it.
- **How**: Fodor & Pylyshyn's dilemma:
    1. Classical architecture: structured representations + structure-sensitive processes → systematicity guaranteed.
    2. Net w/o structured representations → systematicity is an accident.
    3. Net w/ structured representations → it implements a classical architecture → connectionism becomes an implementation detail.

```{attention} Q&A
:class: dropdown
*Do neural nets fail it?*

- Standard seq2seq nets failed systematic-generalization tests: learn "jump" alone & "walk twice" → fail "jump twice" (SCAN).
- Meta-learning for compositionality (MLC): a transformer meta-trained on a stream of changing compositional tasks reached human-like systematic generalization {cite:p}`lake2023human`.
- → Systematicity can be learned from the right training distribution, w/o built-in symbols.
- Contested: learned systematicity is not guaranteed systematicity → the dilemma is not fully answered.

*Are humans perfectly systematic?*

- No. Human compositional generalization is strong but imperfect. Errors follow inductive biases.

*How does it relate to LLMs?*

- Live issue. Models trained on "A is B" often fail on "B is A" (reversal curse) → the *aRb*/*bRa* test in a new form.
```

&nbsp;

### Dynamical Systems Approach
- **What**: Cognition = continuous evolution of a coupled brain–body–environment state, modeled by differential equations {cite:p}`vangelder1995what`.
- **Why**: Computation in discrete steps over symbols ignores real time, continuous change & coupling to the world.
- **How**:
    1. Select a few collective variables (e.g., relative phase of 2 limbs).
    2. Model their rate of change w/ differential equations.
    3. Explain behavior by attractors, stability & bifurcations, not by rules over representations.

```{note} Example
:class: dropdown
**Watt governor** (van Gelder's central example). Task: keep a steam engine at constant speed.
- Computational solution: measure speed → compare w/ target → compute valve change → act. Discrete steps over representations.
- Watt's centrifugal governor: spinning arms coupled to the engine & the valve. Arm angle & engine speed change together, continuously. No steps, no stored representation.

**HKB model** of bimanual coordination {cite:p}`haken1985theoretical`:
- Task: wag both index fingers in anti-phase. Increase the frequency.
- Result: at a critical frequency, fingers switch suddenly to in-phase. Lower the frequency again → they stay in-phase.
- Model (relative phase $\phi$):

    $$
    \dot\phi=-a\sin\phi-2b\sin2\phi=-\frac{dV}{d\phi},\qquad V(\phi)=-a\cos\phi-b\cos2\phi
    $$

    - $a,b>0$: coupling coefficients; $b/a$ ⬇️ as movement frequency ⬆️.
- $V''(\pi)=4b-a$ → anti-phase ($\phi=\pi$) stable only if $b/a>1/4$.
- Frequency ⬆️ → $b/a<1/4$ → anti-phase attractor vanishes → phase transition to $\phi=0$. In-phase stays stable → hysteresis.
```

```{attention} Q&A
:class: dropdown
*Does it reject representation?*

- Strong version: yes; cognition needs no internal representations.
- Moderate version: dynamics & representations coexist; dynamics describe how representations change in time.
- Open debate.

*Strengths & limits?*

- ✅ Motor coordination, perception-action loops, development.
- ❌ Language, abstract reasoning, long-range planning: tasks about absent or abstract things seem to need representations.

*How does it relate to ML?*

- RNNs & SSMs are dynamical systems. Trained RNNs solve tasks w/ fixed points, line attractors & rotations.
- → "Computation vs dynamics" is a false dichotomy: dynamical systems can compute. The real question is which description explains better.
```

&nbsp;

### 4E Cognition
- **What**: Cognition is embodied, embedded, enacted & extended, not only inside the head {cite:p}`newen2018oxford`.
- **Why**: Classical cognitivism treats body & world as input & output devices → misses the cognitive work they do.
- **How**:
    - **Embodied**: body & sensorimotor systems shape cognition → [grounded cognition](representation.md#grounded-cognition).
    - **Embedded**: cognition uses environmental structure → less internal computation.
        - E.g., catch a fly ball by running so that the ball's optical image does not accelerate (OAC) or moves on a straight optical path (LOT), not by computing the trajectory. The 2 accounts compete.
    - **Enacted**: cognition = sensorimotor activity of an organism → [Enactivism](#enactivism).
    - **Extended**: external resources can be parts of cognitive processes → [Extended Mind](#extended-mind).

```{attention} Q&A
:class: dropdown
*Weak vs strong claims?*

- Weak (causal): body & world influence cognition. Uncontroversial.
- Strong (constitutive): body & world are parts of cognitive processes. Contested.

*Evidence?*

- Epistemic actions: Tetris players rotate pieces on screen → find fits faster than by mental rotation.
- Some popular embodiment effects did not replicate: the pen-in-mouth facial-feedback effect failed a 17-lab registered replication {cite:p}`wagenmakers2016registered`. → Treat single embodiment effects w/ caution.

*How does it relate to AI?*

- Embodiment critique of LLMs: text-only training → no sensorimotor grounding.
- Counter-trend: multimodal & robotic models.
- Agent harnesses build extension on purpose: tools, files & retrieval do cognitive work outside the weights.
```

&nbsp;

#### Extended Mind
- **What**: An external resource that plays the same functional role as an internal one is part of the mind {cite:p}`clark1998extended`.
- **Why**: **Parity principle**: if a process in the head would count as cognitive, the same process in the world counts too.
- **How**: Otto & Inga:
    1. Inga recalls that the museum is on 53rd Street → walks there.
    2. Otto (Alzheimer's) reads the address in his notebook → walks there.
    3. Notebook plays the role of biological memory → Otto's belief is partly in the notebook.
    4. Conditions: resource reliably available, easy to access, content automatically trusted, content endorsed in the past.

```{attention} Q&A
:class: dropdown
*Objections?*

- Coupling-constitution fallacy: causal coupling to a notebook does not make the notebook cognitive.
- Cognitive bloat: is the whole internet part of every mind? The 4 conditions are meant to block this.

*How does it relate to LLM agents?*

- Memory files, retrieval stores & tools = Otto's notebook.
- [Persistent memory](../nlp/harness.md#persistent-memory) meets the parity conditions when the harness loads it reliably & the model trusts it.
- Same risk: corrupt notebook → corrupt belief (e.g., prompt injection into stored memory).
```

&nbsp;

#### Enactivism
- **What**: Cognition = sense-making through an organism's sensorimotor interaction w/ its world {cite:p}`varela1991embodied`.
- **Why**: Representation-based views assume a pregiven world that the mind copies. Enactivism rejects this.
    - The organism's activity determines which features of the world are relevant.
- **How**: Organism acts → sensory input changes lawfully w/ action → regularities of this loop constitute perception & meaning.

```{attention} Q&A
:class: dropdown
*How does it relate to the ecological approach?*

- Shared: action-centered, anti-representational → [ecological approach](perception.md#ecological-approach).
- Enactivism adds: autonomy of living systems & phenomenology.

*Cons?*

- Hard to turn into quantitative, testable models.
- Strong anti-representationalism struggles w/ planning & abstract thought.

*AI angle?*

- Favors interactive agents that collect their own data (robotics, RL) over passive prediction of fixed text.
```

&nbsp;

### Modularity of Mind
- **What**: Input systems (perception, language) = fast, encapsulated, domain-specific modules; central cognition = non-modular {cite:p}`fodor1983modularity`.
- **Why**: Explains why perception is fast, mandatory & resistant to belief, while thinking is slow & uses all knowledge.
- **How**: Fodor's module criteria:
    1. Domain specific.
    2. Mandatory operation.
    3. Limited central access to intermediate representations.
    4. Fast.
    5. **Informationally encapsulated** ← the key criterion.
    6. Shallow outputs.
    7. Fixed neural architecture.
    8. Characteristic & specific breakdown patterns.
    9. Characteristic developmental pace & sequence.

```{note} Example
:class: dropdown
Müller-Lyer illusion: 2 equal lines, one w/ fins out (>—<; the arrowheads point inward), one w/ fins in (<—>; the arrowheads point outward).
- Measure them → you know they are equal.
- You still see >—< as longer.
- → Perception does not use your belief → encapsulation.
```

```{attention} Q&A
:class: dropdown
*Why is central cognition non-modular?*

- Belief fixation is **isotropic** (any belief can be relevant to any other) & **Quinean** (confirmation depends on the whole belief system).
- Fodor: → central systems resist cognitive science. Related to the frame problem.

*What is massive modularity?*

- Evolutionary-psychology claim: the mind = many specialized modules, central ones included (e.g., cheater detection → [content effects](reasoning.md#content-effects)).
- Uses a weaker notion of module: functional specialization, not encapsulation. Contested.

*Is perception cognitively penetrable?*

- Many reported top-down effects on perception (e.g., goals change perceived distance) → most can be explained by response bias, memory, attention, or low-level confounds {cite:p}`firestone2016cognition`.
- Contested → [top-down effects](perception.md#top-down-effects).

*How does it relate to ML?*

- MoE experts ≠ Fodorian modules: routing is learned, experts are not domain specific in a clean way, not encapsulated.
- Full self-attention lets any token use any other token → closer to Fodor's isotropic central system than to encapsulated modules.
```

&nbsp;

## Methods

### Mental Chronometry
- **What**: Infer the structure & duration of mental processes from response times {cite:p}`posner1978chronometric`.
- **Why**: Mental processes are not observable; their duration is → RT patterns constrain process models.
- **How**:
    1. Vary 1 task factor (e.g., set size, stimulus quality).
    2. Measure RT & accuracy.
    3. Fit RT as a function of the factor → infer stages, serial vs parallel processing, rates.

```{note} Example
:class: dropdown
Sternberg memory scanning {cite:p}`sternberg1966high`:
- Memorize 1–6 digits. See a probe digit. Answer fast: "in the set?"
- RT ⬆️ linearly w/ set size, ≈38 ms per item.
- Same slope for "yes" & "no" → **exhaustive** serial scan.
    - Self-terminating scan predicts a "yes" slope ≈ half the "no" slope.
```

```{attention} Q&A
:class: dropdown
*Why not use RT alone?*

- Speed-accuracy tradeoff: a fast RT can reflect a lax criterion → analyze RT & accuracy together → [speed-accuracy tradeoff](decision.md#speed-accuracy-tradeoff), [drift-diffusion model](decision.md#drift-diffusion-model).

*Does a linear set-size function prove serial search?*

- No. Limited-capacity parallel models can produce the same mean RT functions (serial-parallel mimicry).
- → Need more constraints: full RT distributions, redundant-target tests.
```

&nbsp;

#### Subtractive Method
- **What**: Duration of a stage = RT(task w/ the stage) − RT(task w/o it) {cite:p}`donders1969speed`.
- **Why**: First method to time a single mental operation (Donders, 1868).
- **How**: Donders' 3 tasks:
    1. **a-reaction**: 1 stimulus, 1 response → detection + response.
    2. **c-reaction**: several stimuli, respond to 1 only (go/no-go) → + discrimination.
    3. **b-reaction**: several stimuli, each w/ its own response → + discrimination + response choice.
    4. Discrimination time = c − a. Choice time = b − c.

```{attention} Q&A
:class: dropdown
*Assumption?*

- **Pure insertion**: adding a stage leaves all other stages unchanged.

*Why does it fail?*

- Inserting a stage can change other stages (e.g., response preparation differs in go/no-go vs choice).
- The method cannot test its own assumption → [Additive Factors Method](#additive-factors-method).

*Is it still in use?*

- Yes, implicitly: task-minus-control subtraction in brain imaging inherits pure insertion.
```

&nbsp;

#### Additive Factors Method
- **What**: Infer processing stages from whether 2 factors' effects on mean RT add or interact {cite:p}`sternberg1969discovery`.
- **Why**: Avoids pure insertion: manipulations change stage durations, not the set of stages.
- **How**:
    1. Cross 2 factors in a factorial design.
    2. Additive effects (no interaction) → the factors affect different stages.
    3. Interaction → the factors affect at least 1 common stage.

```{note} Example
:class: dropdown
Memory scanning (practiced subjects):
- Degraded probe → RT ⬆️ by a constant at every set size (intercept ⬆️, slope unchanged).
- Set size → slope.
- Additive → encoding & comparison = separate stages.
```

```{attention} Q&A
:class: dropdown
*Assumptions?*

- Serial, discrete stages.
- Total RT = sum of stage durations.
- Each factor changes only the duration of the stages it affects.

*What breaks?*

- Continuous (cascade) processing can produce near-additive effects w/o discrete stages.
- → Additivity is evidence for stages, not proof.
```

&nbsp;

### Double Dissociation
- **What**: Damage A impairs task X but spares Y; damage B impairs Y but spares X {cite:p}`teuber1955physiological`.
- **Why**: A single dissociation can reflect task difficulty (Y is just easier).
    - The crossed pattern rules out a "1 resource, X harder than Y" explanation → evidence for partly separable processes, not proof of separate modules.
- **How**: Find 2 patients (or 2 manipulations) w/ opposite spared/impaired profiles → infer separable systems.

```{note} Example
:class: dropdown
Short-term vs long-term memory:
- H.M.: normal digit span; cannot form new long-term memories.
- K.F.: digit span ≈2; normal long-term learning.
- → STM & LTM are separable → [modal model](memory.md#modal-model).
```

```{attention} Q&A
:class: dropdown
*Does a double dissociation prove modules?*

- No. Lesions to different parts of 1 connectionist network, w/o separate modules, produced a double dissociation between concrete & abstract word reading {cite:p}`plaut1995double`.
- → Consistent w/ modules, not proof of them.

*Assumptions?*

- Lesions remove components; they do not create new strategies.
- The patient's system was typical before damage.
- Each task uses mostly the process it is meant to measure.

*How does it relate to ML interpretability?*

- Ablation & [activation patching](../dl/repr/interp.md#activation-patching) use the same logic on NNs.
- Same caveats: redundancy & self-repair can hide function; distributed representations can produce dissociations w/o modules.
```

&nbsp;

### Protocol Analysis
- **What**: Use concurrent think-aloud reports as data on the sequence of attended information {cite:p}`ericsson1980verbal`.
- **Why**: RT & accuracy show outcomes. Long tasks (problem solving, expertise) need the intermediate steps.
- **How**:
    1. Ask the subject to say thoughts aloud during the task, not to explain them.
    2. Transcribe & segment the speech.
    3. Code each segment against a task model (e.g., [problem space](reasoning.md#problem-space) states & operators).

```{attention} Q&A
:class: dropdown
*Are verbal reports valid?*

- Introspective "why" reports often are not. Shoppers picked the right-most of 4 identical stockings ≈4× as often as the left-most. They cited quality, never position {cite:p}`nisbett1977telling`.
- Ericsson & Simon: reports are valid only for currently attended information, said during the task.
    - Level 1: say verbal thoughts. Level 2: put nonverbal thoughts into words. → slower, same steps.
    - Level 3: explain thoughts → can change the process.
- Retrospective "why" questions → the subject infers causes, does not report them.

*How does it relate to LLMs?*

- Chain-of-thought ≈ think-aloud.
- Same gap: a stated rationale ≠ the causal process. CoT can be unfaithful, like Nisbett-Wilson confabulation.
- → Check causal claims w/ interventions (e.g., [activation patching](../dl/repr/interp.md#activation-patching)), not w/ self-report.
```

&nbsp;

## Rationality

### Rational Analysis
- **What**: Explain cognition as the optimal solution to a problem that the environment poses {cite:p}`anderson1990adaptive`.
- **Why**: Data underdetermine mechanisms. Environment statistics constrain behavior strongly → explain "why" before "how".
- **How**: Anderson's 6 steps:
    1. Specify the goals of the system.
    2. Model the environment that the system is adapted to.
    3. Make minimal assumptions about computational limits.
    4. Derive the optimal behavior from 1–3.
    5. Compare predictions w/ data.
    6. If predictions fail, iterate.

```{note} Example
:class: dropdown
Memory: probability of retrieval tracks the odds that an item will be needed, as measured in environmental statistics → [rational analysis of memory](memory.md#rational-analysis-of-memory).
```

```{attention} Q&A
:class: dropdown
*Does it claim the mind is optimal?*

- No. It is a method: optimality generates hypotheses.
- A deviation → wrong goal, wrong environment model, or a neglected limit → revise.

*How does it relate to Marr's levels?*

- It makes the [computational level](#marrs-three-levels) operational & adds the environment model as the main constraint.

*Cons?*

- Many free choices (goal, environment model) → risk of post-hoc fits.
- Applies best to single steps (1 retrieval, 1 categorization). Multi-step cognition needs process limits → [Resource-Rational Analysis](#resource-rational-analysis).

*Does it apply to LLMs?*

- Yes. Predict LLM behavior from the problem it was trained on: next-token prediction on internet text.
- LLMs are less accurate when the correct output is low-probability text. E.g., they decode a shift-13 cipher (common online) far better than other shifts {cite:p}`mccoy2024embers`.
```

&nbsp;

### Bounded Rationality
- **What**: Rational choice under limited information, time & computation {cite:p}`simon1955behavioral`.
- **Why**: [Expected-utility](../math/decision.md#expected-utility) maximization needs all options, outcomes & probabilities + unlimited computation → impossible for real agents.
- **How**:
    1. Search options one at a time, not all at once.
    2. Use simplified models of the world.
    3. Stop when an option is good enough → [Satisficing](#satisficing).

```{attention} Q&A
:class: dropdown
*What is the scissors metaphor?*

- Behavior is shaped by 2 blades: structure of the task environment & computational capacities of the agent {cite:p}`simon1990invariants`.
- Study only 1 blade → no explanation.

*Which research programs grew from it?*

- Heuristics & biases: limits → systematic errors → [heuristics & biases](decision.md#heuristics-biases).
- Ecological rationality: simple heuristics fitted to environments can beat complex models → [fast-and-frugal heuristics](decision.md#fast-and-frugal-heuristics).
- Optimization under constraints: limits enter the objective → [Bounded Optimality](#bounded-optimality), [Resource-Rational Analysis](#resource-rational-analysis).

*Is bounded rationality = optimization under constraints?*

- Simon: no. Computing the constrained optimum can cost more than the original problem → infinite regress.
- Resource-rational analysis keeps the optimization at the theorist's level; the mind need not compute it.

*How does it relate to ML?*

- Every deployed model is bounded: fixed compute, context window, latency budget.
```

&nbsp;

#### Satisficing
- **What**: Choose the first option that meets an aspiration level {cite:p}`simon1956rational`.
- **Why**: Search is costly. The best option is unknown until all options are seen.
- **How**:
    1. Set an aspiration level.
    2. Inspect options one at a time.
    3. Accept the first option that meets the level.
    4. Adapt the level: raise it if good options come easily; lower it if search fails.

```{note} Math
:class: dropdown
Process:

$$
i^\star=\min\{i:u(a_i)\geq\alpha\}\ \rightarrow\ \text{choose }a_{i^\star}
$$

- $a_i$: $i$-th option in search order.
- $u$: Utility function.
- $\alpha$: Aspiration level.
- No $i$ qualifies → lower $\alpha$ & search again.
```

````{important} Code
:class: dropdown
```python
import numpy as np

class Satisficer:
    def __init__(self, aspiration):
        self.aspiration = aspiration

    def __call__(self, utilities):
        ## inspect in search order; stop at the first "good enough" option
        for i, u in enumerate(utilities):
            if u >= self.aspiration:
                return i, i + 1  ## (chosen index, #options inspected)
        ## nothing meets the bar -> no choice; caller lowers the aspiration & searches again
        return None, len(utilities)

## Example
u = np.array([3.0, 7.0, 5.0, 9.0])
print(Satisficer(aspiration=6.0)(u))  ## (1, 2): takes 7 after 2 looks
print(int(np.argmax(u)), len(u))      ## 3 4: maximizer takes 9 after 4 looks
```
````

```{attention} Q&A
:class: dropdown
*Satisficing vs optimal stopping?*

- Optimal stopping (e.g., secretary problem): the threshold comes from a global optimization.
- Satisficing: the threshold comes from aspiration & adapts with experience; no global optimization.
- With explicit search costs, the optimal policy is often a threshold rule → satisficing can coincide w/ optimal behavior.

*How does it relate to ML?*

- Satisficing metrics: constraints that only need to clear a bar (latency, memory) vs 1 optimizing metric → [metric vs loss](../ml/eval.md#metric-vs-loss).
- Agent loops that stop when a check passes, not when the answer is provably best.
```

&nbsp;

### Bounded Optimality
- **What**: Agent program w/ the highest expected utility among the programs that a given architecture can run in a given environment class {cite:p}`russell1995provably`.
- **Why**: Perfect rationality is infeasible.
    - "Calculative rationality" (optimal if computed instantly) is irrelevant when deliberation takes time.
    - → Need an optimality target that a real machine can reach.
- **How**: Fix the machine & the environment class → optimize over programs, not over actions → time & computation costs enter automatically.

```{attention} Q&A
:class: dropdown
*Bounded optimality vs bounded rationality?*

- Bounded rationality (Simon): descriptive; replaces optimization w/ satisficing.
- Bounded optimality: normative; optimization over programs under constraints.

*How does it relate to AI?*

- Metareasoning: select a computation by its value of computation = expected gain in decision quality − its cost → same logic as [value of information](../math/prob/bayes.md#value-of-information).
- Reasoning LLMs w/ thinking budgets: how long to think is itself a decision.
```

&nbsp;

### Resource-Rational Analysis
- **What**: Explain cognition as the optimal use of limited computational resources {cite:p}`lieder2020resource`.
- **Why**: Rational analysis ignores the cost of computation. Heuristics-and-biases research lists errors w/o a unifying principle.
    - → Derive heuristics & biases as optimal under computational costs.
- **How**: 5 steps:
    1. State the problem & its ideal solution (computational level).
    2. Posit a class of algorithms the mind can run, their resource costs & the utility of accuracy.
    3. Find the algorithm in this class w/ the best accuracy–cost tradeoff.
    4. Test its predictions against data.
    5. Refine steps 1–2 → iterate or stop.

```{note} Math
:class: dropdown
Objective:

$$
h^\star=\arg\max_{h\in\mathcal{H}_M}\ \mathbb{E}\left[u(\text{result}_h)\right]-\mathbb{E}\left[\text{cost}(t_h,\rho,\lambda)\right]
$$

- $\mathcal{H}_M$: Heuristics (algorithms) that the mind's architecture $M$ can execute.
- $u(\text{result}_h)$: Utility of the judgment or decision that $h$ produces.
- $t_h$: Execution time of $h$.
- $\rho$: Cognitive resources that $h$ uses.
- $\lambda$: Opportunity cost per unit of resource & time.
- Expectations: over situations & the stochastic execution of $h$.
```

```{note} Example
:class: dropdown
"One & done" {cite:p}`vul2014one`:
- Agent approximates a Bayesian posterior by $k$ samples, then picks the action most samples favor.
- Each sample costs time. Goal: max reward rate over many decisions.
- Result: if action time / sample time < 10 (symmetric utility), $k=1$ is optimal.
- 1 sample → choose each action w/ its posterior probability → **probability matching**.
- → A classic "irrational" pattern becomes resource-rational.
```

```{attention} Q&A
:class: dropdown
*What does it explain?*

- [Anchoring & adjustment](decision.md#anchoring-adjustment) as early stopping of costly adjustment.
- Probability matching (above).
- Allocation of cognitive control → [expected value of control](execution.md#expected-value-of-control).

*Cons?*

- More free choices than rational analysis: algorithm class, cost function, utility → risk of just-so stories.
- The optimal algorithm can be intractable to find → it is the theorist's computation, not the mind's.

*How does it relate to Marr's levels?*

- Fills the gap between the computational & algorithmic levels: optimal algorithm, given the architecture's costs.

*How does it relate to ML?*

- Same tradeoff as adaptive computation: early exit, thinking budgets, test-time compute allocation.
- Amortized inference: learn cheap heuristics that are good on the training distribution.
```

&nbsp;

### Bayesian Models of Cognition
- **What**: Model cognition as probabilistic inference over structured hypotheses, w/ priors fitted to the environment {cite:p}`tenenbaum2011how`.
- **Why**: Humans generalize from sparse, noisy, ambiguous data (e.g., a new word from 3 examples) → needs strong structured priors + principled uncertainty.
- **How**:
    1. Define a hypothesis space, often structured (trees, graphs, grammars, programs).
    2. Set prior & likelihood from the task & the environment.
    3. Compute the posterior w/ [Bayes' rule](../math/prob/bayes.md#bayes-rule) → predict behavior, often via [Bayesian decision theory](../math/prob/bayes.md#bayesian-decision-theory).
    4. Hierarchical priors → learn the priors themselves ("learning to learn").
    5. Approximate inference (e.g., sampling) → link to process models.

```{attention} Q&A
:class: dropdown
*Where does it succeed?*

- Perception & cue combination → [Bayesian observer](perception.md#bayesian-observer).
- Concept & word learning → [Bayesian concept learning](representation.md#bayesian-concept-learning).
- Causal induction → [causal Bayes nets](reasoning.md#causal-bayes-nets-in-cognition).
- Inference about other minds → [Bayesian theory of mind](language.md#bayesian-theory-of-mind).

*Main critiques?*

- 2 influential critiques {cite:p}`jones2011bayesian,bowers2012bayesian`:
    - Jones & Love: "Bayesian Fundamentalism" = computational level only. It ignores mechanism, representation & process data → weak constraints. Their alternative, "Enlightenment": integrate Bayesian models w/ mechanisms.
    - Bowers & Davis: priors, likelihoods & decision rules are often chosen after the data → "just-so stories". Bayesian models are rarely tested against non-Bayesian alternatives. Neural evidence is weak.
- Defenders: Bayesian modeling is a method for computational-level theories, not a claim of optimality. Priors measured independently (e.g., environment statistics) → real predictions.

*Is the mind Bayes-optimal?*

- No single answer. Near-optimal fits in perception & motor control. Systematic deviations in explicit probability judgment → [base-rate neglect](decision.md#base-rate-neglect).
- Deviations → approximate inference under resource limits → [Resource-Rational Analysis](#resource-rational-analysis).

*How does it relate to ML?*

- Same toolbox as probabilistic ML & probabilistic programming.
- Bayesian model = what to infer; NN = how to infer fast (amortized inference). Meta-learned networks can approximate Bayesian inference → the 2 camps converge.
```

&nbsp;

## Cognitive Architectures

### Cognitive Architecture
- **What**: Fixed set of mechanisms & memories that, w/ task knowledge, produces all cognitive behavior {cite:p}`newell1990unified`.
- **Why**: Isolated micro-theories of single effects do not add up to a theory of mind {cite:p}`newell1973you`.
    - 1 system for all tasks → strong constraints → real predictions.
- **How**:
    1. Specify fixed structure: memories, processors, cycle time, learning mechanisms.
    2. Add task knowledge (rules, facts).
    3. Run the model → behavior w/ timing & errors → compare w/ human data.

```{attention} Q&A
:class: dropdown
*Architecture vs model?*

- Architecture = fixed (≈ CPU + OS).
- Model = architecture + task knowledge (≈ program).

*Why use 1 architecture for all tasks?*

- New model per task → too many degrees of freedom → fits anything.
- Same architecture & parameters across tasks → each new task tests the theory.

*Main families?*

- Symbolic: [Soar](#soar).
- Hybrid symbolic–subsymbolic: [ACT-R](#act-r).
- Emergent / neural: architectures built from simulated neurons.

*How does it relate to LLM agent harnesses?*

- A harness fixes memory stores, control loop & tools. The LLM supplies flexible procedural knowledge → [CoALA](#coala).
```

&nbsp;

### ACT-R
- **Name**: Adaptive Control of Thought–Rational {cite:p}`anderson2004integrated`
- **What**: Hybrid architecture: symbolic production rules & chunks + subsymbolic activations & utilities.
- **Why**: Unify perception, memory, problem solving & learning in 1 model w/ quantitative RT & error predictions.
    - "Rational": subsymbolic quantities follow a rational analysis of the environment.
- **How**:
    1. Modules communicate through buffers (e.g., visual-location, visual-object, manual, retrieval, goal).
    2. Each buffer holds 1 chunk → working memory is small.
    3. Procedural module matches production rules against buffer contents; 1 rule fires per cycle (≈50 ms).
    4. Declarative retrieval: chunk activation (recency, frequency, context) sets retrieval probability & latency → [rational analysis of memory](memory.md#rational-analysis-of-memory).
    5. Learning: new chunks; production compilation (2 rules → 1 faster rule); rule utilities updated by reward.

```{attention} Q&A
:class: dropdown
*Pros?*

- Quantitative predictions (RT, errors, learning curves) across many tasks: memory, arithmetic, driving, human-computer interaction.
- Modules mapped to brain regions → predictions for imaging data.

*Cons?*

- Modeler writes many task-specific rules → task knowledge is engineered, not learned.
- Hard to scale to open-ended knowledge.

*How does it relate to RL?*

- Rule utility update: $U\leftarrow U+\alpha(R-U)$ → a delta rule, like [Rescorla-Wagner](learning.md#rescorla-wagner-model) & [TD learning](../rl/value.md#td-learning) w/o bootstrapping.

*What does the 1-rule-per-cycle limit predict?*

- A central serial bottleneck → dual-task costs, e.g., the [psychological refractory period](attention.md#psychological-refractory-period).
```

&nbsp;

### Soar
- **What**: Symbolic architecture: all goal-directed behavior = search in problem spaces; learning = chunking of impasse results {cite:p}`laird1987soar`.
- **Why**: General intelligence via 1 mechanism for all tasks & all learning → Newell's unified-theory program.
- **How**:
    1. Current state in working memory; long-term knowledge as production rules.
    2. Decision cycle: rules propose operators → preferences compare them → select 1 → apply it.
    3. **Impasse** (no operator, tie, conflict) → create a substate → solve it by the same search.
    4. **Chunking**: compile the substate's result into a new rule → same situation later → no impasse.

```{attention} Q&A
:class: dropdown
*Soar chunking vs memory chunking?*

- Different mechanisms. Soar: learn a rule from problem solving. Memory: group items into larger units → [chunking](memory.md#chunking).
- Shared idea: practice → larger units → faster performance → [power law of practice](learning.md#power-law-of-practice).

*What did later versions add?*

- RL, semantic & episodic memory, mental imagery → beyond pure production rules.

*How does it relate to LLM agents?*

- Impasse → substate ≈ agent subgoals & sub-agents.
- Chunking ≈ distill slow reasoning into a fast policy (e.g., train on reasoning outputs → answer directly).

*Cons?*

- Less fitted to human quantitative data than ACT-R; used more as an AI system.
```

&nbsp;

### Common Model of Cognition
- **What**: Consensus architecture distilled from ACT-R, Soar & Sigma: perception & motor, working memory, declarative & procedural long-term memory {cite:p}`laird2017standard`.
- **Why**: Cumulative reference point across AI, cognitive science, neuroscience & robotics, like the standard model in physics.
- **How**:
    1. Working memory = hub; perception, motor & long-term memories interact through it.
    2. Procedural memory: rules matched against working memory select 1 deliberate act per cycle (≈50 ms in humans).
    3. Declarative memory: facts & episodes, retrieved by cue into working memory.
    4. All long-term knowledge is learnable, incl. metadata (e.g., activation, utility).
    5. Complex behavior = sequence of cycles.

```{attention} Q&A
:class: dropdown
*Name?*

- Proposed as the "Standard Model of the Mind"; later renamed the Common Model of Cognition.

*What does it leave open?*

- Internal processing of perception & motor modules; emotion; metacognition; social cognition.

*How does it relate to LLM agents?*

- Same slots appear in agent designs: context = working memory; retrieval store = declarative memory; LLM + code = procedural memory → [CoALA](#coala).
```

&nbsp;

### CoALA
- **Name**: Cognitive Architectures for Language Agents {cite:p}`sumers2024cognitive`
- **What**: Cognitive-architecture framework for LLM agents: memory modules, internal & external actions, decision cycle.
- **Why**: LLM agents are built ad hoc → no shared vocabulary to compare or design them.
    - LLMs ≈ probabilistic production systems → classical architectures transfer.
- **How**:
    1. **Memory**: working memory + long-term episodic, semantic & procedural memory (procedural = LLM weights + agent code).
    2. **Actions**: internal (reasoning, retrieval, learning) & external (grounding: tools, environment, dialogue).
    3. **Decision cycle**: plan (propose → evaluate → select) → execute → observe → repeat.

```{attention} Q&A
:class: dropdown
*How does it map to classical architectures?*

- LLM replaces hand-written production rules w/ flexible learned procedural knowledge.
- Context window = working memory. External stores = episodic & semantic memory.

*How does it relate to agent harnesses?*

- [Persistent memory](../nlp/harness.md#persistent-memory) & tools = long-term memory & external actions. The agent loop = decision cycle.

*Limits?*

- Descriptive design framework, not a tested theory of human cognition → no predictions for human data.
```

&nbsp;
