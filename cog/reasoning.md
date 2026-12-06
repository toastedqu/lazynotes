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
# Reasoning & Problem Solving
How the mind derives new conclusions (deduce, induce, infer causes, map analogies) & searches for solutions.
Judgment heuristics & choice live in [Judgment & Decision-Making](decision.md). Normative inference lives in [Bayes' Rule](../math/prob/bayes.md#bayes-rule).

Notations:
- $c$: Candidate cause is present.
- $\neg c$: Candidate cause is absent.
- $e$: Effect occurs.

&nbsp;

## Dual-Process

### Dual-Process Theory
- **What**: 2 types of processing: autonomous Type 1 vs working-memory-dependent Type 2. {cite:p}`evans2013dual`
- **Why**: The same person gives a fast, compelling, wrong answer & can still correct it.
    - → Need to explain the conflict between a compelling default & a later reflective correction.
- **How** (default-interventionist version):
    1. Type 1 delivers a fast default response.
    2. Type 2 may intervene: hold the default aside (**cognitive decoupling**) → simulate alternatives in WM.
    3. Override → needs time, WM capacity, & a disposition to check.

```{dropdown} Table: Defining features vs typical correlates
| | Type 1 | Type 2 |
|:--|:--|:--|
| **Defining** | Autonomous: runs when triggered; minimal WM demand | Needs WM; cognitive decoupling → hypothetical thinking |
| **Typical correlates** (❌defining) | Fast, parallel, high capacity, nonconscious, independent of cognitive ability | Slow, serial, capacity-limited, conscious, correlated w/ cognitive ability |
```

```{attention} Q&A
:class: dropdown
*What is the evidence?*

- Conflict problems: heuristic answer ≠ normative answer → e.g., [belief bias](#belief-bias), [CRT](#cognitive-reflection-test), [base-rate neglect](decision.md#base-rate-neglect).
- Time pressure → more belief-based answers in syllogisms {cite:p}`evans2005rapid`.
- Individual differences: normative answers on conflict problems correlate w/ cognitive ability → Type 2 signature.

*Type 1 = bias, Type 2 = correct?*

- No. Evans & Stanovich call this a misconception.
- Type 1 can be right: expert pattern recognition → [Expertise](#expertise).
- Type 2 can be wrong: wrong rule, or reasoning toward a wanted answer → [Motivated Reasoning](#motivated-reasoning).

*Fast response ⇒ Type 1?*

- No. Speed is a correlate, not a definition.
- A practiced rule can run fast → [Logical Intuition](#logical-intuition).

*2 systems or 2 types?*

- Evans & Stanovich prefer "types" of processing.
- Type 1 = many autonomous subsystems; Type 2 ≠ 1 brain system.

*What are the main critiques?*

- Feature clusters do not co-occur; definitions vague; hard to falsify → [Unimodel](#unimodel).
- Correct answers appear early → [Logical Intuition](#logical-intuition).

*How does it relate to chain-of-thought (CoT)?*

- Loose analogy: direct answer ≈ Type 1; CoT tokens ≈ external WM for serial steps ≈ Type 2. → [Reasoning Model](../nlp/models.md#reasoning-model).
- Caution: 1 network makes both outputs; no separate system.
- Caution: newer LLMs pass CRT items even w/o CoT → [CRT](#cognitive-reflection-test).

*How does it relate to consciousness?*

- Type 2 is usually conscious, but Evans & Stanovich define it by WM, not by consciousness.
- WM ↔ global availability of content → consciousness theories (AC notes).
```

&nbsp;

#### System 1 & System 2
- **What**: Kahneman's 2 metaphorical agents: fast, automatic System 1 vs slow, effortful, "lazy" System 2. {cite:p}`kahneman2011thinking`
- **Why**: Shared vocabulary for heuristics & biases.
    - Explains why errors survive: System 1 proposes; System 2 often endorses w/o checking.
- **How**:
    1. System 1 runs all the time → impressions, intuitions, feelings.
    2. System 2 monitors, but effort is costly → it accepts most System 1 output.
    3. Error = System 1 gives a wrong answer & System 2 does not catch it.

```{attention} Q&A
:class: dropdown
*Are the systems real brain systems?*

- No. Kahneman calls them "fictitious characters": a narrative device.
- The terms "System 1/System 2" come from Stanovich & West (2000).

*What is attribute substitution?*

- Hard target question → System 1 answers an easier, related question → System 2 accepts it.
- E.g., "How happy are you with your life?" → "What is my mood right now?"
- Explains [representativeness](decision.md#representativeness-heuristic) & [availability](decision.md#availability-heuristic) as substitutions.

*Why "lazy" System 2?*

- Effort is aversive & limited → default = least effort.
- → Most errors are failures to check, not failures to compute.
```

&nbsp;

#### Unimodel
- **What**: 1-process alternative: intuitive & deliberate judgments both apply if-then rules. {cite:p}`kruglanski2011intuitive`
- **Why**: The dual-system dichotomies do not align (fast ≠ always associative; rules ≠ always slow).
    - Critics conclude that 2-system models give little scientific advance & need sharper definitions {cite:p}`keren2009two`.
- **How**:
    1. Task & memory → set of applicable rules.
    2. Processing capacity & motivation → select a rule from that set.
    3. Accuracy ← match between rule & environment (ecological rationality) → [fast-and-frugal heuristics](decision.md#fast-and-frugal-heuristics).

```{attention} Q&A
:class: dropdown
*Are deliberate judgments more accurate?*

- Not in general. Accuracy ← fit between rule & environment.
- A heuristic that ignores information can beat a strategy w/ more information & computation.

*How do Evans & Stanovich reply?*

- Critiques hit some dual-process theories, not all; they are overstated.
- The WM-based definition of Type 2 survives the critiques.

*Who is right?*

- Open. Part of the debate is terminological: "2 types of process" vs "1 rule system w/ continuous parameters".
- Test that separates them: a dissociation that no single capacity or motivation parameter explains.
```

&nbsp;

#### Logical Intuition
- **What**: Fast, automatic sensitivity to logical or probabilistic principles, active even when a biased answer wins. {cite:p}`deneys2012bias`
- **Why**: Biased reasoners still detect that their answer conflicts w/ the norm.
    - → Some normative knowledge must also operate at Type 1.
- **How**:
    1. Compare conflict problems (heuristic ≠ normative) w/ no-conflict controls.
    2. Biased answers on conflict problems → slower & less confident → implicit conflict detection.
    3. Two-response paradigm: fast answer under deadline or WM load → then a free final answer.

```{attention} Q&A
:class: dropdown
*What is the key result?*

- Correct, logical answers often appear already as the fast first answer, given w/ high confidence {cite:p}`bago2017fast`.
- → Time-course assumption fails: correct ≠ always "late Type 2 correction".

*What model follows?*

- Several Type 1 intuitions compete; the strongest wins.
- Type 2 is triggered by uncertainty (2 intuitions close in strength).

*Does this kill dual-process theory?*

- No. It revises it: Type 1 can carry logic; Type 2 is still needed for new or long derivations.
```

&nbsp;

### Cognitive Reflection Test
- **What**: 3 math word problems; each has a fast, wrong lure answer. {cite:p}`frederick2005cognitive`
- **Why**: Measure the tendency to check & override an intuition, not only the ability to compute.
- **How**: Count correct answers (0–3).
    - Typical error = the lure itself → evidence of an unchecked intuition, not random error.

```{note} Example
:class: dropdown
| Item | Lure | Correct |
|:--|:--|:--|
| A bat & a ball cost \$1.10 in total. The bat costs \$1.00 more than the ball. How much does the ball cost? | 10¢ | 5¢ |
| 5 machines make 5 widgets in 5 min. How long do 100 machines need for 100 widgets? | 100 min | 5 min |
| A lily-pad patch doubles in size each day. It covers the lake in 48 days. When does it cover half? | 24 days | 47 days |

Bat & ball: ball $=x$, bat $=x+1.00$ → $2x+1.00=1.10$ → $x=0.05$.

Frederick (2005):
- 3,428 respondents, 35 studies: mean score 1.24 / 3.
- MIT students: mean 2.18.
- Bat & ball: more than half of the students at MIT, Princeton & Harvard gave 10¢.
```

```{attention} Q&A
:class: dropdown
*What does the CRT measure?*

- Contested. Reflection (override disposition) vs numeracy vs general ability.
- It correlates w/ IQ & numeracy → part of the score is ability.

*Why is it fragile as a test?*

- 3 public items → many online participants saw them before → raw scores ⬆️.
- → Researchers built new item sets w/ the same lure structure.

*How do LLMs do on CRT-style items?*

- Older GPT models: as size ⬆️ → more human-like lure answers.
- ChatGPT-3.5 & GPT-4: mostly correct, even when prevented from writing CoT {cite:p}`hagendorff2023human`.
- → Correct answers ≠ evidence of a "System 2"; the direct (System-1-like) generation itself became more accurate.
- Caution: items are in training data → contamination.
```

&nbsp;

### Motivated Reasoning
- **What**: Reasoning biased by a goal to reach a particular conclusion (directional goal), not by an accuracy goal. {cite:p}`kunda1990case`
- **Why**: Explains why people reach wanted conclusions while they believe that they are objective.
- **How**:
    1. Directional goal → biased search of memory, biased choice of rules & of evidence standards.
    2. Unwelcome evidence → more scrutiny; welcome evidence → less.
    3. Constraint: the person must build a justification that seems reasonable → wanted conclusions are limited by available evidence.
    4. Accuracy goal → more effort & more appropriate strategies (only if such strategies are known).

```{attention} Q&A
:class: dropdown
*Can people believe anything they want?*

- No. Kunda's key constraint: the "illusion of objectivity".
- The conclusion must survive a justification that a neutral observer could accept.

*Is it irrational?*

- Not necessarily. Different priors or different trust in sources → a Bayesian reasoner also polarizes.
- Many standard designs confound political motivation w/ prior beliefs & prior information exposure → they cannot identify motivated reasoning causally {cite:p}`tappin2020thinking`.

*Motivated reasoning vs confirmation bias?*

- Motivated reasoning: driven by a *wanted* conclusion.
- [Confirmation bias](#confirmation-bias): favors the *current* hypothesis, even w/ no stake in it.

*Does an LLM have an analog?*

- A CoT can rationalize an answer that other prompt features drove → post-hoc justification, not the cause.
- → [Reasoning Model](../nlp/models.md#reasoning-model) (CoT faithfulness).
```

&nbsp;

## Deductive Reasoning
- **What**: Derive conclusions that must be true if the premises are true.

### Syllogistic Reasoning
- **What**: Draw or evaluate a conclusion from 2 quantified premises.
- **Why**: Smallest complete testbed for deduction.
    - Finite problem set + logic gives ground truth → measure exactly where people deviate.
- **How**:
    1. Each premise has 1 of 4 moods: All A are B (A), Some A are B (I), No A are B (E), Some A are not B (O).
    2. 4 figures = 4 arrangements of the 3 terms → 4 × 4 × 4 = 64 premise pairs.
    3. Task: produce a conclusion that relates the end terms, or say "nothing follows".

```{note} Example
:class: dropdown
| Premises | Typical answer | Valid? |
|:--|:--|:--|
| All A are B. All B are C. | All A are C. | ✅ (easy) |
| All B are A. All B are C. | All A are C. | ❌ Only "Some A are C" follows (w/ existential import). |
| Some A are B. Some B are C. | Some A are C. | ❌ Nothing follows. |

- **Figural effect**: premises A–B, B–C → people prefer conclusions "A–C"; premises B–A, C–B → "C–A".
- **Atmosphere-like errors**: a particular premise ("Some") → particular conclusion; a negative premise → negative conclusion.
```

```{attention} Q&A
:class: dropdown
*Which theory explains syllogistic reasoning?*

- None adequately: a meta-analysis of 12 theories over 6 data sets {cite:p}`khemlani2012theories`.
- 3 families: heuristic theories (intuitive answers), formal-rule theories ([Mental Logic](#mental-logic)), model-based theories ([Mental Models](#mental-models-theory)).

*What makes a syllogism hard?*

- #alternative models that the premises allow ⬆️ → difficulty ⬆️ (model theory).
- People often give a conclusion when none follows.

*How do LLMs compare?*

- They show human-like content effects on syllogisms → [Content Effects](#content-effects).
```

&nbsp;

#### Belief Bias
- **What**: Accept or reject a conclusion by its believability, not its validity. {cite:p}`evans1983on`
- **Why**: Shows that prior knowledge intrudes on deduction → reasoning is not purely formal.
- **How**: 2 × 2 design: validity (valid / invalid) × conclusion (believable / unbelievable) → measure acceptance rate.

```{note} Example
:class: dropdown
Illustrative items:
- Invalid & believable: "All flowers need water. Roses need water. ∴ Roses are flowers."
- Valid & unbelievable: "All mammals can walk. Whales are mammals. ∴ Whales can walk."

Acceptance rates pooled over the 3 experiments of Evans, Barston & Pollard (1983):

| | Believable | Unbelievable |
|:--|:--|:--|
| **Valid** | 89% | 56% |
| **Invalid** | 71% | 10% |

- Main effect of logic: valid > invalid.
- Main effect of belief: believable > unbelievable.
- Interaction: belief effect larger on invalid syllogisms.
```

```{attention} Q&A
:class: dropdown
*Why is the belief effect larger for invalid syllogisms?*

- Selective scrutiny: unbelievable conclusion → search for counterexamples → invalid ones get rejected.
- Believable conclusion → accept w/o search → invalid ones slip through.

*Is the interaction real?*

- Contested. ROC (signal detection) analyses argue belief shifts only the response criterion, not reasoning accuracy; the interaction is a measurement artifact {cite:p}`dube2010assessing`.
- Later ROC studies report belief effects on accuracy in some conditions → open debate.

*Why is it evidence for dual-process theory?*

- Time pressure → belief bias ⬆️ → belief = fast Type 1 signal; logic = slow Type 2 → [Dual-Process Theory](#dual-process-theory).
```

&nbsp;

### Wason Selection Task
- **What**: Choose which of 4 cards to turn over to test a rule "If $p$ then $q$". {cite:p}`wason1966reasoning`
- **Why**: Tests hypothesis testing in its simplest form.
    - Falsification logic: only the $p$ card & the $\neg q$ card can reveal a $p\wedge\neg q$ violation.
- **How**:
    1. Each card: a letter on one side, a number on the other.
    2. Rule: "If a card has a vowel on one side, then it has an even number on the other side."
    3. Visible faces: A ($p$), K ($\neg p$), 4 ($q$), 7 ($\neg q$).
    4. Correct choice: A & 7.

```{note} Example
:class: dropdown
Abstract task; combination data from Johnson-Laird & Wason (1970), as reported in {cite:p}`oaksford1994rational`:

| Choice | % of participants |
|:--|:--|
| $p$ & $q$ | 46% |
| $p$ only | 33% |
| $p$, $q$ & $\neg q$ | 7% |
| $p$ & $\neg q$ (correct) | 4% |

Single-card selection rates (meta-analysis, 34 tasks, 845 participants): $p$ 89% > $q$ 62% > $\neg q$ 25% > $\neg p$ 16%.
```

```{attention} Q&A
:class: dropdown
*Why do people pick $q$?*

- **Matching**: pick the cards named in the rule.
- **Verification**: look for a confirming $p\wedge q$ case.
- **Rational data selection**: under rarity, $q$ is informative → [Probabilistic Approach](#probabilistic-approach-to-reasoning).

*Why do people skip $\neg q$?*

- A violation needs $p$ behind $\neg q$; this is a counterexample search, which people rarely start.
- Under rarity, $\neg q$ is almost always backed by $\neg p$ → low expected information.

*Is it a deduction task?*

- Disputed. The rule is about 4 specific cards (deduction), but people may treat it as a general hypothesis (induction & experiment design).

*What changes performance?*

- Content, not logical form → [Content Effects](#content-effects).
```

&nbsp;

#### Content Effects
- **What**: Accuracy changes w/ the rule's content while its logical form stays the same. {cite:p}`griggs1982elusive`
- **Why**: A content-free logic engine predicts no change → content effects falsify purely formal accounts.
- **How**:
    1. Keep the form "If $p$ then $q$".
    2. Change the content: abstract (letters/numbers) → familiar rule (e.g., drinking age).
    3. Familiar deontic rules (permission, obligation) → correct $p$ & $\neg q$ choices ⬆️.

```{note} Example
:class: dropdown
Drinking-age problem (Griggs & Cox 1982):
- Rule: "If a person is drinking beer, then the person must be over 19 years of age."
- Cards: "drinking a beer", "drinking a coke", "22 years of age", "16 years of age".
- Correct: "drinking a beer" ($p$) & "16 years of age" ($\neg q$) → ≈ 3/4 of participants (abstract versions: typically < 10%).
```

```{attention} Q&A
:class: dropdown
*Is the effect due to familiarity?*

- Not fully. The title says "elusive": many realistic rules fail to help.
- The drinking-age rule helps ← direct experience w/ checking for violators.

*Why is the drinking-age task logically different?*

- Deontic rule: task = find **violators** of a regulation.
- Abstract rule: task = test whether a **descriptive** rule is true.
- → Comparing the 2 confounds content w/ task type.

*Which theory explains it?*

- Learned schemas → [Pragmatic Reasoning Schemas](#pragmatic-reasoning-schemas).
- Evolved cheater detection → [Social Contract Theory](#social-contract-theory).
- Information gain w/ different utilities → [Probabilistic Approach](#probabilistic-approach-to-reasoning).

*Do LLMs show content effects?*

- Yes, on natural-language inference, syllogism validity & the Wason task: more accurate when content supports the logic {cite:p}`lampinen2024language`.
- Difference: on the Wason task, large LMs do much better than humans & make a different error pattern.
- → Content effects can emerge from statistical learning on text; they need no special module.
```

&nbsp;

#### Pragmatic Reasoning Schemas
- **What**: Learned, goal-related rule clusters (e.g., permission, obligation) that people apply instead of formal logic. {cite:p}`cheng1985pragmatic`
- **Why**: Explain content effects w/o formal logic & w/o specific memories.
- **How** (permission schema):
    1. If the action is taken, the precondition must be satisfied.
    2. If the action is not taken, the precondition need not be satisfied.
    3. If the precondition is satisfied, the action may be taken.
    4. If the precondition is not satisfied, the action must not be taken.
    - Rules 1 & 4 → check "action" ($p$) & "no precondition" ($\neg q$) → correct choices.

```{attention} Q&A
:class: dropdown
*What is the critical evidence?*

- An abstract permission rule ("If one is to take action A, then one must first satisfy precondition P") → better performance than an arbitrary abstract rule.
- A rationale for an unfamiliar rule → performance ⬆️.

*How does it differ from social contract theory?*

- Schemas cover any permission/obligation, not only social exchange.
- Schemas are learned, not innate.
```

&nbsp;

#### Social Contract Theory
- **What**: An evolved, specialized mechanism for social exchange that searches for cheaters. {cite:p}`cosmides1989logic`
- **Why**: Cooperation for mutual benefit is stable only if cheaters are detected.
    - → Selection pressure for a dedicated cheater-detection algorithm.
- **How**:
    1. Frame the rule as a contract: "If you take benefit B, then you must pay cost C."
    2. Mechanism looks for "benefit taken" & "cost not paid".
    3. These cards are chosen whatever their logical role.

```{note} Example
:class: dropdown
Unfamiliar contract: "If a man eats cassava root, then he must have a tattoo on his face."
- Story: cassava root = valued benefit; face tattoo = married man (the cost/requirement).
- Standard contract → people choose "eats cassava" ($p$) & "no tattoo" ($\neg q$) → logically correct.
- **Switched** contract: "If a man has a tattoo, then he eats cassava root."
    - People still choose "benefit taken" & "cost not paid" → now $\neg p$ & $q$ → logically wrong, but cheater-detecting.
```

```{attention} Q&A
:class: dropdown
*Why is the switched contract decisive?*

- Logic & familiarity predict $p$ & $\neg q$.
- Cheater detection predicts benefit/cost cards, which are now $\neg p$ & $q$.
- People follow cheater detection.

*What are the objections?*

- Non-exchange permissions also help → [Pragmatic Reasoning Schemas](#pragmatic-reasoning-schemas).
- The evolutionary module claim is hard to test independently → [Modularity of Mind](foundations.md#modularity-of-mind).
- Perspective & utility can explain the choices w/o a module.
```

&nbsp;

### Mental Models Theory
- **What**: Reason by building & inspecting models of the possibilities that the premises allow. {cite:p}`johnsonlaird1983mental`
- **Why**: Explain deduction w/o formal rules: semantic, not syntactic.
    - Predicts difficulty, typical errors, & content effects from 1 principle.
- **How**:
    1. Build an initial model of the premises; represent only what is true (**principle of truth**).
    2. Read a conclusion off the model.
    3. Search for a counterexample model; none found → accept the conclusion as valid.

```{note} Example
:class: dropdown
Illusory inference {cite:p}`johnsonlaird1999illusory`:
- "If there is a king in the hand then there is an ace in the hand, or else if there isn't a king in the hand then there is an ace in the hand. There is a king in the hand. What follows?"
- All participants in Experiment 1 concluded: "There is an ace."
- Invalid. "Or else" → exactly 1 conditional is false. With a king, the false one must be the first → king & ¬ace.
- Cause: models represent the true cases of each conditional, not the false cases.
```

```{attention} Q&A
:class: dropdown
*What does the theory predict?*

- More models needed → slower & more errors.
- Errors = conclusions true in some models but not all.
- Illusory inferences ← principle of truth.

*How does it relate to model checking & theorem proving?*

- Mental models ≈ semantic method: enumerate satisfying cases (partially).
- [Mental Logic](#mental-logic) ≈ syntactic method: proof search w/ rules.

*Main weakness?*

- "Search for counterexamples" is often absent in practice.
- Flexible: the number & type of models can be fitted post hoc.
```

&nbsp;

### Mental Logic
- **What**: Reason by applying a mental set of natural-deduction inference rules. {cite:p}`rips1994psychology`
- **Why**: Explain deduction as proof: errors & difficulty ← #steps & rule availability.
- **How** (PSYCOP):
    1. Hold premises & goal in WM.
    2. Forward rules derive new sentences; backward rules set subgoals.
    3. Use suppositions for conditional & indirect proofs.
    4. Difficulty ⬆️ w/ #steps & w/ rules that are rarely available.

```{attention} Q&A
:class: dropdown
*Why is modus ponens easier than modus tollens?*

- MP ($p\to q$, $p$ ∴ $q$) = 1 direct rule.
- MT ($p\to q$, $\neg q$ ∴ $\neg p$) has no direct rule → indirect proof: suppose $p$ → $q$ → contradiction → $\neg p$.
- → More steps → endorsement MP ≫ MT.

*What is the main problem?*

- Pure syntax → no content effects predicted → needs an extra pragmatic layer.

*How does it relate to AI?*

- PSYCOP ≈ a natural-deduction prover w/ forward & backward chaining (like rule-based systems).
```

&nbsp;

### Probabilistic Approach to Reasoning
- **What**: Treat everyday reasoning as probabilistic inference under uncertainty, not as deductive logic. {cite:p}`oaksford1994rational`
- **Why**: Judged by logic, most people fail the selection task → irrational?
    - [Rational analysis](foundations.md#rational-analysis): ask which norm fits the real task & environment.
    - Everyday rules have exceptions → probability is the right norm.
- **How** (optimal data selection):
    1. 2 hypotheses: dependence $M_D$ ($p$ always w/ $q$) vs independence $M_I$.
    2. **Rarity**: $p$ & $q$ are rare properties.
    3. For each card: expected information gain about $M_D$ vs $M_I$.
    4. Choose the cards w/ the highest gain → prediction $p>q>\neg q>\neg p$ = observed order.

```{note} Math
:class: dropdown
Notations:
- Params:
    - $a$: $P(p)$, same in both models.
    - $b$: $P(q\mid\neg p)$, same in both models.
- Misc:
    - $M_D$: Dependence model: $P(q\mid p)=1$.
    - $M_I$: Independence model: $P(q\mid p)=P(q\mid\neg p)=b$.
    - $D$: Hidden face of a turned card.

Model:

| | $q$ | $\neg q$ |
|:--|:--|:--|
| $M_D$: $p$ | $a$ | $0$ |
| $M_D$: $\neg p$ | $(1-a)b$ | $(1-a)(1-b)$ |
| $M_I$: $p$ | $ab$ | $a(1-b)$ |
| $M_I$: $\neg p$ | $(1-a)b$ | $(1-a)(1-b)$ |

Objective (per card):

$$
\mathbb{E}[I_g]=H(M)-\mathbb{E}_{D}\big[H(M\mid D)\big]
$$

- $H(M)$: Entropy of the prior over $\{M_D,M_I\}$.
- $\mathbb{E}[I_g]$ = mutual information between hypothesis & hidden face → [Mutual Information](../math/info.md#mutual-information).
- $\neg p$ card: $P(q\mid\neg p)=b$ under both models → gain $=0$.
```

````{important} Code
:class: dropdown
```python
import numpy as np

class OptimalDataSelection:
    def __init__(self, a, b, prior_md=0.5):
        self.a, self.b, self.prior = a, b, prior_md  ## a=P(p), b=P(q|not-p)

    @staticmethod
    def H(p):
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))

    def __call__(self, card):
        a, b, pri = self.a, self.b, self.prior
        ## P(hidden face is positive | visible face, model) as (M_D, M_I)
        lik = {"p":     (1.0, b),                    ## hidden face: q?
               "not-p": (b, b),                      ## hidden face: q? same under both -> no info
               "q":     (a / (a + (1 - a) * b), a),  ## hidden face: p?
               "not-q": (0.0, a)}[card]              ## hidden face: p? M_D forbids p & not-q
        post_h = 0.0
        for hidden in (1, 0):
            l_md = lik[0] if hidden else 1 - lik[0]
            l_mi = lik[1] if hidden else 1 - lik[1]
            pz = pri * l_md + (1 - pri) * l_mi       ## predictive prob. of this hidden face
            if pz > 0:
                post_h += pz * self.H(pri * l_md / pz)
        return self.H(pri) - post_h                  ## expected information gain (bits)

## Example: rarity, P(p)=P(q|not-p)=0.1
ods = OptimalDataSelection(a=0.1, b=0.1)
print({c: round(float(ods(c)), 3) for c in ["p", "q", "not-q", "not-p"]})
## {'p': 0.758, 'q': 0.163, 'not-q': 0.052, 'not-p': 0.0}
```
````

```{attention} Q&A
:class: dropdown
*What happens w/o rarity?*

- $P(p)$ large → $\neg q$ becomes informative, can exceed $p$ → model predicts more logical choices.
- Rarity is an assumption about the environment: most properties are rare.

*What else belongs to this "new paradigm"?*

- $P(\text{if } p \text{ then } q)$ judged as $P(q\mid p)$, not as the material conditional $1-P(p\wedge\neg q)$.
- Evidence: the material-conditional reading is rejected; about half of participants use $P(q\mid p)$, most others use $P(p\wedge q)$ {cite:p}`evans2003conditionals`.

*What are the objections?*

- Rarity & priors can be tuned post hoc.
- People may not compute information gain; matching can mimic the order.

*How does it relate to ML?*

- = Bayesian experimental design / active learning: query the point w/ max expected information gain about the hypothesis.
```

&nbsp;

## Inductive & Causal Reasoning
- **What**: Draw probable conclusions that go beyond the premises.

### Category-Based Induction
- **What**: Project a new property from premise categories to a conclusion category. {cite:p}`osherson1990category`
    - E.g., "Robins have property X → All birds have property X."
- **Why**: Generalize new knowledge w/o direct observation of every case.
- **How** (similarity-coverage model):
    1. **Similarity**: how similar the premise categories are to the conclusion category.
    2. **Coverage**: how well the premise categories span the lowest category that includes premises & conclusion.
    3. Argument strength = weighted sum of both.

```{note} Math
:class: dropdown
Notations:
- IO:
    - $P_1,\ldots,P_r$: Premise categories.
    - $r$: #premise categories.
    - $\ell$: Premise idx.
    - $C$: Conclusion category.
- Hyperparams:
    - $\alpha\in(0,1)$: Weight on similarity vs coverage.
- Misc:
    - $\mathrm{sim}(\cdot,\cdot)$: Perceived similarity of 2 categories at the same level.
    - $K$: Lowest category that includes $P_1,\ldots,P_r$ & $C$.

Model:

$$
\text{strength}=\alpha\,\mathrm{SIM}(P_1,\ldots,P_r;C)+(1-\alpha)\,\mathrm{SIM}(P_1,\ldots,P_r;K)
$$

$$
\mathrm{SIM}(P_1,\ldots,P_r;G)=\frac{1}{|G|}\sum_{g\in G}\max_{\ell}\mathrm{sim}(P_\ell,g)
$$

- $G$: A category; sum over its members $g$ at the premises' level. For a same-level category $C$: $\mathrm{SIM}=\max_\ell\mathrm{sim}(P_\ell,C)$.
- General argument ($C$ includes the premises) → $K=C$ → both terms = coverage.
```

```{note} Example
:class: dropdown
Blank properties (e.g., "have sesamoid bones") → people use only category knowledge.

| Phenomenon | Stronger | Weaker |
|:--|:--|:--|
| Premise typicality | Robins → All birds | Penguins → All birds |
| Premise diversity | Hippos, hamsters → All mammals | Hippos, rhinos → All mammals |
| Premise monotonicity | Hawks, sparrows, eagles → All birds | Sparrows, eagles → All birds |
| Inclusion fallacy (❌normative) | Robins → Birds | Robins → Ostriches |
```

```{attention} Q&A
:class: dropdown
*Why does diversity help?*

- Diverse premises cover more of the category → higher coverage term.
- Normative intuition: diverse evidence rules out more alternative explanations.

*Why is the inclusion fallacy irrational?*

- Ostriches ⊂ birds → "all birds" implies "ostriches" → it cannot be more probable.
- Similarity: robin–bird high, robin–ostrich low → model predicts the error.

*Where does the model fail?*

- Property knowledge matters: "has a disease" spreads along food chains; "has a gene" along taxonomy.
- Bayesian models w/ different structured priors (tree, space, threshold, causal chain) per property type capture this {cite:p}`kemp2009structured`.

*How does it relate to ML?*

- Similarity term ≈ kernel/nearest-neighbor generalization.
- Different structures per property ≈ choosing the [inductive bias](../ml/misc.md#inductive-bias) by domain.
- → Concept-level Bayesian induction: [Bayesian Concept Learning](representation.md#bayesian-concept-learning).
```

&nbsp;

### Confirmation Bias
- **What**: Seek, interpret, or recall evidence in ways that favor the current hypothesis. {cite:p}`wason1960on`
- **Why**: Explains why wrong hypotheses persist after many "tests".
- **How**:
    1. Form a hypothesis early.
    2. Generate tests that the hypothesis predicts will succeed.
    3. Get "yes" → confidence ⬆️ → announce the hypothesis.

```{note} Example
:class: dropdown
2-4-6 task:
- Experimenter: "2-4-6 fits my rule. Find the rule. Propose triples; I say yes or no."
- True rule: any 3 ascending numbers.
- Typical hypothesis: "even numbers increasing by 2" → tests 8-10-12, 20-22-24 → all "yes".
- Wason (1960): of 29 participants, only 6 announced the correct rule w/o an earlier wrong announcement.
```

```{attention} Q&A
:class: dropdown
*Is it a bias or a strategy?*

- Often a reasonable strategy → [Positive Test Strategy](#positive-test-strategy).
- It fails in 2-4-6 because the hypothesis lies inside the true rule.

*How does it differ from motivated reasoning?*

- No stake needed: people favor a hypothesis only because it is theirs & current → [Motivated Reasoning](#motivated-reasoning).

*How do experts show it?*

- Familiar solution keeps attention on its own features → [Einstellung Effect](#einstellung-effect).
```

&nbsp;

#### Positive Test Strategy
- **What**: Test cases that the current hypothesis predicts to be positive. {cite:p}`klayman1987confirmation`
- **Why**: Separate the heuristic from the bias: a positive test can still falsify.
    - Hypothesis predicts "yes" → answer "no" → hypothesis refuted.
- **How**: Outcome depends on how hypothesis $H$ relates to true rule $T$.

```{dropdown} Table: When positive tests can falsify
| Relation of $H$ to $T$ | Positive test can falsify? | Negative test can falsify? |
|:--|:--|:--|
| $H\subset T$ (2-4-6 case) | ❌ | ✅ |
| $T\subset H$ | ✅ | ❌ |
| $H$ & $T$ overlap | ✅ | ✅ |
| $H$ & $T$ disjoint | ✅ | ✅ |

- $H$: Set of cases that the hypothesis calls positive.
- $T$: Set of cases that the true rule calls positive.
```

```{attention} Q&A
:class: dropdown
*When is the positive test strategy good?*

- When the target is rare (a minority of all cases) → positive tests are more likely to find disconfirmation.
- Most real hypotheses are about rare targets.

*What does this reframe?*

- "Confirmation bias" in 2-4-6 = a sound heuristic applied in the one structure ($H\subset T$) where it cannot fail informatively.
- Same idea as [optimal data selection](#probabilistic-approach-to-reasoning) under rarity.
```

&nbsp;

### Causal Induction
- **What**: Infer whether & how strongly one event causes another from observed co-occurrence.
- **Why**: Covariation is observable; causation is not (Hume).
    - → A rule must map contingency data to causal judgments.
- **How**:
    1. Tally a 2 × 2 table: cause present/absent × effect present/absent.
    2. Compute a strength index (ΔP, [causal power](#causal-power)).
    3. Or compare causal structures ([causal support](#causal-support)).

```{dropdown} Table: Contingency table
| | $e$ | $\neg e$ |
|:--|:--|:--|
| $c$ | $A$ | $B$ |
| $\neg c$ | $C$ | $D$ |

- $A,B,C,D$: Cell frequencies.
- $P(e\mid c)=A/(A+B)$.
- $P(e\mid\neg c)=C/(C+D)$.
```

```{attention} Q&A
:class: dropdown
*Why not use only cell $A$ (cause & effect together)?*

- Co-occurrence alone ignores the base rate of $e$ w/o $c$.
- E.g., effect occurs 80% w/ cause & 80% w/o cause → no evidence of causation.

*Strength or structure?*

- 2 separate questions: "How strong is the link?" vs "Is there a link at all?"
- ΔP & power answer the first; causal support answers the second.
```

&nbsp;

#### ΔP
- **What**: $\Delta P=P(e\mid c)-P(e\mid\neg c)$. {cite:p}`jenkins1965judgment`
- **Why**: Simplest normative index of contingency: compare effect rates w/ & w/o the cause.
- **How**: Estimate both conditional rates from the 2 × 2 table → subtract.

```{note} Math
:class: dropdown
Definition:

$$
\Delta P=\frac{A}{A+B}-\frac{C}{C+D}
$$

- $\Delta P>0$: generative; $\Delta P<0$: preventive; $\Delta P=0$: no contingency.
- Range: $[-1,1]$.
```

```{attention} Q&A
:class: dropdown
*Do people follow ΔP?*

- Jenkins & Ward (1965): judged control tracked the **number of successes**, not ΔP.
- Later work w/ clearer tasks finds strong sensitivity to ΔP, plus an outcome-density bias: same ΔP, more frequent $e$ → judged stronger.

*How does it relate to the Rescorla-Wagner model?*

- [Rescorla-Wagner](learning.md#rescorla-wagner-model) w/ the cue + an always-present context cue → asymptotic cue weight = ΔP.
- → Associative learning can compute a normative contingency.

*What is wrong w/ ΔP as causal strength?*

- It depends on the base rate: same cause, high $P(e\mid\neg c)$ → small ΔP ("ceiling") → [Causal Power](#causal-power).
```

&nbsp;

#### Causal Power
- **What**: Probability that $c$ produces $e$ when $c$ is present & acts alone. {cite:p}`cheng1997from`
- **Why**: ΔP is not a stable property of the cause: it shrinks when other causes already produce $e$.
    - People treat causes as having a fixed capacity → need an index invariant to the base rate.
- **How**:
    1. Assume alternative causes act independently of $c$.
    2. Assume $c$ & alternatives combine by noisy-OR (generative) or noisy-AND-NOT (preventive).
    3. Solve for the power of $c$ from the 2 observed conditional rates.

```{note} Math
:class: dropdown
Notations:
- Params:
    - $q_c$: Generative power of $c$.
    - $p_c$: Preventive power of $c$.

Generative:

$$
q_c=\frac{\Delta P}{1-P(e\mid\neg c)}
$$

Preventive:

$$
p_c=\frac{-\Delta P}{P(e\mid\neg c)}
$$

- $P(e\mid\neg c)=1$ → $q_c$ undefined: $c$ has no room to show an effect.
```

```{tip} Derivation
:class: dropdown
*Why divide by $1-P(e\mid\neg c)$?*

1. W/o $c$, alternative causes produce $e$ w/ probability $P(e\mid\neg c)$.
2. W/ $c$, $e$ occurs if alternatives produce it OR $c$ produces it (independent): $P(e\mid c)=P(e\mid\neg c)+q_c-P(e\mid\neg c)\,q_c$.
3. Rearrange: $P(e\mid c)-P(e\mid\neg c)=q_c\,(1-P(e\mid\neg c))$.
4. → $q_c=\Delta P/(1-P(e\mid\neg c))$: $c$ can show its power only on trials where alternatives did not already produce $e$.
```

````{important} Code
:class: dropdown
```python
import numpy as np

class CausalInduction:
    def __init__(self, n_ce, n_c, n_e0, n_0):
        ## n_ce: effect w/ cause, n_c: trials w/ cause, n_e0: effect w/o cause, n_0: trials w/o cause
        self.n = (n_ce, n_c, n_e0, n_0)
        self.p1 = n_ce / n_c   ## P(e|c)
        self.p0 = n_e0 / n_0   ## P(e|not c)

    def delta_p(self):
        return self.p1 - self.p0

    def power(self):
        ## noisy-OR: c acts only on trials where background did not already cause e
        return self.delta_p() / (1 - self.p0)

## Example: same ΔP, different base rate -> different power
for counts in [(16, 20, 12, 20), (4, 20, 0, 20)]:
    ci = CausalInduction(*counts)
    print(round(ci.delta_p(), 2), round(ci.power(), 2))
## 0.2 0.5
## 0.2 0.2
```
````

```{attention} Q&A
:class: dropdown
*Do people follow power or ΔP?*

- Debated. Associative theorists reported deviations from power.
- A reanalysis attributes these deviations (incl. outcome-density bias) to misread input & procedure artifacts, not to causal induction itself {cite:p}`buehner2003from`.

*What does the ceiling case predict?*

- $P(e\mid c)=P(e\mid\neg c)=1$ → ΔP $=0$ but power undefined → "cannot tell", not "no cause".
- E.g., a drug tested only on patients who all recover anyway says nothing about the drug.

*How do ΔP & power relate formally?*

- Both are maximum-likelihood estimates of the link strength $w_1$ in the graph background → $e$ ← $c$:
    - ΔP ← linear combination of causes.
    - Power ← noisy-OR combination.
- → [Causal Support](#causal-support).
```

&nbsp;

### Causal Bayes Nets in Cognition
- **What**: Causal Bayes nets as a model of human causal learning from observations & interventions, incl. in young children. {cite:p}`gopnik2004theory`
    - Evidence: behavior is consistent w/ the model; it does not identify the internal algorithm or representation.
    - Causal Bayes net = DAG + conditional probabilities, where arrows mean "intervening on parent changes child" → [Bayesian Networks](../math/prob/bayes.md#bayesian-networks).
- **Why**: Associative strength cannot separate "seeing" from "doing".
    - 1 causal map supports prediction, intervention & counterfactuals.
- **How**:
    1. Observed (in)dependencies → constrain the graph (e.g., $Z$ screens off $X$ from $Y$).
    2. Intervention on $X$ → cut arrows into $X$ → separate $X\to Y$ from $Y\to X$.
    3. Use the learned graph to predict the effect of new interventions.

```{note} Example
:class: dropdown
Blicket detector, backward blocking (3- & 4-year-olds; reported in Gopnik et al. 2004):
- Rule: "Blickets make the machine go."
- A & B together on the detector → it activates (2 times).
- **Backward blocking**: then A alone → it activates.
    - → B judged a blicket only 31% of the time.
- **Control**: then A alone → it does NOT activate.
    - → B judged a blicket 100% of the time.
- B was never tested alone → children used A-alone trials to judge B.
- Rescorla-Wagner cannot do this: B's weight changes only on trials where B is present → [Blocking](learning.md#blocking).
```

```{attention} Q&A
:class: dropdown
*Do adults separate seeing from doing?*

- Yes. Same observational learning phase → different predictions for "$X$ observed" vs "$X$ set by intervention" {cite:p}`waldmann2005seeing`.
- The intervention predictions differ from the observed frequencies → associative & plain probabilistic accounts fail.

*Where do people deviate from Bayes nets?*

- Structure learning from pure observation is weak; interventions help much more.
- People often violate the screening-off (Markov) property of their own stated graph.

*How does it relate to AI?*

- Pearl's ladder: association → intervention (do-operator) → counterfactual.
- Children seem to climb the 2nd rung early; correlational learning alone stays on the 1st.
```

&nbsp;

#### Causal Support
- **What**: Evidence that a causal link exists: log ratio of marginal likelihoods for the graph w/ vs w/o $c\to e$. {cite:p}`griffiths2005structure`
- **Why**: ΔP & power estimate **strength** given a fixed graph.
    - Many human judgments are about **structure** ("Is there a link?") → sample size matters.
- **How**:
    1. Graph 0: background → $e$ only. Graph 1: background → $e$ ← $c$, noisy-OR.
    2. Put uniform priors on the strengths $w_0, w_1$.
    3. Integrate the strengths out → marginal likelihood of each graph.
    4. Support = log ratio → Bayesian model comparison → [Bayes Factors](../math/prob/bayes.md#bayes-factors-model-averaging).

```{note} Math
:class: dropdown
Notations:
- Params:
    - $w_0$: Strength of the background cause.
    - $w_1$: Strength of candidate cause C.
- Misc:
    - $\mathcal{D}$: Contingency data.
    - $\mathcal{G}_0$: Graph w/o $c\to e$.
    - $\mathcal{G}_1$: Graph w/ $c\to e$.

Model (noisy-OR, $\mathcal{G}_1$):

$$
P(e\mid c;w_0,w_1)=1-(1-w_0)(1-w_1)^{c}
$$

- $c\in\{0,1\}$ in the exponent.

Objective:

$$
\text{support}=\log\frac{P(\mathcal{D}\mid\mathcal{G}_1)}{P(\mathcal{D}\mid\mathcal{G}_0)}
$$

- $P(\mathcal{D}\mid\mathcal{G}_1)=\int_0^1\!\!\int_0^1 P(\mathcal{D}\mid w_0,w_1,\mathcal{G}_1)\,dw_0\,dw_1$; $P(\mathcal{D}\mid\mathcal{G}_0)=\int_0^1 P(\mathcal{D}\mid w_0,\mathcal{G}_0)\,dw_0$.
```

````{important} Code
:class: dropdown
```python
import numpy as np
## Reuses CausalInduction from the Causal Power block above

def log_mean_exp(x):
    m = x.max()
    return m + np.log(np.mean(np.exp(x - m)))

class CausalSupport(CausalInduction):
    def __call__(self, grid=200):
        n_ce, n_c, n_e0, n_0 = self.n
        w = (np.arange(grid) + 0.5) / grid                  ## midpoint grid on (0,1): uniform prior
        ## G0: only background -> e, same P(e)=w0 w/ & w/o c
        ll0 = (n_ce + n_e0) * np.log(w) + (n_c - n_ce + n_0 - n_e0) * np.log(1 - w)
        ## G1: background -> e <- c, noisy-OR
        w0, w1 = np.meshgrid(w, w, indexing="ij")
        pc = 1 - (1 - w0) * (1 - w1)
        ll1 = (n_ce * np.log(pc) + (n_c - n_ce) * np.log(1 - pc)
               + n_e0 * np.log(w0) + (n_0 - n_e0) * np.log(1 - w0))
        ## marginal likelihood = prior mean of likelihood (strengths integrated out)
        return log_mean_exp(ll1.ravel()) - log_mean_exp(ll0)

## Example: same ΔP=0.25 & power=1, twice the data -> more support for a link
print(round(float(CausalSupport(8, 8, 6, 8)()), 2))     ## 1.17
print(round(float(CausalSupport(16, 16, 12, 16)()), 2)) ## 2.22
```
````

```{attention} Q&A
:class: dropdown
*What does causal support explain that ΔP & power miss?*

- Sample-size effects: same ΔP & power, more data → stronger judgments.
- Interaction of ΔP w/ the base rate $P(e\mid\neg c)$.
- Judgments from incomplete contingency tables & from event rates.
- It fits several existing data sets better than ΔP or power.

*What does it say about human causal judgment?*

- People often answer a structure question ("Is there a link?") even when asked about strength.
- → Ambiguous wording mixes the 2 questions.
```

&nbsp;

## Analogical Reasoning
- **What**: Infer facts about a target domain by mapping relational structure from a known source domain.

### Structure-Mapping Theory
- **What**: Analogy = mapping of relations, not object attributes, from base to target, w/ preference for connected systems of relations. {cite:p}`gentner1983structure`
- **Why**: Separate analogy from mere surface similarity.
    - Predict which inferences people carry from base to target.
- **How**:
    1. Align objects 1-to-1; matched relations → their arguments also match (parallel connectivity).
    2. Drop object attributes (e.g., sun is yellow, hot).
    3. Prefer relations governed by higher-order relations (**systematicity**), e.g., CAUSE(ATTRACTS(sun, planet), REVOLVES-AROUND(planet, sun)).
    4. **Candidate inferences**: copy unmatched base relations into the target.

```{note} Example
:class: dropdown
"The atom is like the solar system":
- Mapped: sun → nucleus, planet → electron; ATTRACTS, MORE-MASSIVE-THAN, REVOLVES-AROUND.
- Not mapped: "the sun is yellow" & "the sun is hot".
- Systematicity: the mapped relations form 1 causal system → the analogy feels strong.
```

```{dropdown} Table: Kinds of similarity
| Kind | Attribute overlap | Relational overlap | Example |
|:--|:--|:--|:--|
| Literal similarity | ✅ | ✅ | Milky Way ↔ Andromeda galaxy |
| Analogy | ❌ | ✅ | Atom ↔ solar system |
| Mere appearance | ✅ | ❌ | Round, yellow ball ↔ sun |
| Anomaly | ❌ | ❌ | Coffee ↔ solar system |
```

```{attention} Q&A
:class: dropdown
*Why relations, not attributes?*

- Inferences that matter (causes, functions) are relational.
- Analogy vs literal similarity = a continuum: same relations, decreasing attribute overlap.

*Is there a computational model?*

- Structure-Mapping Engine (SME): builds local matches → merges them into maximal consistent mappings → scores by systematicity {cite:p}`falkenhainer1989structure`.

*How does it relate to ML?*

- Analogy = graph alignment w/ relational constraints, not vector similarity of objects.
- Embedding arithmetic (king − man + woman) captures simple proportional analogies, not systems of higher-order relations.
- → [Analogy in Language Models](#analogy-in-language-models).
```

&nbsp;

### Analogical Transfer
- **What**: Use a solution from a source problem to solve a structurally similar target problem. {cite:p}`gick1980analogical`
- **Why**: Transfer is the practical payoff of analogy.
    - Yet spontaneous transfer is rare → the bottleneck is noticing, not mapping.
- **How**:
    1. Notice & retrieve a source (hard: retrieval relies on surface similarity).
    2. Map source to target (easier once noticed).
    3. Adapt the source solution.
    4. Abstract a schema → later transfer ⬆️.

```{note} Example
:class: dropdown
Duncker's radiation problem:
- A tumor needs destruction. A strong ray destroys the tumor & the healthy tissue on its path. A weak ray harms neither.
- Solution: many weak rays from different directions converge on the tumor.

Fortress story (source):
- A general must capture a fortress. Mined roads allow only small groups.
- He splits the army; the groups converge at once from many roads.

Gick & Holyoak (1980):
- Few participants solve the radiation problem alone.
- After the fortress story w/o a hint → transfer stays low.
- After the hint "the story may help" → most solve it.
- → Mapping works; spontaneous retrieval fails.
```

```{attention} Q&A
:class: dropdown
*How do you make transfer spontaneous?*

- Give 2 different source analogs & ask people to compare them → they induce a convergence schema → spontaneous transfer ⬆️ {cite:p}`gick1983schema`.
- 1 analog → the solution stays bound to its surface story.

*Why is retrieval surface-driven?*

- Memory is cued by shared objects & topics.
- Structural similarity is visible only after mapping, which requires retrieval first.

*How does it relate to transfer in learning?*

- Same "far transfer is rare" problem → [Transfer of Learning](learning.md#transfer-of-learning).
```

&nbsp;

### Analogy in Language Models
- **What**: Zero-shot analogical reasoning by LLMs on human analogy tasks. {cite:p}`webb2023emergent`
- **Why**: Analogy is a core marker of human fluid reasoning.
    - Test whether it emerges from next-token training w/o task-specific training.
- **How**:
    1. Give the same tasks to humans & a model: text-based matrix problems on the rule structure of Raven's matrices, letter-string & verbal analogies.
    2. Compare accuracy & error patterns.

```{attention} Q&A
:class: dropdown
*What was found?*

- GPT-3 (text-davinci-003) matched or exceeded humans in most settings; preliminary GPT-4 tests were better.

*Does this show human-like analogy?*

- Contested → [Counterfactual Analogy Tests](#counterfactual-analogy-tests).

*How does it relate to structure mapping?*

- No explicit relational alignment in the model.
- If it succeeds robustly, relational structure is encoded implicitly in its representations.
```

&nbsp;

#### Counterfactual Analogy Tests
- **What**: Test the same abstract analogy on variants unlikely in training data (e.g., a permuted alphabet). {cite:p}`lewis2024using`
- **Why**: Separate abstract reasoning from similarity to training material.
- **How**: Keep the abstract rule → change the surface domain → compare the drop in accuracy for humans vs models.

```{attention} Q&A
:class: dropdown
*What was found?*

- Humans stayed high on original & counterfactual problems.
- GPT models dropped sharply on the counterfactual set.

*What is the reply?*

- Models augmented w/ code writing & execution generalize to the counterfactual variants {cite:p}`webb2025evidence`.
- Reply's reading: the failure was in counting letter positions, not in analogy.

*Status?*

- Open. The debate is about what counts as "the same" reasoning when the model uses a tool.
```

&nbsp;

## Problem Solving
- **What**: Reach a goal when no known routine gives the path.

### Problem Space
- **What**: Problem = initial state + goal state + operators (+ path constraints); solving = search through the states. {cite:p}`newell1972human`
- **Why**: Makes problem solving precise, simulable & comparable across tasks.
    - Human solving = heuristic search under a limited WM.
- **How**:
    1. Encode the task → problem space (the representation).
    2. Apply operators; heuristics select which.
    3. Stop at a goal state.
    - Data: think-aloud protocols + computer simulation of the same steps.

```{note} Example
:class: dropdown
Tower of Hanoi, 3 disks:
- States: 3 pegs per disk → $3^3=27$ legal states.
- Operators: move the top disk to a peg w/o a smaller disk on top.
- Minimum solution: $2^3-1=7$ moves.
```

```{dropdown} Table: Weak methods (domain-general heuristics)
| Method | Rule | Fails when |
|:--|:--|:--|
| Generate-and-test | Propose a candidate → check it | Space is large |
| Hill climbing | Take the move that looks closest to the goal | Path must move away from the goal |
| Means-ends analysis | Reduce the largest difference; set subgoals | Differences interact |
| Working backward | Search from the goal to the start | Goal is vague or many goal states |
| Planning by abstraction | Solve a simplified problem → refine | Details break the abstract plan |
```

```{attention} Q&A
:class: dropdown
*Why does representation matter so much?*

- Isomorphs of the Tower of Hanoi (same state space, different cover story) differ up to 16× in solution time {cite:p}`kotovsky1985why`.
- Same search space ≠ same difficulty ← rule load on WM & how natural the moves are.

*Well-defined vs ill-defined problems?*

- Well-defined: start, goal & operators fully stated (puzzles, chess).
- Ill-defined: part of the work is to define them (design, writing).

*How does it relate to AI?*

- = State-space search (BFS, A*) & its symbolic roots → [Physical Symbol System Hypothesis](foundations.md#physical-symbol-system-hypothesis).
- Learned heuristics guiding search → [MCTS](../rl/model.md#mcts-with-uct), [AlphaZero](../rl/model.md#alphazero).
```

&nbsp;

### Means-Ends Analysis
- **What**: Select an operator that reduces the current difference between state & goal; if it cannot apply, make its preconditions a subgoal. {cite:p}`newell1959report`
- **Why**: Blind search explodes.
    - Differences give direction; subgoals handle operators that cannot apply yet.
- **How**:
    1. Compare current state & goal → find the most important difference.
    2. Look up an operator that reduces it (difference–operator table).
    3. Preconditions not met → subgoal: reach a state where they hold (recursion).
    4. Apply the operator → repeat.

```{note} Example
:class: dropdown
Newell & Simon's everyday example (paraphrased):
- Goal: take my son to nursery school. Difference: distance.
- Operator for distance: my car. Precondition fails: the car does not work.
- Subgoal: make the car work → difference: dead battery → operator: new battery → subgoal: get a battery from a repair shop → …
```

```{attention} Q&A
:class: dropdown
*What was GPS?*

- General Problem Solver: separated domain knowledge (operators, difference table) from a general strategy (means-ends analysis).
- 1 strategy, many domains: logic proofs, puzzles.

*When does it fail?*

- When the path must temporarily increase the difference.
- E.g., river-crossing puzzles (missionaries & cannibals): 1 crossing must carry people back to the start bank.

*How does it relate to classical AI planning?*

- Operators w/ preconditions & effects → STRIPS-style planning.
- Subgoaling on unmet preconditions → regression & hierarchical planning.
- Universal subgoaling on impasses → [Soar](foundations.md#soar).
```

&nbsp;

### Insight
- **What**: Sudden solution after an impasse, often w/ an "Aha!" feeling, where the solver cannot report the steps.
- **Why**: Some problems resist step-by-step search.
    - The initial representation excludes the solution → more search in it never helps.
- **How**:
    1. Explore w/ the initial representation.
    2. Impasse: no idea what to do next.
    3. Restructure the representation → [Representational Change Theory](#representational-change-theory).
    4. Solution appears suddenly & completes quickly.

```{note} Example
:class: dropdown
Nine-dot problem:
- 3 × 3 grid of dots. Connect all 9 w/ 4 straight lines, w/o lifting the pen.
- Solution: lines extend beyond the square formed by the dots.
- Self-imposed constraint "stay inside the square" blocks the solution.
```

```{attention} Q&A
:class: dropdown
*Is insight a special process?*

- Evidence for: "warmth" ratings (felt closeness to solution) rise gradually for algebra problems but stay flat until just before solution for insight problems {cite:p}`metcalfe1987intuition`.
- Evidence for: people predict their success on algebra problems, not on insight problems.
- Against ("business as usual"): insight = ordinary search + memory retrieval; the "Aha!" is a feeling, not a mechanism.
- Status: open; the warmth pattern does not appear in every task.

*How does it relate to metacognition?*

- The "Aha!" is a metacognitive signal; it can also accompany wrong solutions → [Metacognitive Monitoring & Control](execution.md#metacognitive-monitoring-control).
```

&nbsp;

#### Representational Change Theory
- **What**: An impasse breaks when the problem representation changes: elaboration, re-encoding, or constraint relaxation. {cite:p}`ohlsson1992information`
- **Why**: Explains both the impasse & the sudden solution.
    - Solver was competent all along → the representation, not the skill, blocked the solution.
- **How**:
    1. Past experience biases the initial representation → activates certain knowledge (operators, constraints, chunks).
    2. That problem space has no solution → impasse.
    3. Change the representation: add information (elaboration), reinterpret elements (re-encoding), drop a constraint (constraint relaxation).
    4. New knowledge activates → short solution → fast completion.

```{note} Example
:class: dropdown
Matchstick arithmetic: Roman numerals made of sticks; move 1 stick to make the equation true {cite:p}`knoblich1999constraint`.

| Type | Problem | Solution | Requirement |
|:--|:--|:--|:--|
| A | VI = VII + I | VII = VI + I | Relax value constraint |
| B | I = II + II | I = III − II | Relax value & operator constraints |
| C | III = III + III | III = III = III | Relax operator & tautology constraints |
| D | XI = III + III | VI = III + III | Decompose a tight chunk (X → V) |

- Difficulty order on first encounter: A < B < C; D > A.
- 2nd block: difficult types improve most → all near type A.
```

```{attention} Q&A
:class: dropdown
*Why are tight chunks hard?*

- "X" is perceived as 1 unit; its sticks are not separate elements → moving 1 stick is not in the initial space.
- Loose chunks (e.g., "VII" = V + I + I) decompose easily → [Chunking](memory.md#chunking).

*Why does constraint scope matter?*

- Wide constraints (keep operators; keep a non-tautological form) come from long arithmetic experience → harder to relax than narrow ones (values may change).
```

&nbsp;

### Functional Fixedness
- **What**: Failure to use an object in a new function because its usual function is fixed in mind. {cite:p}`duncker1945on`
- **Why**: Shows how prior knowledge of objects limits the problem space.
- **How**: Object seen in its usual role (e.g., a box as a container) → its other affordances (a platform) stay inactive.

```{note} Example
:class: dropdown
Candle problem:
- Materials: a candle, a box of tacks, matches.
- Task: attach the candle to the wall so that it does not drip on the table.
- Solution: empty the box → tack it to the wall → candle on the box.
- Box shown full of tacks → harder than box shown empty next to the tacks.
```

```{attention} Q&A
:class: dropdown
*Functional fixedness vs Einstellung?*

- Functional fixedness: fixation on an object's **function**.
- [Einstellung](#einstellung-effect): fixation on a **procedure**.
- Both: prior experience narrows the representation → [Representational Change Theory](#representational-change-theory).

*How to reduce it?*

- Present the object outside its usual role (empty box).
- Describe objects by form & material, not by use.
```

&nbsp;

### Einstellung Effect
- **What**: A familiar, successful procedure blocks the discovery of a simpler or better one (mental set). {cite:p}`luchins1942mechanization`
- **Why**: Shows the cost of experience: past success narrows search.
- **How**:
    1. Practice problems that only 1 procedure solves.
    2. Then critical problems that the old procedure & a shorter one both solve.
    3. Measure whether people keep the old procedure.

```{note} Example
:class: dropdown
Water-jar problems: jars A, B, C; measure a target amount.
- Practice: A = 21, B = 127, C = 3 → 100. Only B − A − 2C works.
- Critical: A = 15, B = 39, C = 3 → 18. B − A − 2C works, but A + C is shorter.
- Result: most practiced participants kept B − A − 2C; controls almost all used the short method.
- Extinction problem (only the short method works): many practiced participants failed.
```

```{attention} Q&A
:class: dropdown
*Are experts immune?*

- No. Expert chess players searched for a better move after they found a familiar one, but their eye movements stayed on the squares of the familiar solution {cite:p}`bilalic2008why`.
- → Mechanism: the first activated schema keeps directing attention.

*How does it relate to confirmation bias?*

- Same attention mechanism: the current idea selects what is inspected → [Confirmation Bias](#confirmation-bias).

*How does it relate to RL?*

- A learned policy exploits a known good action → stops exploring better ones → [Exploration & Exploitation](../rl/intro.md#exploration-exploitation).
```

&nbsp;

### Incubation
- **What**: Setting a problem aside → solution probability ⬆️ on return. {cite:p}`wallas1926art`
    - Wallas' stages: preparation → incubation → illumination → verification.
- **Why**: Creative reports describe solutions that appear after a break.
    - Test whether the break itself helps, & why.
- **How** (candidate mechanisms):
    1. Forgetting of a misleading approach → fixation fades.
    2. Unconscious work (e.g., spreading activation) on the problem.
    3. Fresh encoding on return or cues met during the break.

```{attention} Q&A
:class: dropdown
*Is the effect real?*

- Meta-analysis: positive incubation effect overall {cite:p}`sio2009does`.
- Divergent-thinking tasks gain more than linguistic or visual insight problems.
- Longer preparation → larger effect.
- High-demand filler tasks during the break → smaller effect.
- Linguistic insight problems: low-demand filler tasks beat pure rest.

*Which mechanism?*

- Unsettled. Different problem types may profit from different mechanisms (knowledge-based vs strategic).

*Practical advice?*

- Work on the problem long enough first; then take a break w/ a light, unrelated task.
```

&nbsp;

## Expertise

### Expertise
- **What**: Reliably superior domain performance from large, domain-specific knowledge, not from deeper general search. {cite:p}`degroot1965thought`
- **Why**: Explain what changes w/ years of experience.
    - Grandmasters do not search more moves or deeper than strong club players.
- **How**:
    1. Perceive the position → recognize familiar patterns.
    2. Patterns cue good candidate moves directly.
    3. Search only among these few good candidates.

```{note} Example
:class: dropdown
De Groot's chess studies:
- Think-aloud on a position: grandmasters & strong players search to similar depth & breadth; grandmasters consider better moves.
- Recall after a brief view (≤ 5 s) of a game position: grandmasters & masters replace about 23–24 of 25 pieces correctly.
```

```{attention} Q&A
:class: dropdown
*Is expertise the same in other domains?*

- Physics: experts sort problems by deep principle (e.g., conservation of energy); novices sort by surface objects (e.g., inclined plane) {cite:p}`chi1981categorization`.
- → Expert representation = problem categories keyed to solution methods.

*How do you become an expert?*

- Extended, structured practice w/ feedback → [Deliberate Practice](learning.md#deliberate-practice).

*How does it relate to AI?*

- Recognition → candidate moves → narrow search ≈ policy prior + value-guided search in [AlphaZero](../rl/model.md#alphazero).
- Novice ≈ wide, shallow search w/o good priors.
- → Expert intuition = fast, correct Type 1 → [Dual-Process Theory](#dual-process-theory).
```

&nbsp;

#### Chunking Theory
- **What**: Experts store many familiar piece configurations (chunks) in LTM, recognize them, & hold ~ the usual number of chunks in STM. {cite:p}`chase1973perception`
- **Why**: Explain the expert recall advantage w/o a larger STM.
- **How**:
    1. LTM pattern store → recognition of chunks on the board.
    2. STM holds a few chunk pointers → bigger chunks → more pieces recalled.
    3. Chunks also cue moves → link between perception & skill.
    - Chunk boundaries measured by pauses between piece placements: within-chunk pieces share defense, proximity, attack, color & type.

```{note} Example
:class: dropdown
Chase & Simon (1973): view a middle-game position for 5 s → reconstruct it.

| Player | Pieces correct, 1st trial |
|:--|:--|
| Master | ≈ 16 |
| Class A player | ≈ 8 |
| Beginner | ≈ 4 |

Same pieces placed randomly → no master advantage in this study.
```

```{attention} Q&A
:class: dropdown
*Do experts really lose all advantage on random positions?*

- No. A review of later studies: strong players keep a small but reliable advantage on random positions; the gap is much smaller than for game positions {cite:p}`gobet1996recall`.
- → Even random boards contain some familiar chunks.

*What is the main problem for the theory?*

- It assumes LTM encoding is too slow for a 5 s view & that recall lives in STM.
- Experts recall several boards & resist interference → [Template Theory](#template-theory).

*How does it relate to general chunking?*

- Same mechanism as in verbal STM → [Chunking](memory.md#chunking).
```

&nbsp;

#### Template Theory
- **What**: Frequent chunks grow into templates: a fixed core plus variable slots, stored in LTM & filled fast. {cite:p}`gobet1996templates`
- **Why**: Chunking theory underpredicts expert recall of several boards.
    - → Experts must encode into LTM retrieval structures within seconds.
- **How**:
    1. Recognize a familiar opening-type configuration → retrieve its template.
    2. Fill slots w/ the pieces that differ from the core.
    3. Template + slot values = rapid LTM encoding.

```{attention} Q&A
:class: dropdown
*What is the key evidence?*

- Players from class A to grandmaster recalled up to 5 boards shown 5 s each; recall % fell w/ more boards but stayed above chunking-theory predictions.
- 1 master gradually raised the number of boards reproduced at > 70% accuracy to 9 (up to 160 pieces).

*How does it relate to schemas?*

- Template ≈ schema w/ default core & open slots → [Schema](representation.md#schema).
```

&nbsp;
