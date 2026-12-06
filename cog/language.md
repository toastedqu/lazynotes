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
# Language & Interpretation
How the mind turns signals into meaning: words → sentences → discourse → speaker intent → other minds.
Language models live in `nlp/`. Surprisal as a quantity lives in [Information (Surprisal)](../math/info.md#information-surprisal).

&nbsp;

## Word Recognition

### Lexical Access
- **What**: Retrieval of a word's stored form, meaning & syntax from the mental lexicon, given a spoken or written input.
- **Why**: Comprehension needs each word's meaning within a fraction of a second, from a lexicon of tens of thousands of entries.
- **How**:
    1. Input activates many candidate entries in parallel.
    2. Candidates compete. Frequency & context bias the competition.
    3. Winner's meaning & syntax → sentence processing.

```{note} Example
:class: dropdown
**Lexical decision task**: a letter string appears → press "word" or "nonword" as fast as possible.
- DOCTOR → "word" (RT measured).
- DOCTAR → "nonword".
- RT differences across word types → what makes access fast or slow.

Other measures: naming latency, fixation duration in reading, eye movements to pictures while hearing speech.
```

```{attention} Q&A
:class: dropdown
*Serial search or parallel activation?*

- Parallel activation is the dominant view.
- Evidence: several candidates are active at once (cross-modal priming, competitor looks in eye tracking).
- Serial search models (frequency-ordered lexicon search) explain frequency effects, but not several candidates active at once.

*How does this relate to tokenization & embedding lookup?*

- [Tokenizer](../nlp/token.md) + embedding table = exact index lookup: no noise, no competition, no frequency effect on speed.
- Human lexical access = noisy, graded competition among partial matches.
- Closer ML analog: soft attention over a memory of word forms.
```

&nbsp;

#### Word Frequency Effect
- **What**: High-frequency words are recognized faster & more accurately than low-frequency words {cite:p}`howes1951visual`.
- **Why**: Frequency = prior probability of a word → a noisy recognizer should need less evidence for likely words.
- **How**: Frequency sets each entry's resting activation, threshold, or prior (model-dependent) → less input needed to win.

```{attention} Q&A
:class: dropdown
*Functional form?*

- Recognition threshold ≈ linear in log frequency.
- Howes & Solomon: visual duration threshold vs log word frequency, $r$ from $-.76$ to $-.83$.

*Is it really frequency?*

- Partly confounded. Age of acquisition, familiarity & contextual diversity correlate with frequency.
- Which variable drives the effect most → still debated.

*How does it relate to surprisal?*

- Frequency = context-free predictability = unigram surprisal.
- In reading, frequency & contextual predictability both affect fixation times. How much they overlap → debated.
```

&nbsp;

#### Semantic Priming
- **What**: Faster recognition of a word after a meaning-related word (DOCTOR → NURSE) {cite:p}`meyer1971facilitation`.
- **Why**: Shows that the lexicon is organized by meaning & that access spreads to related entries.
- **How**:
    1. Prime activates its entry → activation spreads to related entries ([spreading activation](representation.md#spreading-activation)).
    2. Target starts closer to threshold → faster recognition.
    3. Long prime-target intervals add strategic expectancy.

```{note} Example
:class: dropdown
Meyer & Schvaneveldt (1971): two letter strings appear; answer "yes" only if both are words.
- Associated pair: BREAD–BUTTER → faster "yes".
- Unassociated pair: NURSE–BUTTER → slower "yes".
```

```{attention} Q&A
:class: dropdown
*Automatic or strategic?*

- Both.
- Short stimulus onset asynchrony (SOA) → fast, automatic component.
- Long SOA or many related pairs in the list → slower expectancy & post-lexical checking add to the effect.

*Semantic priming vs behavioral priming?*

- Semantic priming: robust, often replicated.
- Behavioral/social priming (e.g., "elderly" words → slow walking): failed replications → do not conflate the two.

*Relation to memory priming?*

- Semantic priming = one case of [implicit memory priming](memory.md#priming), at the level of meaning.
```

&nbsp;

#### Lexical Ambiguity Resolution
- **What**: Selection of one meaning of an ambiguous word (BUG = insect / listening device) in context {cite:p}`swinney1979lexical`.
- **Why**: Many common words have several meanings → comprehension must select one fast.
- **How**:
    1. **Access**: all meanings activate briefly, even in a biasing context (exhaustive access).
    2. **Selection**: within a few hundred ms, the context-appropriate meaning stays. Other meanings decay or get suppressed.

```{note} Example
:class: dropdown
Cross-modal priming (Swinney 1979):
- Hear: "...he found several spiders, roaches, and other **bugs** in the corner of his room."
- At "bugs" offset, a visual lexical decision:
    - ANT (context meaning) → faster.
    - SPY (other meaning) → also faster.
    - SEW (unrelated) → baseline.
- About 3 syllables later: only ANT is faster.
```

```{attention} Q&A
:class: dropdown
*Does context never act early?*

- It can. Later eye-tracking work → meaning dominance & context strength interact.
- Strong context + dominant meaning → subordinate meaning may not show measurable activation ("reordered access").

*Why did exhaustive access matter for theory?*

- It suggested an encapsulated lexical stage that ignores context → evidence for [modularity](foundations.md#modularity-of-mind).

*How does it relate to contextual embeddings?*

- Analogy: static word embedding = blend of all senses; later transformer layers select the sense by context.
- Same two-step shape: activate all → select by context. Mechanisms differ.
```

&nbsp;

### Cohort Model
- **What**: Spoken word recognition as left-to-right elimination of candidates that mismatch the input so far {cite:p}`marslenwilson1978processing`.
- **Why**: Speech unfolds over time → the listener cannot wait for the word end. Recognition often occurs before word offset.
- **How**:
    1. First phonemes → activate all words with that onset (word-initial **cohort**).
    2. Each new phoneme → drop mismatching candidates. Context also drops candidates (1978 version).
    3. **Uniqueness point**: one candidate left → recognition, often before word offset.

```{note} Example
:class: dropdown
- /tr/ → trespass, tress, trek, trend, treasure, tram, trip, ...
- /trɛ/ → trespass, tress, trek, trend, treasure, ...
- /trɛs/ → trespass, tress, ...
- /trɛsp/ → trespass → recognized before the word ends.
```

```{attention} Q&A
:class: dropdown
*What breaks the original model?*

- Strict onset match: a misheard first phoneme removes the word for good. But listeners recover words from noisy onsets.
- Rhyme competitors also activate: hearing "beaker" → extra looks to a speaker, not only to a beetle {cite:p}`allopenna1998tracking`.
- → Revised cohort model with graded activation & continuous-mapping models ([TRACE](#trace)).

*Where does a cohort start in continuous speech?*

- Unknown: speech has no reliable pauses between words → segmentation problem.
- Cues: stress patterns, phonotactics, transitional probabilities ([statistical learning](learning.md#statistical-learning)), lexical competition.

*How does it relate to ML?*

- Prefix search over a lexicon trie; incremental beam search in streaming speech recognition.
```

&nbsp;

### Interactive Activation Model
- **What**: Connectionist network of feature, letter & word units w/ bottom-up excitation, within-level inhibition & word→letter feedback {cite:p}`mcclelland1981interactive`.
- **Why**: Explain context effects in letter perception, esp. the [word superiority effect](perception.md#word-superiority-effect) & the pseudoword advantage.
- **How**:
    1. Visual features excite consistent letters & inhibit inconsistent letters (per position).
    2. Letters excite consistent words & inhibit inconsistent words.
    3. Words inhibit each other → competition.
    4. Active words feed activation back to their own letters.
    5. Iterate until one word & its letters dominate.

```{attention} Q&A
:class: dropdown
*Why does a pseudoword (MAVE) also help letter perception?*

- No single word matches. Many neighbors (HAVE, GAVE, SAVE, MOVE) partially activate.
- Together they feed back to the shared letters ("gang effect") → letters in MAVE get extra support.

*Why does the model matter?*

- Early, influential [connectionist](foundations.md#connectionism) model: perception as parallel constraint satisfaction.
- Template for TRACE & for the interactive-vs-feedforward debate.

*Limits?*

- Hand-set weights; no learning.
- Fixed 4-letter words w/ position-specific slots → cannot explain transposed-letter effects (JUGDE primes JUDGE).

*How does it relate to ML?*

- Recurrent, iterative inference w/ lateral inhibition → settles to a stable state (like energy-based / Hopfield dynamics).
- Contrast: a feedforward CNN classifies a word in one pass, w/o top-down feedback.
```

&nbsp;

#### TRACE
- **What**: Interactive activation applied to speech: feature → phoneme → word units, copied at every time slice {cite:p}`mcclelland1986trace`.
- **Why**: Speech has no clear word boundaries, & each phoneme varies with its neighbors → recognition needs time-aligned parallel competition + lexical support.
- **How**:
    1. Copy every feature, phoneme & word detector at each time slice (the "trace").
    2. Bottom-up excitation. Overlapping word candidates inhibit each other → segmentation emerges from competition.
    3. Word units feed back to phoneme units → lexical knowledge shapes phoneme perception.

```{attention} Q&A
:class: dropdown
*What does it explain?*

- Lexical effects on phoneme identification: a sound between /g/ & /k/ is heard as /g/ in "_ift" & as /k/ in "_iss" (Ganong effect).
- Phonemic restoration: a phoneme replaced by a cough is still "heard".
- Cohort & rhyme competition over time.

*Is top-down feedback necessary?*

- Contested.
- Merge model: lexical & prelexical information combine at a decision stage w/o feedback → fits the same lexical effects {cite:p}`norris2000merging`.
- No decisive experiment yet.

*Cons?*

- Copying all units per time slice → huge, fixed-length network.

*How does it relate to ML?*

- Same detectors copied across time = weight sharing over time, like a 1D convolution.
- Plus recurrent lateral inhibition, which standard CNN/CTC speech models lack.
```

&nbsp;

## Sentence Processing

### Garden-Path Model
- **What**: Serial, syntax-first parsing: build one structure from structural preferences, then reanalyze on failure {cite:p}`frazier1978sausage,frazier1979on`.
- **Why**: Every word can be ambiguous & working memory is small → commit to one parse fast, w/o waiting for meaning.
- **How**:
    1. **Minimal Attachment**: choose the parse w/ the fewest phrase-structure nodes.
    2. **Late Closure**: attach a new word to the phrase currently being built.
    3. Meaning & context check the parse only after it is built.
    4. Conflict → reanalysis → extra reading time (the "garden path").

```{note} Example
:class: dropdown
- "The horse raced past the barn fell."
    - Minimal Attachment → "raced" = main verb.
    - "fell" breaks the parse → reanalyze "raced past the barn" as a reduced relative ("The horse [that was] raced past the barn fell").
- "Since Jay always jogs a mile seems like a short distance to him."
    - Late Closure → "a mile" = object of "jogs".
    - "seems" breaks the parse → "a mile" must start the main clause.
```

```{attention} Q&A
:class: dropdown
*Evidence?*

- Eye tracking: long fixations & regressions at the disambiguating word ("fell", "seems").

*Main challenge?*

- Lexical biases, plausibility & visual context act early → see [Constraint-Based Model](#constraint-based-model).

*Does surprisal explain garden-path cost?*

- Partly. The disambiguating word has high surprisal.
- But LM surprisal predicts garden-path effects much smaller than the observed ones {cite:p}`vanschijndel2021single`.
- → An extra reanalysis or repair cost seems necessary.
```

&nbsp;

### Constraint-Based Model
- **What**: Parallel, interactive parsing: alternative structures compete, weighted by probabilistic constraints {cite:p}`macdonald1994lexical`.
- **Why**: Lexical frequency, plausibility & context affect ambiguity resolution from the start → contradicts a syntax-first stage.
- **How**:
    1. Activate alternative structures in parallel, w/ graded strength.
    2. Weigh constraints: verb argument-structure frequency, animacy & plausibility, referential context, prosody.
    3. Alternatives compete. Garden path = strong early bias toward the wrong structure.

```{note} Example
:class: dropdown
Visual-world eye tracking {cite:p}`tanenhaus1995integration`. Instruction: "Put the apple on the towel in the box."
- 1-apple display (apple on towel, empty towel, box):
    - Listeners look at the empty towel → "on the towel" read as destination → garden path.
- 2-apple display (one apple on a towel, one on a napkin):
    - "on the towel" read as *which apple* → few looks to the empty towel.
- → Referential context changes the initial parse.
```

```{attention} Q&A
:class: dropdown
*Garden-path vs constraint-based: which won?*

- The field moved toward probabilistic, interactive accounts.
- Open questions now: how fast each constraint acts, & which costs remain after prediction.

*Why "lexical nature"?*

- Syntactic ambiguity ≈ lexical ambiguity: each verb stores frequencies of its argument structures.
- e.g., "examined" as past tense vs passive participle → its bias shapes the reduced-relative garden path.

*How does it relate to surprisal?*

- [Surprisal Theory](#surprisal-theory) = computational-level summary of parallel probabilistic parsing.

*How does it relate to ML?*

- Like beam search w/ soft scores: several hypotheses kept, ranked by probability.
```

&nbsp;

### Surprisal Theory
- **What**: Processing difficulty of a word ∝ its [surprisal](../math/info.md#information-surprisal) given the preceding context {cite:p}`hale2001probabilistic,levy2008expectation`.
- **Why**: One quantity for ambiguity & predictability effects, derived from rational probabilistic comprehension.
    - Difficulty = cost of updating beliefs about the sentence's structure & meaning.
- **How**:
    1. Comprehender keeps a probability distribution over interpretations of the prefix.
    2. New word → drop inconsistent interpretations → renormalize.
    3. Size of the update = surprisal → reading time.

```{note} Math
:class: dropdown
Notations:
- IO:
    - $w_t$: $t$-th word of the sentence.
    - $\text{RT}(w_t)$: Reading time on $w_t$ (incl. spillover to later words).
- Params:
    - $a$: Baseline time.
    - $b>0$: Time per bit.
- Misc:
    - $C$: Extra-sentential context.

Model:

$$
\text{RT}(w_t)\approx a+b\left[-\log_2 P(w_t\mid w_{1:t-1},C)\right]
$$

- Linear in surprisal = logarithmic in probability.
- Empirical form: logarithmic over at least 6 orders of magnitude of probability {cite:p}`smith2013effect`.
```

```{tip} Derivation
:class: dropdown
*Why is surprisal the size of the belief update?* (Levy 2008)

1. Let $T$ range over complete structures (tree + full string). Each $T$ fixes its word sequence.
2. Before $w_t$: belief $P(T\mid w_{1:t-1})$. Its total mass on structures consistent w/ $w_t$ = $P(w_t\mid w_{1:t-1})$.
3. After $w_t$: inconsistent $T$ → 0. Consistent $T$ → $P(T\mid w_{1:t})=P(T\mid w_{1:t-1})/P(w_t\mid w_{1:t-1})$.
4. KL from old to new belief:

    $$
    D_{KL}\left(P(T\mid w_{1:t})\,\|\,P(T\mid w_{1:t-1})\right)=\sum_{T}P(T\mid w_{1:t})\log_2\frac{1}{P(w_t\mid w_{1:t-1})}=-\log_2 P(w_t\mid w_{1:t-1})
    $$

5. → Surprisal = information gained about the structure → any parser that represents full structures pays this update.
```

```{note} Example
:class: dropdown
"The day was breezy so the boy went outside to fly a ___" (illustrative probabilities):
- "kite": $P=0.8$ → surprisal $=-\log_2 0.8\approx0.32$ bits → fast.
- "airplane": $P=0.05$ → surprisal $=-\log_2 0.05\approx4.32$ bits → slower.
```

```{attention} Q&A
:class: dropdown
*Why logarithmic?*

- Smith & Levy: if a word is processed in many small incremental steps (e.g., sub-word), summed per-step costs ≈ $-\log_2 P(\text{word})$ (up to scale).

*What does surprisal miss?*

- Memory costs for long dependencies → [Dependency Locality Theory](#dependency-locality-theory).
- Size of garden-path effects → see [Garden-Path Model](#garden-path-model).

*How does it relate to LMs?*

- Surprisal = per-token negative log-likelihood = LM training loss.
- Mean surprisal over a text (bits) = $\log_2$ [perplexity](../nlp/eval.md#perplexity).
- Theory needs a probability model → LMs supply it → see [Psychometric Predictive Power](#psychometric-predictive-power).
```

&nbsp;

#### Psychometric Predictive Power
- **What**: Gain in reading-time fit from adding an LM's surprisal to a baseline regression {cite:p}`goodkind2018predictive`.
- **Why**: Test which probability model best matches human expectations.
- **How**:
    1. Fit a baseline regression of reading times on word length, frequency, position, etc.
    2. Add LM surprisal of the current & previous words (spillover).
    3. Per-word log-likelihood gain ($\Delta$LogLik) = psychometric predictive power.

```{attention} Q&A
:class: dropdown
*Better LM → better fit?*

- Up to medium-sized models: yes. Goodkind & Bicknell: $\Delta$LogLik vs LM perplexity ≈ linear ($R^2=0.94$ across their n-gram & LSTM models).

*Does the fit keep improving with scale?*

- No. In the GPT-2, GPT-Neo & OPT families, larger models → lower perplexity but worse fit to reading times {cite:p}`oh2023why`.
- Cause (residual analysis): large LMs predict open-class words, esp. named entities, too well → underpredict human reading times there.

*What does it imply?*

- Human expectations ≈ a weaker, less knowledgeable predictor.
- Human-like prediction ≠ best prediction.
```

&nbsp;

### Prediction in Comprehension
- **What**: Pre-activation of upcoming words or referents before the input arrives {cite:p}`altmann1999incremental`.
- **Why**: Speeds processing of predictable input & helps with noisy input.
- **How**:
    1. Use verb meaning, world knowledge & context → narrow the likely continuations.
    2. Move attention & eyes to likely referents before they are named.

```{note} Example
:class: dropdown
Visual-world eye tracking (Altmann & Kamide 1999). Scene: a boy, a cake, a toy car, a ball, a train.
- "The boy will **eat** the cake." → eyes move to the cake before "cake" begins.
- "The boy will **move** the cake." → no early bias to the cake.
```

```{attention} Q&A
:class: dropdown
*Prediction or easy integration?*

- Surprisal effects alone cannot separate them: a predictable word can also be easier to integrate after it arrives.
- Anticipatory eye movements → direct evidence of prediction, at least of referents.

*Do readers predict specific word forms?*

- Claimed from an N400 effect on the article (a/an) before an expected noun ("a kite" vs "an airplane").
- 9-lab replication (N=334): noun effect replicated, article effect not {cite:p}`nieuwland2018large`.
- → Form-level pre-activation: weak or absent. Contested.

*Is prediction necessary for comprehension?*

- Debated. Unpredictable input is still understood → prediction may be opportunistic, not obligatory.

*Relation to predictive processing?*

- Brain-wide predictive coding theories → consciousness theories (AC notes).

*How does it relate to LMs?*

- Humans: prediction = a means to understand.
- LMs: next-token prediction = the training objective itself.
```

&nbsp;

### Dependency Locality Theory
- **What**: Sentence processing cost ∝ distance between dependent words, counted in intervening new discourse referents {cite:p}`gibson1998linguistic,gibson2000dependency`.
- **Why**: Some unambiguous sentences are hard (center embeddings, object relatives) → difficulty also comes from working-memory limits, not only from ambiguity or prediction.
- **How**:
    1. **Storage cost**: keep predicted, not-yet-found heads in memory.
    2. **Integration cost**: link a word to an earlier dependent. Cost ⬆️ w/ #new discourse referents (nouns, verbs) in between.
    3. Peak cost → slow reading & low acceptability.

```{note} Example
:class: dropdown
- Subject relative: "The reporter who **attacked** the senator admitted the error."
    - "attacked" links to "who" right away → low cost.
- Object relative: "The reporter who the senator **attacked** admitted the error."
    - "attacked" links back to "who" across a new referent ("the senator") → higher cost → slower reading at "attacked".
- Double center embedding: "The reporter who the senator who John met attacked disliked the editor."
    - Several open dependencies at once → near-unparseable.
```

```{attention} Q&A
:class: dropdown
*DLT vs surprisal?*

- Opposite predictions for long dependencies:
    - DLT: more material before the verb → more memory cost → slower.
    - Surprisal: more material → verb more predictable → faster ("anti-locality").
- Both are observed. Anti-locality is reported mainly in verb-final languages (e.g., German, Hindi).
- Lossy-context surprisal unifies them: memory noise degrades the context → surprisal rises w/ distance {cite:p}`futrell2020lossy`.

*Why count discourse referents?*

- Proxy for working-memory load: each new noun or verb needs new memory resources.
- → Predicts object relatives w/ pronoun subjects ("who you attacked") are easier.

*How does it relate to ML?*

- RNNs carry context through a state → distance costs.
- Transformers attend directly to any position in the window → no built-in locality cost.
```

&nbsp;

#### Dependency Length Minimization
- **What**: Tendency of languages to order words so syntactic dependencies stay short {cite:p}`futrell2015large`.
- **Why**: Long dependencies cost memory (DLT) → languages & speakers drift toward short ones.
- **How**: Compare the total dependency length of real sentences vs random reorderings of the same trees.

```{attention} Q&A
:class: dropdown
*Evidence?*

- Parsed corpora of 37 languages: real dependency lengths < random baselines in all 37.

*What does it explain?*

- Short-before-long order of phrases in head-initial languages (English); long-before-short in head-final languages (Japanese).
- Consistent head direction across phrase types.

*Is the cause comprehension?*

- Not proven. The pattern is correlational. Easier production can also favor short dependencies.
```

&nbsp;

### Cue-Based Retrieval
- **What**: Dependency resolution by content-addressable memory retrieval w/ decaying activation & cue interference {cite:p}`lewis2005activation`.
- **Why**: Sentence memory has no large buffer → explain locality & interference effects w/ general memory principles (ACT-R).
- **How**:
    1. Encode each word/phrase as a memory chunk w/ features.
    2. At a dependent (e.g., a verb), set retrieval cues (e.g., +subject, +singular).
    3. Retrieve the chunk w/ the highest activation = recency/decay + cue match.
    4. Distractors that match some cues → **similarity-based interference** → slower or wrong retrieval.

```{note} Example
:class: dropdown
Agreement attraction:
- "The key to the cabinets **are** on the table."
- Verb sets cues +subject & +plural.
- "cabinets" matches +plural → sometimes retrieved → the error feels acceptable & is read with less disruption.
```

```{attention} Q&A
:class: dropdown
*How does it relate to DLT?*

- Distance cost ≈ decay + more chances for interference.
- Extra prediction: interference can occur even at short distance, if a distractor matches the cues.

*How does it relate to general memory?*

- Built on [ACT-R](foundations.md#act-r) activation & retrieval; interference = [memory interference](memory.md#interference) applied to sentences.

*How does it relate to transformer attention?*

- Same idea: query (cues) · key (features) → retrieve value.
- Differences: human retrieval returns one item, decays, & has a small capacity. Attention returns a weighted blend over the full context.
```

&nbsp;

### Good-Enough Processing
- **What**: Comprehension that often builds shallow, incomplete, or wrong representations that are "good enough" for the task {cite:p}`ferreira2002good`.
- **Why**: Full syntactic analysis is costly. Heuristics (plausibility, typical word order) usually give the right meaning.
- **How**:
    1. Use fast heuristics (e.g., first noun = agent; most plausible event) along w/ the parse.
    2. Stop when the representation meets the task's need.
    3. Leave parts underspecified, or keep a misparse that is never fully repaired.

```{note} Example
:class: dropdown
- Lingering misparse: "While Anna dressed the baby played in the crib."
    - Question: "Did Anna dress the baby?" → many readers answer "yes" {cite:p}`christianson2001thematic`.
    - → The first (wrong) role assignment survives reanalysis.
- Moses illusion: "How many animals of each kind did Moses take on the ark?"
    - Many answer "two" & miss that it was Noah.
```

```{attention} Q&A
:class: dropdown
*Pros?*

- Fast. Accurate enough for most everyday communication.

*Cons?*

- Errors when the details matter (contracts, instructions, unusual events).

*How does it relate to rationality?*

- A case of [bounded rationality](foundations.md#bounded-rationality): stop at a satisficing representation.
- Heuristic vs analytic route ↔ [dual-process theory](reasoning.md#dual-process-theory).
```

&nbsp;

#### Noisy-Channel Processing
- **What**: Interpretation as Bayesian inference over the sentence the speaker intended, given a perceived string that may contain errors {cite:p}`gibson2013rational`.
- **Why**: Speech & text contain errors → the literal parse of an implausible string is often not what the speaker meant.
- **How**:
    1. Prior: plausibility of each candidate intended sentence.
    2. Likelihood: noise model (word insertions & deletions).
    3. Choose the candidate w/ the highest posterior → nonliteral readings for implausible strings that are close to plausible ones.

```{note} Math
:class: dropdown
Notations:
- IO:
    - $s_p$: Perceived sentence.
    - $s_i$: Candidate intended sentence.

Model:

$$
P(s_i\mid s_p)\propto P(s_i)\,P(s_p\mid s_i)
$$

- $P(s_i)$: Prior plausibility.
- $P(s_p\mid s_i)$: Noise model. Fewer edits → higher probability.
```

```{note} Example
:class: dropdown
"The mother gave the candle the daughter."
- Literal: the daughter is given to the candle.
- One edit away: "The mother gave the candle **to** the daughter." → most readers choose this.

Results (Gibson et al. 2013, Exp. 1):
- Plausible alternative needs more edits → 93.4% literal readings.
- Plausible alternative needs fewer edits → 56.1% literal readings.
- More errors in filler sentences (Exp. 2) → more nonliteral readings ← higher perceived noise rate.
```

```{attention} Q&A
:class: dropdown
*Good-enough vs noisy-channel?*

- Good-enough: shallow processing ← limited effort.
- Noisy-channel: nonliteral readings ← rational inference about errors.
- Same data ("wrong" readings), different explanations. They can co-exist.

*How does it relate to ML?*

- Same structure as the noisy-channel model in spelling correction & classical machine translation: prior × channel model.
```

&nbsp;

## Discourse

### Situation Model
- **What**: Mental model of the situation a text describes, not of the text itself {cite:p}`vandijk1983strategies,zwaan1998situation`.
- **Why**: Readers remember & reason about what a text is *about*, & combine it w/ world knowledge.
    - 3 levels: **surface code** (exact wording) → **textbase** (propositions) → **situation model** (people, objects, events).
- **How**: Track & update each event along 5 dimensions (event-indexing):
    - Time, space, causation, intentionality (goals), protagonist.
    - Break in a dimension (e.g., "An hour later...") → update → slower reading.

```{note} Example
:class: dropdown
{cite:t}`bransford1972sentence`:
- Study: "Three turtles rested **on** a floating log, and a fish swam beneath **them**."
- Test: "...a fish swam beneath **it**." → often falsely recognized ← in the situation, the fish is also under the log.
- Control: "Three turtles rested **beside** a floating log, and a fish swam beneath them." → "beneath it" not falsely recognized ← situation changes.
- → Memory stores the situation, not the sentence.
```

```{attention} Q&A
:class: dropdown
*Perceptual or amodal?*

- Embodied view: situation model = perceptual-motor simulation ([grounded cognition](representation.md#grounded-cognition)).
- Amodal view: network of propositions.
- Debated.

*How does it relate to schemas & mental models?*

- [Schemas](representation.md#schema) supply default content.
- [Mental models](reasoning.md#mental-models-theory) in reasoning = same idea applied to premises.

*Do LMs build situation models?*

- Open question: does a model track entities & states in its hidden states, or only surface statistics?
- Same test logic applies: paraphrase-invariant, situation-consistent answers vs text-matching answers.
```

&nbsp;

### Construction-Integration Model
- **What**: Two-phase comprehension: loose bottom-up construction of a proposition network, then integration by spreading activation {cite:p}`kintsch1988role`.
- **Why**: Context-sensitive rules are hard to specify in advance → overgenerate w/ weak context-free rules, then let context prune.
- **How**:
    1. **Construction**: parse the text into propositions; add associated knowledge, incl. irrelevant meanings.
    2. Link nodes: + for related or coherent, − for incompatible.
    3. **Integration**: spread activation over the links repeatedly & renormalize, until the activations stop changing.
    4. Low-activation nodes drop out. Strong nodes go to long-term memory.
    5. Carry the strongest propositions into the next sentence's cycle (working-memory limit).

````{important} Code
:class: dropdown
```python
import numpy as np

class ConstructionIntegration:
    def __init__(self, W, tol=1e-3, max_iter=100):
        self.W = np.asarray(W, float)  ## [N, N] symmetric links: + support, - conflict
        self.tol, self.max_iter = tol, max_iter

    def __call__(self, a0):
        a = np.asarray(a0, float)
        for _ in range(self.max_iter):
            new = np.clip(self.W @ a, 0, None)  ## spread activation; negative -> 0
            new = new / new.sum()  ## renormalize: activations sum to 1
            if np.abs(new - a).mean() < self.tol:  ## stable: mean change < .001
                return new
            a = new
        return a

## Example: "The fisherman sat on the bank."
## nodes: SIT[FISHERMAN,BANK], BANK=river, BANK=money, FISH (associate of fisherman)
W = [[1,  1,  1, 1],
     [1,  1, -1, 1],  ## river sense conflicts w/ money sense, fits FISH
     [1, -1,  1, 0],
     [1,  1,  0, 1]]
ci = ConstructionIntegration(W)
print(np.round(ci(np.ones(4)), 2))  ## [0.33 0.33 0.   0.33] -> money sense pruned
```
````

```{attention} Q&A
:class: dropdown
*Why construct irrelevant meanings at all?*

- Matches exhaustive access in [lexical ambiguity resolution](#lexical-ambiguity-resolution): all senses first, context prunes later.

*How does it relate to the Interactive Activation Model?*

- Same constraint-satisfaction dynamics, at the level of propositions instead of letters & words.

*Limits?*

- Hand-coded propositions & link weights → many free choices per simulation.

*How does it relate to ML?*

- Overgenerate → rerank: generate many candidates cheaply, then select by a global consistency score.
```

&nbsp;

### Inference in Comprehension
- **What**: Addition of information that the text does not state, to connect or enrich it.
- **Why**: Texts are incomplete. Coherence needs the gaps filled.
- **How**:
    - **Bridging** (backward) inference: needed to link sentences → usually made during reading.
    - **Elaborative / predictive** (forward) inference: not needed for coherence → often not made, or made weakly.

```{note} Example
:class: dropdown
Bridging cost {cite:p}`haviland1974whats`:
- "We got some beer out of the trunk. **The beer was warm.**" → fast.
- "We checked the picnic supplies. **The beer was warm.**" → slower ← reader must infer that the supplies included beer.
```

```{attention} Q&A
:class: dropdown
*Which inferences are automatic?*

- Contested → [Minimalist Hypothesis](#minimalist-hypothesis) vs [Constructionist Theory](#constructionist-theory).

*How are inferences measured?*

- Reading time on a sentence that needs the inference.
- Naming or recognition speed of an inferred word right after the text (e.g., "dead" after reading about a fall).
```

&nbsp;

#### Minimalist Hypothesis
- **What**: W/o special reading goals, readers automatically encode only inferences needed for local coherence & inferences from easily available knowledge {cite:p}`mckoon1992inference`.
- **Why**: Inference is costly. Many experiments found weak evidence for automatic elaborative inference.
- **How**:
    - Local bridging + easily available knowledge → automatic.
    - All other inferences → only under strategic reading goals.

&nbsp;

#### Constructionist Theory
- **What**: Readers actively build a situation model in a **search after meaning**, generating inferences that explain why events happen {cite:p}`graesser1994constructing`.
- **Why**: Minimalism underestimates the inferences that readers make for global coherence & explanation.
- **How**: 3 assumptions:
    1. **Reader goal**: make inferences that serve the reader's goals.
    2. **Coherence**: keep local & global coherence.
    3. **Explanation**: explain why actions & events occur.
    - → Online: causal antecedents, superordinate goals, character emotions.
    - → Not online (usually): predicted consequences, instruments.

```{attention} Q&A
:class: dropdown
*Minimalist vs constructionist: who is right?*

- Both agree: local bridging inferences are made online.
- They disagree about global & explanatory inferences.
- Reading goals, reader knowledge & text type shift the balance → the answer depends on conditions.
```

&nbsp;

## Pragmatics

### Speech Act Theory
- **What**: Utterances as actions: saying something = doing something (promising, requesting, warning) {cite:p}`austin1962how`.
- **Why**: Many utterances are neither true nor false ("I promise to come", "I name this ship...") → meaning includes the act performed.
- **How**: 3 acts in one utterance:
    - **Locutionary**: say words w/ a meaning.
    - **Illocutionary**: the act done *in* saying (request, promise, warning).
    - **Perlocutionary**: the effect *by* saying (persuade, frighten).
    - Performatives need **felicity conditions**. Two failure types:
        - **Misfire**: wrong procedure, person, or setting, or a flawed execution → act does not occur (e.g., a guest "names" the ship).
        - **Abuse**: insincere intent or no follow-through → act occurs but is hollow (e.g., a promise w/o intent to keep it).

```{note} Example
:class: dropdown
"Can you pass the salt?"
- Literal: yes/no question about ability.
- Illocution: request → **indirect speech act**.
- Answer "Yes" w/o passing the salt → literal reading, pragmatic failure.
```

```{attention} Q&A
:class: dropdown
*How do hearers get the indirect act?*

- Gricean route: literal question is pointless here → infer a request.
- Conventional forms ("Can you...") may be understood directly, w/o computing the literal meaning first. Debated.

*How does it relate to ML?*

- Dialogue-act classification & instruction following = map utterance → illocution, not → literal content.
```

&nbsp;

### Cooperative Principle
- **What**: Assumption that each speaker contributes what the conversation requires, at its current stage & purpose {cite:p}`grice1975logic`.
- **Why**: Explain how speakers communicate more than they literally say.
- **How**: Hearer assumes 4 maxims hold:
    - **Quantity**: as informative as required, not more.
    - **Quality**: say only what you believe true & have evidence for.
    - **Relation**: be relevant.
    - **Manner**: be clear, brief, orderly, unambiguous.
    - Apparent violation + assumed cooperation → infer an extra meaning ([implicature](#implicature)).

```{attention} Q&A
:class: dropdown
*Rules or presumptions?*

- Presumptions about rational cooperative agents, not etiquette.
- Speakers can **violate** (mislead), **opt out**, or **flout** (violate openly → implicature).

*How does it relate to RSA?*

- [RSA](#rational-speech-act-model) formalizes Quantity (informativity) & Manner (utterance cost).

*How does it relate to LLM assistants?*

- Common assistant norms (helpful, honest, concise) map onto Quantity, Quality & Manner.
```

&nbsp;

#### Implicature
- **What**: Meaning a speaker conveys beyond the literal content, inferred via the cooperative principle.
- **Why**: Lets speakers be brief, polite, or indirect.
- **How**: Literal content + maxims + context → "speaker must mean $q$".
    - **Conversational**: from the maxims → cancellable ("some, in fact all"), calculable, non-detachable (survives paraphrase).
    - **Conventional**: from word meaning ("but" → contrast), not from the maxims.

```{note} Example
:class: dropdown
Grice's reference letter for a philosophy job:
- "Mr. X's command of English is excellent, and his attendance at tutorials has been regular."
- Flouts Quantity (says far too little for the purpose) → implicates: Mr. X is not a good philosopher.
```

```{attention} Q&A
:class: dropdown
*Implicature vs entailment?*

- Entailment cannot be cancelled w/o contradiction: "John killed him, but he didn't die" ❌.
- Implicature can: "Some students passed; in fact all did" ✅.

*Generalized vs particularized?*

- Generalized: arises by default in most contexts ("some" → not all).
- Particularized: needs a specific context (the reference letter).
```

&nbsp;

#### Scalar Implicature
- **What**: Inference from a weaker term on a scale to the negation of stronger terms ("some" → "not all") {cite:p}`horn1972on`.
- **Why**: Quantity: a knowledgeable, cooperative speaker would use the stronger term if it were true.
- **How**:
    1. Scales: ⟨some, most, all⟩, ⟨or, and⟩, ⟨warm, hot⟩, ⟨possible, certain⟩.
    2. Speaker uses the weaker term → hearer assumes the speaker knows → stronger term false.

```{note} Example
:class: dropdown
"Some elephants are mammals."
- Logical reading: true.
- Pragmatic reading ("some but not all"): false.

Bott & Noveck (2004):
- "False" (pragmatic) answers → slower than "true" (logical) answers.
- Short response deadline → more logical answers: 72% "true" (short) vs 56% (long) {cite:p}`bott2004some`.
```

```{attention} Q&A
:class: dropdown
*Default or context-driven?*

- Default view (neo-Gricean): computed automatically, cancelled if needed.
- Context view (relevance theory): computed only when relevant → costs time.
- Bott & Noveck support the cost view. Some later eye-tracking studies find fast enrichment → contested.

*Children?*

- Young children accept underinformative "some" statements more than adults do.
- Cause debated: pragmatic competence vs task demands vs not knowing the alternatives.

*How does RSA derive it?*

- Pragmatic listener: "If all were true, the speaker would have said 'all' → 'some' signals not all."
```

&nbsp;

### Relevance Theory
- **What**: Communication & cognition driven by relevance = cognitive effects per unit of processing effort {cite:p}`sperber1986relevance`.
- **Why**: Grice's maxims are many, vague & overlapping → one principle can do the work, also for non-literal speech.
- **How**:
    1. **Cognitive principle**: cognition tends toward maximal relevance.
    2. **Communicative principle**: each ostensive act conveys a presumption of its own optimal relevance.
    3. Hearer tests interpretations in order of accessibility → stops at the first one that meets the expected relevance.

```{attention} Q&A
:class: dropdown
*Relevance theory vs Grice?*

- One principle instead of four maxims.
- Pragmatics also enriches the explicit content (**explicature**): "It's raining" → raining *here, now*.
- No cooperation assumption needed: relevance applies to any ostensive act.

*Cons?*

- "Effects" & "effort" are hard to measure → hard to test quantitatively.
- [RSA](#rational-speech-act-model) makes a similar trade-off numeric: utility = informativity − cost.
```

&nbsp;

### Rational Speech Act Model
- **What**: Pragmatic interpretation as recursive Bayesian reasoning between a listener & a soft-max-informative speaker {cite:p}`frank2012predicting,goodman2016pragmatic`.
- **Why**: Turn Gricean reasoning into quantitative, testable predictions.
- **How**:
    1. **Literal listener** $L_0$: spread belief over states where the utterance is true, weighted by the prior.
    2. **Pragmatic speaker** $S_1$: choose an utterance ∝ exp(α · (informativity to $L_0$ − cost)).
    3. **Pragmatic listener** $L_1$: invert $S_1$ by [Bayes' rule](../math/prob/bayes.md#bayes-rule).

```{note} Math
:class: dropdown
Notations:
- IO:
    - $u$: Utterance.
    - $s$: World state / referent.
- Hyperparams:
    - $\alpha$: Speaker rationality.
- Misc:
    - $[\![u]\!](s)\in\{0,1\}$: Literal truth of $u$ in $s$.
    - $P(s)$: Prior over states (e.g., salience).
    - $C(u)$: Utterance cost.

Model:

$$
\begin{align*}
L_0(s\mid u)&\propto[\![u]\!](s)\,P(s)\\
S_1(u\mid s)&\propto\exp\left(\alpha\left[\log L_0(s\mid u)-C(u)\right]\right)\\
L_1(s\mid u)&\propto S_1(u\mid s)\,P(s)
\end{align*}
$$

- Frank & Goodman (2012) = special case $\alpha=1$, $C=0$, uniform $P$ → $S_1(u\mid s)\propto1/|\{s':[\![u]\!](s')=1\}|$ (prefer words true of few objects).
```

```{note} Example
:class: dropdown
Objects: blue square, blue circle, green square. Words: "blue", "green", "square", "circle". Uniform prior, $\alpha=1$, no cost.

- $L_0(\cdot\mid\text{"blue"})$ = (½, ½, 0).
- Speaker for blue square: "blue" or "square" → each leaves 2 candidates → $S_1$ = ½ each.
- Speaker for blue circle: "circle" picks it out uniquely → $S_1(\text{"circle"})$ = ⅔, $S_1(\text{"blue"})$ = ⅓.
- $L_1(\cdot\mid\text{"blue"})\propto$ (½, ⅓, 0) → (0.6, 0.4, 0).
- → "blue" implicates the blue *square*: a speaker who meant the circle would have said "circle".
```

````{important} Code
:class: dropdown
```python
import numpy as np

class RSA:
    def __init__(self, lexicon, prior, alpha=1.0, cost=None):
        self.lex = np.asarray(lexicon, float)  ## [U, S] literal truth table
        self.prior = np.asarray(prior, float)  ## [S]
        self.alpha = alpha
        self.cost = np.zeros(len(self.lex)) if cost is None else np.asarray(cost, float)

    @staticmethod
    def _norm(m, axis):
        return m / m.sum(axis=axis, keepdims=True)

    def L0(self):
        ## literal listener: truth x prior, normalized over states
        return self._norm(self.lex * self.prior, axis=1)  ## [U, S]

    def S1(self):
        ## speaker: soft-max of (informativity - cost), normalized over utterances
        with np.errstate(divide="ignore"):
            util = np.log(self.L0()) - self.cost[:, None]  ## false utterance -> -inf -> prob 0
        return self._norm(np.exp(self.alpha * util), axis=0)  ## [U, S]

    def L1(self):
        ## pragmatic listener: Bayes over the speaker model
        return self._norm(self.S1() * self.prior, axis=1)  ## [U, S]

## Example: states = [blue square, blue circle, green square]
## utterances = ["blue", "green", "square", "circle"]
lex = [[1, 1, 0],
       [0, 0, 1],
       [1, 0, 1],
       [0, 1, 0]]
rsa = RSA(lex, prior=np.ones(3) / 3)
print(np.round(rsa.L1()[0], 2))  ## [0.6 0.4 0. ] -> "blue" favors the blue square
```
````

```{attention} Q&A
:class: dropdown
*Evidence?*

- Frank & Goodman (2012): parameter-free fit to bets in reference games.
    - Speaker bets vs model: $r=0.98$.
    - Listener bets vs model w/ measured salience prior: $r=0.99$.

*What does $\alpha$ do?*

- $\alpha\to0$: speaker picks true utterances at random → no implicature.
- $\alpha\to\infty$: speaker always picks the most informative utterance → sharpest implicature.

*Why stop at $L_1$?*

- Deeper recursion ($S_2$, $L_2$, ...) is possible. Many datasets fit well w/ $L_1$.

*Limits?*

- Needs explicit sets of utterances & states → hard to scale to open language.
- Assumes listener & speaker share the lexicon & prior.

*Not to confuse with?*

- Representational similarity analysis (also "RSA") → representation geometry (math/geo notes).

*How does it relate to ML?*

- Pragmatic reranking in NLP: generate candidate captions/instructions → rescore by a listener model.
- Same recursion as level-k reasoning in game theory.
```

&nbsp;

### Common Ground
- **What**: Knowledge, beliefs & assumptions that interlocutors share & know that they share {cite:p}`clark1991grounding`.
- **Why**: Reference & implicature depend on what both partners know → common ground must be built & checked during conversation.
- **How**:
    1. **Grounding**: present → partner gives evidence of understanding (acknowledge, continue, repair) → mutual belief that it is understood well enough for current purposes (**grounding criterion**).
    2. **Least collaborative effort**: partners minimize *joint* effort, not each person's own effort.
    3. Sources: shared community, physical copresence, conversation history.
    4. The medium sets grounding costs: copresence, visibility, audibility, cotemporality, simultaneity, sequentiality, reviewability, revisability.

```{note} Example
:class: dropdown
Tangram matching task {cite:p}`clark1986referring`: a director describes abstract figures; a matcher behind a screen orders them; 6 rounds.
- Round 1: "looks like a person who's ice skating, except they're sticking two arms out in front."
- Later round: "the ice skater."
- Descriptions shrink & turns per figure drop as common ground grows.
```

```{attention} Q&A
:class: dropdown
*Do listeners use common ground from the start?*

- Debated. Some eye-tracking studies show early looks to objects only the listener can see (egocentric) → later correction.
- Others show early use of common ground when it is clear & cheap to use.

*How does it relate to Theory of Mind?*

- Common ground needs a model of what the partner knows → [Theory of Mind](#theory-of-mind) applied to conversation.

*How does it relate to dialogue systems?*

- Grounding needs explicit acts: acknowledge, ask for clarification, repair.
- A system that never asks & always answers skips the grounding step.
```

&nbsp;

## Interpreting Minds

### Theory of Mind
- **What**: Attribution of mental states (beliefs, desires, intentions, knowledge) to self & others, to explain & predict behavior {cite:p}`premack1978does`.
- **Why**: Behavior depends on what agents believe & want, not on the actual world state → prediction & communication need a model of minds.
- **How**: Infer hidden mental states from behavior & context → predict the next action or utterance. Accounts:
    - **Theory-theory**: a folk-psychological theory, revised by evidence ([theory-theory](representation.md#theory-theory)).
    - **Simulation theory**: run one's own mind offline w/ the other's inputs.
    - **Rational inference**: invert a model of rational action → [Bayesian Theory of Mind](#bayesian-theory-of-mind).

```{attention} Q&A
:class: dropdown
*Where does the term come from?*

- Premack & Woodruff: the chimpanzee Sarah chose photos that showed solutions to a human actor's problems → she seemed to attribute purposes.

*Do apes have it?*

- Partly. Great apes track others' goals & what others can see.
- False-belief understanding in apes → contested.

*ToM & autism?*

- Classic finding: many autistic children fail false-belief tasks → see [False-Belief Task](#false-belief-task).
- Later work: ToM difficulties are neither universal in autism nor unique to it.

*Do LLMs have ToM?*

- GPT-4 matched or beat human scores on false-belief, irony, hinting & strange-stories tests, but scored below humans on faux-pas tests {cite:p}`strachan2024testing`.
- Caveat: test success ≠ human-like mechanism. Contamination & shortcut risk → test w/ new & perturbed items.

*Relation to self-models?*

- ToM turned on oneself → metacognition; higher-order theories of consciousness build on this idea (AC notes).
```

&nbsp;

#### False-Belief Task
- **What**: Test whether a person predicts an agent's action from the agent's false belief rather than from reality {cite:p}`wimmer1983beliefs,baroncohen1985does`.
- **Why**: True-belief prediction can use reality. Only a false belief separates "what X thinks" from "what is true".
- **How**:
    1. Agent sees an object put at location A, then leaves.
    2. Object moves to location B while the agent is away.
    3. Ask: "Where will the agent look?" Correct = A.

```{note} Example
:class: dropdown
- **Maxi task** (Wimmer & Perner 1983): Maxi puts chocolate in the blue cupboard & leaves. Mother moves it to the green cupboard.
- **Sally-Anne task** (Baron-Cohen, Leslie & Frith 1985): Sally puts a marble in her basket & leaves. Anne moves it to her box.
    - Typically developing children (mean age ≈ 4.5): 85% correct.
    - Children w/ Down syndrome: 86% correct.
    - Autistic children: 20% correct, despite higher verbal mental age.
```

```{attention} Q&A
:class: dropdown
*When do children pass?*

- Meta-analysis of 178 studies: ≈50% correct at ≈44 months; below chance at 3, above chance by 4–5 years.
- Same developmental pattern across countries & task variants {cite:p}`wellman2001meta`.

*Competence or performance?*

- Explicit tasks need language, working memory & inhibition of one's own knowledge ([executive functions](execution.md#executive-functions)).
- → 3-year-old failures may reflect task demands → [implicit tasks](#implicit-false-belief-understanding).

*Do adults pass trivially?*

- No. Adults show egocentric bias ("curse of knowledge"): their own knowledge leaks into predictions of others.
```

&nbsp;

#### Implicit False-Belief Understanding
- **What**: Infant looking behavior consistent w/ tracking another agent's false belief, w/o verbal answers {cite:p}`onishi2005do`.
- **Why**: Explicit tasks may underestimate competence ← heavy language & executive demands.
- **How**: Violation-of-expectation:
    1. Agent sees a toy hidden in box A. Toy moves to box B while the agent cannot see.
    2. Agent searches in B (where the toy really is) → 15-month-olds look longer → "unexpected".
    3. → Infants expected a search based on the agent's false belief.

```{attention} Q&A
:class: dropdown
*Replicable?*

- Mixed. Systematic replications of several implicit paradigms failed or found only partial effects {cite:p}`kulke2018is`.
- Large multi-lab replications are in progress → status contested.

*How can infants pass & 3-year-olds fail?*

- Proposals:
    - Infants have belief tracking; explicit tasks add language & executive demands.
    - Two systems: fast, inflexible belief tracking vs slow, flexible explicit reasoning.
    - Infants use lower-level cues (e.g., agent's last seen location), not beliefs.
```

&nbsp;

### Intentional Stance
- **What**: Prediction of a system's behavior by treating it as a rational agent w/ beliefs & desires {cite:p}`dennett1987intentional`.
- **Why**: Mental-state talk works as a predictive strategy, independent of what the system is made of.
- **How**: Choose the cheapest stance that predicts well:
    1. **Physical stance**: physics & chemistry (a falling rock).
    2. **Design stance**: function (an alarm clock rings at the set time).
    3. **Intentional stance**: beliefs, desires & rationality (a chess program "wants" to take the queen).

```{attention} Q&A
:class: dropdown
*Are beliefs then real?*

- Dennett: beliefs are real patterns in behavior, visible from the intentional stance.
- Critics: this is instrumentalism; beliefs need inner representations to be real.

*How does it relate to Theory of Mind?*

- Intentional stance = philosophical framing.
- ToM & Bayesian ToM = cognitive mechanisms that implement it.

*Should we take the intentional stance toward LLMs?*

- It often predicts their behavior well.
- By Dennett's criterion, predictive success is what belief ascription means. Critics reject this for systems w/ different internals.
- Ascribing beliefs ≠ ascribing consciousness.
```

&nbsp;

### Bayesian Theory of Mind
- **What**: Mental-state inference as Bayesian inversion of a model of approximately rational planning {cite:p}`baker2009action`.
- **Why**: Turn ToM into quantitative predictions; explain graded judgments about goals from movement alone.
- **How**:
    1. Generative model: goals (+ beliefs) → approximately rational plan → actions.
    2. Observe actions → invert by [Bayes' rule](../math/prob/bayes.md#bayes-rule) → posterior over goals.
    3. Soft rationality: action probability ∝ exp(β · action value), as in [Boltzmann exploration](../rl/intro.md#boltzmann-exploration).

```{note} Math
:class: dropdown
Notations:
- IO:
    - $s_{1:T}$: Observed states (e.g., positions in a maze).
    - $a_{1:T}$: Observed actions.
    - $g$: Goal of the observed agent.
- Hyperparams:
    - $\beta$: Rationality (inverse temperature).
- Misc:
    - $Q_g(s,a)$: [Action value](../rl/intro.md#value-functions) of $a$ in $s$ under goal $g$.

Model:

$$
P(g\mid s_{1:T},a_{1:T})\propto P(g)\prod_{t=1}^{T}\pi(a_t\mid s_t,g),\qquad \pi(a\mid s,g)\propto\exp\left(\beta\,Q_g(s,a)\right)
$$
```

```{note} Example
:class: dropdown
2D maze w/ goals A, B, C. An agent moves toward A & B (both ahead), then turns toward B at a fork.
- Before the fork: posterior split between A & B.
- After the turn: posterior shifts sharply to B.
- Humans give graded goal ratings over time that follow such posteriors.
```

```{attention} Q&A
:class: dropdown
*What about beliefs?*

- The 2009 model inferred goals only; no belief state.
- Extension: joint inference of beliefs, desires & percepts via a [POMDP](../rl/intro.md#pomdp) agent model → close fit to human judgments {cite:p}`baker2017rational`.

*How does it relate to inverse RL?*

- Same idea: infer reward/goal from behavior under a (soft-)optimal agent assumption.

*Limits?*

- Assumes approximate rationality → misreads irrational, habitual, or norm-driven behavior.
- Expensive: one planning problem per hypothesis.
- People also use cheap cues (gaze, motion direction) → full inversion may be a computational-level ideal, not the process.
```

&nbsp;

## Language & Thought

### Linguistic Relativity
- **What**: Hypothesis that a language's structure influences its speakers' thought & perception {cite:p}`whorf1956language`.
- **Why**: Languages divide meaning differently (color, number, space, time, grammatical gender) → does thought follow?
- **How**: Compare speakers of languages that differ on one dimension, on a non-verbal task. Check whether the difference vanishes under verbal interference.
    - **Strong version** (linguistic determinism): language limits possible thought → rejected.
    - **Weak version**: language biases attention, memory & categorization → supported in some domains.

```{attention} Q&A
:class: dropdown
*Did Whorf's Hopi claim hold?*

- No. Whorf claimed Hopi has no words or grammar for time.
- Later fieldwork documented extensive Hopi time expressions → claim fails.

*Lasting change or online labeling?*

- Many effects disappear under verbal interference → language often acts online, via labeling during the task, not as a permanent change of perception.

*Which domains show effects?*

- Color: Russian *siniy*/*goluboy* boundary advantage, removed by verbal interference → see [color categorical perception](perception.md#color-categorical-perception).
- Number: clearest case of language as a tool → see [Number Words](#number-words).
- Spatial frames of reference & grammatical gender: effects reported, replications & interpretations debated.

*Are the color effects robust?*

- Partly. A later study of Russian speakers found a speed advantage at the *goluboy*/green boundary, but not at *siniy*/*goluboy* {cite:p}`martinovic2020russian`.
- The *siniy*/*goluboy* boundary also shifted w/ stimulus context → the "Russian blues" effect is fragile.
- Color naming also shows strong cross-language regularities → language adds a smaller, task-dependent effect.
```

&nbsp;

#### Number Words
- **What**: Effect of lacking exact number words on exact-quantity tasks {cite:p}`frank2008number`.
- **Why**: Tests whether counting words are needed for exact number concepts.
- **How**:
    1. Pirahã has no words for exact numbers.
    2. Tasks: match a line of objects w/ & w/o memory demands.

```{note} Example
:class: dropdown
Frank et al. (2008), Pirahã speakers:
- One-to-one match w/ objects visible: near-perfect (54 of 56 trials).
- Tasks that need memory of an exact quantity (e.g., objects hidden): inaccurate for larger sets.
```

```{attention} Q&A
:class: dropdown
*Conclusion?*

- Number words = **cognitive technology**.
- Not needed to perceive exact one-to-one equality.
- Needed to remember & transmit exact large quantities across time & people.

*How does it relate to core number cognition?*

- W/o number words: [approximate number system](representation.md#approximate-number-system) & small-set tracking remain.
- Exact matching of large sets still works when one-to-one correspondence is visible.
- Lost: storing & transmitting exact large cardinalities across time, space, or modality.

*Relation to ML?*

- Analogy: words as external, discrete memory for exact computation, like a scratchpad in chain-of-thought.
```

&nbsp;

## Acquisition

### Poverty of the Stimulus
- **What**: Argument that children's linguistic input is too sparse to learn grammar w/o innate, language-specific constraints {cite:p}`chomsky1980rules`.
- **Why**: Children converge on the same abstract rules from limited, noisy, mostly positive evidence.
- **How**:
    1. Children acquire rule R.
    2. Input does not contain the evidence that selects R over simpler alternatives.
    3. → An innate bias selects R (Universal Grammar).

```{note} Example
:class: dropdown
Auxiliary fronting:
- Declarative: "The man who is tall is happy."
- Correct question: "Is the man who is tall ___ happy?" (front the main-clause auxiliary → structure-dependent rule)
- Wrong question: "*Is the man who ___ tall is happy?" (front the first auxiliary → linear rule)
- Claim: children rarely hear questions that separate the two rules, yet adopt the structure-dependent rule.
```

```{attention} Q&A
:class: dropdown
*Is the input really that poor?*

- Pullum & Scholz: the relevant question types do appear in corpora, e.g., within the first 15 questions of the Wall Street Journal corpus {cite:p}`pullum2002empirical`.
- Counter: such examples are very rare in child-directed speech.
- → The empirical premise is contested.

*Innate & language-specific, or a general bias?*

- Alternative: domain-general [inductive biases](../ml/misc.md#inductive-bias), e.g., a simplicity prior that favors hierarchical grammars.
- The argument shows that *some* bias is needed, not that it is language-specific.

*What do LMs show?*

- LMs learn many syntactic generalizations from text alone.
- But they see orders of magnitude more words than a child → weak test of the argument.
- Hierarchical generalization from child-scale data → open question.
```

&nbsp;

### Usage-Based Acquisition
- **What**: Grammar learned from language use: children build constructions from heard utterances w/ general cognitive skills {cite:p}`tomasello2003constructing`.
- **Why**: Alternative to innate Universal Grammar; explains why early grammar is item-specific & gradual.
- **How**:
    1. **Intention reading**: joint attention & understanding communicative intent → map form ↔ function.
    2. **Pattern finding**: categorize & schematize across utterances ([statistical learning](learning.md#statistical-learning)).
    3. Item-based schemas ("Where's the X?", "I want X") → gradually more abstract constructions.

```{attention} Q&A
:class: dropdown
*Evidence?*

- Early verb use is verb-specific ("verb islands"): a construction used w/ one verb is not yet used w/ others.
- Young children rarely generalize a novel verb into a new sentence frame.

*Critiques?*

- Some studies report abstract syntactic knowledge near age 2 (e.g., preferential looking) → debated.
- Hard to explain constraints that seem to have no evidence in the input → see [Poverty of the Stimulus](#poverty-of-the-stimulus).

*How does it relate to LMs?*

- Closer to LM training: constructions emerge from usage statistics.
- Differences: children learn from far less data, w/ intention reading, joint attention & grounding in the world.
```

&nbsp;

### Critical Period Hypothesis
- **What**: Hypothesis that language acquisition succeeds fully only within a maturationally limited window (roughly until puberty) {cite:p}`lenneberg1967biological`.
- **Why**: Explain why late learners rarely reach native-like grammar & accent.
- **How**: Maturation (Lenneberg: brain lateralization, loss of plasticity) → learning ability declines after the window.

```{attention} Q&A
:class: dropdown
*Best modern evidence?*

- Online grammar quiz, 669,498 speakers + a model that separates age, age of first exposure & years of experience.
- Grammar-learning ability stays high until ≈17.4 years, then declines steadily {cite:p}`hartshorne2018critical`.
- → A critical period exists, but it ends later than often assumed.

*Critical or sensitive period?*

- Sharp end vs gradual decline → still debated.
- Different subsystems may have different windows (e.g., accent vs syntax).

*Confounds?*

- Age of exposure correlates w/ amount & quality of input, motivation & first-language entrenchment.

*First-language deprivation?*

- Rare cases of late first-language exposure (isolated children, deaf children w/o early sign input) → lasting grammar deficits.
- Few cases & many confounds → weak but consistent evidence.
```

&nbsp;
