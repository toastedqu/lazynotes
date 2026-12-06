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
# Memory
How the mind holds, encodes, retrieves, forgets & rebuilds information.
Semantic networks & schemas → [Representation](representation.md). Skill learning → [Learning](learning.md). Expert chunks → [Expertise](reasoning.md#expertise).

Notations:
- $t$: Retention interval (time since a study event).
- $R(t)$: Retention at interval $t$ (proportion recalled, or savings).

&nbsp;

## Memory Systems

### Modal Model
- **What**: Serial 3-store model: sensory register → short-term store (STM) → long-term store (LTM). {cite:p}`atkinson1968human`
- **Why**: Info lost in seconds vs info kept for years → stores w/ different capacity, duration & code.
- **How**:
    1. Sensory register: large capacity, very brief, raw input.
    2. Attention → selected items enter STM: few items, lost in seconds w/o rehearsal.
    3. **Control processes** (rehearsal, coding; chosen by the person) → transfer to LTM.
    4. Retrieval → LTM content copied back into STM for use.

```{attention} Q&A
:class: dropdown
*Evidence for separate STM & LTM?*

- Free-recall serial-position curve splits into 2 parts {cite:p}`glanzer1966two`:
    - 30 s of counting before recall → recency gone; primacy intact.
    - Slower presentation → early & middle positions ⬆️; recency unchanged.
    - → Recency ← STM output. Primacy ← extra rehearsal → LTM.
- Double dissociation in patients: amnesia (LTM ❌, span ✅) vs patient K.F. (span ❌, LTM learning ✅) → see [Working Memory Model](#working-memory-model).

*Cons?*

- K.F. breaks the serial route: if LTM entry needs STM, a broken STM must give a broken LTM. It does not.
- Rehearsal ≠ reliable LTM transfer: rote repetition adds little; type of processing matters → [Levels of Processing](#levels-of-processing).
- STM is not 1 store: verbal & visuospatial loads interfere little w/ each other.
- Recency survives a distractor after *every* item (long-term recency) → STM cannot be the cause → [Temporal Context Model](#temporal-context-model).

*How does this relate to a computer memory hierarchy?*

- Surface match: registers / cache / disk ↔ sensory / STM / LTM; capacity ⬆️ ↔ access speed ⬇️.
- Breaks: human LTM is content-addressable & reconstructive, not address-based & verbatim.
- STM content is largely *activated LTM*, not a separate copy → [Embedded-Processes Model](#embedded-processes-model).
```

&nbsp;

### Sensory Memory
- **What**: Brief, high-capacity, modality-specific store of raw sensory input.
- **Why**: Recognition & attention take time → keep the input briefly so attention can still select from it after the stimulus ends.
- **How**: Stimulus ends → trace persists → trace decays or a new stimulus overwrites it → only the attended part enters STM.

&nbsp;

#### Iconic Memory
- **What**: Visual sensory memory: most of a brief display, for <~1 s. {cite:p}`sperling1960information`
- **Why**: Whole report gives ~4 letters, but observers say they saw more → separate *available* info from *reportable* info.
- **How**: **Partial report**: after the display ends, a cue selects 1 row → accuracy on the cued row × #rows = estimate of available items.

````{note} Example
:class: dropdown
Display: 3×4 letter grid for 50 ms (illustrative letters).

```text
K Z R G
P N B T
M F S L
```

- Whole report ("report all"): ~4–5 of 12 letters.
- Partial report: high / middle / low tone right after offset → report that row only → ~3 of 4 letters → ~9 of 12 available.
- Delay the tone → advantage ⬇️ → ~gone by a 1 s delay.
````

```{attention} Q&A
:class: dropdown
*Why does whole report stop at ~4–5?*

- Report is slow → icon fades during report → output limited by STM, not by what was seen.

*What erases the icon?*

- Time.
- A new display right after offset (backward mask) → new input overwrites the old trace.

*Is it pre-categorical?*

- Mostly: location cues work; a category cue (letters vs digits) gives little or no advantage → icon holds physical features, not identities.
```

&nbsp;

#### Echoic Memory
- **What**: Auditory sensory memory: smaller advantage than iconic, but lasts seconds. {cite:p}`darwin1972auditory`
- **Why**: Sound unfolds in time → keep a few seconds of input to parse speech & sound.
- **How**: Auditory partial report: 3 spatial channels (left, right, both ears) → a visual cue selects 1 channel → compare w/ whole report.

```{attention} Q&A
:class: dropdown
*Evidence?*

- Partial report by location > whole report if the cue comes <4 s after the sounds.
- Advantage is small (<1 item) vs iconic.

*Iconic vs echoic?*

- Iconic: large, <~1 s.
- Echoic: small, up to a few seconds → fits audition's need for temporal integration.
```

&nbsp;

### Short-Term Memory Capacity
- **What**: Max #units held for immediate report: span ~7±2 items → pure capacity ~4 chunks. {cite:p}`miller1956magical`
- **Why**: Capacity bounds reasoning, comprehension & learning → a core parameter of the mind.
- **How**:
    - **Span**: present a list → recall in order → longest list recalled correctly.
    - **Pure capacity**: block rehearsal & chunking (fast or unattended input, articulatory suppression) → count independent chunks.

```{attention} Q&A
:class: dropdown
*Is it 7 or 4?*

- 7±2: span w/ rehearsal & grouping allowed → inflated by chunking & phonological rehearsal.
- Miller framed 7 loosely: the many "sevens" may be "a pernicious, Pythagorean coincidence".
- ~4 chunks (range 3–5): when chunking & rehearsal are blocked {cite:p}`cowan2001magical`.

*Items, bits, or chunks?*

- Chunks. Span is ~constant in chunks across digits, letters & words → bits per chunk vary widely.
- Absolute judgment of 1-D stimuli: ~2.6 bits → a [channel-capacity](../math/info.md#channel-capacity) limit. Span: a chunk limit. Miller separated the 2.

*Does word length matter?*

- Yes. Long words → span ⬇️ → [Phonological Loop](#phonological-loop).

*Is span a pure capacity measure?*

- No. Span = capacity + rehearsal + LTM knowledge (chunks) + output interference.
```

&nbsp;

### Chunking
- **What**: Recode several items into 1 unit via a pattern stored in LTM. {cite:p}`miller1956magical`
- **Why**: STM holds a fixed #chunks, not #items → bigger chunks → more info held.
- **How**:
    1. Detect a familiar pattern (LTM match).
    2. Replace the items w/ 1 pointer to the pattern.
    3. At recall, unpack the pointer.

```{note} Example
:class: dropdown
- F B I C I A U S A: 9 letters → over span.
- FBI · CIA · USA: 3 chunks → easy.
- Runner S.F. {cite:p}`ericsson1980acquisition`:
    - Digit span 7 → 79 after >230 h practice.
    - Recoded digit groups as running times (e.g., 3492 → 3 min 49.2 s, a near-record mile).
    - Rehearsal buffer still held only ~6 digits → gain ← LTM retrieval structures, not a bigger STM.
```

```{attention} Q&A
:class: dropdown
*Does chunking enlarge STM?*

- No. #chunks stays ~constant. Info per chunk ⬆️ ← LTM knowledge.

*Where does expertise come in?*

- Experts store large domain chunks → [Expertise](reasoning.md#expertise).

*Limiting case?*

- A chunk can be any known pattern (a familiar sentence) → "capacity in items" is meaningless w/o a defined unit.

*How does this relate to tokenization?*

- [BPE](../nlp/token.md#bpe) merges frequent sequences into 1 token → a fixed context budget holds more text.
- Same: frequency-driven recoding → shorter sequences.
- Different: human chunks carry meaning, are hierarchical & keep growing w/ expertise. BPE merges are frequency-only & fixed after training.
```

&nbsp;

### Working Memory Model
- **What**: Multi-component system: central executive + phonological loop + visuospatial sketchpad (+ episodic buffer). {cite:p}`baddeley1974working`
- **Why**: A unitary STM fails.
    - Patient K.F.: very poor verbal span, but normal long-term learning {cite:p}`shallice1970independent` → STM ≠ gateway to LTM.
    - A digit load during reasoning slows it but does not stop it → no single shared store.
- **How**:
    - **Central executive**: attention control; no storage.
    - **Phonological loop**: speech-based store + rehearsal.
    - **Visuospatial sketchpad**: visual & spatial store.
    - Subsystems run in parallel → verbal & visual loads interfere little.

```{attention} Q&A
:class: dropdown
*Key evidence?*

- Selective interference: verbal task + verbal load ⬇️; verbal task + spatial load ≈ no cost; & vice versa.
- Phonological similarity: similar-sounding letters (B G V T) recalled worse than distinct ones (F K Y W) → verbal STM uses a sound code.

*Cons?*

- Central executive risks a homunculus: it names control but does not explain it → [Executive Functions](execution.md#executive-functions).
- No account of binding across modalities or w/ LTM → [Episodic Buffer](#episodic-buffer).

*Separate stores or activated LTM?*

- See the comparison table in [Embedded-Processes Model](#embedded-processes-model).
```

&nbsp;

#### Phonological Loop
- **What**: Speech-based store refreshed by subvocal rehearsal. {cite:p}`baddeley1975word`
- **Why**: Verbal span depends on speech properties, not only on #items.
- **How**: Trace fades in ~2 s → subvocal rehearsal refreshes it → span ≈ #words you can say in ~2 s.

```{note} Example
:class: dropdown
- Short words: *wit, sum, harm, bond, yield*.
- Long words: *association, opportunity, representative, organization, university*.
- Same #items → span ⬇️ for long words.
- Words matched in syllables & phonemes but slower to say → still recalled worse → spoken duration matters.
```

```{attention} Q&A
:class: dropdown
*Articulatory suppression?*

- Say "the, the, the" during study → rehearsal blocked.
- Visual lists: word-length effect disappears ← visual words need rehearsal to enter the store.
- Auditory lists: effect stays ← speech enters the store directly.

*Is time-based decay the cause?*

- Contested. Decay + rehearsal fits the 2 s rule; interference & complexity accounts also fit many data.
```

&nbsp;

#### Episodic Buffer
- **What**: Limited-capacity store that binds info from the loop, sketchpad & LTM into multimodal episodes. {cite:p}`baddeley2000episodic`
- **Why**: The 3-part model cannot explain:
    - Sentence span ≫ word-list span → LTM structure must feed WM.
    - Recall of visual lists survives articulatory suppression → some non-phonological verbal storage.
    - Binding features into objects & events.
- **How**: Executive attends → integrate chunks from subsystems & LTM → hold a few multimodal chunks → conscious awareness reads them out.

```{attention} Q&A
:class: dropdown
*Pros?*

- Bridges WM & LTM.
- Explains chunk-based capacity limits.

*Cons?*

- Added post hoc → it can absorb many findings → weak predictions.

*Relation to other models?*

- Close to Cowan's ~4-chunk multimodal focus of attention → the 2 frameworks converge.

*What does this tell us about AC?*

- Baddeley links the buffer to conscious access → a limited-capacity, multimodal, globally available store → compare w/ workspace-style consciousness theories (AC notes).
```

&nbsp;

### Embedded-Processes Model
- **What**: WM = activated part of LTM, w/ a capacity-limited focus of attention inside it. {cite:p}`cowan1988evolving`
- **Why**: Parsimony: STM = a temporary state of LTM → separate buffers not needed.
- **How**: 3 nested levels:
    1. LTM: all stored knowledge.
    2. Activated LTM: recently used or primed content; no fixed capacity; fades w/ time & interference.
    3. Focus of attention: ~4 chunks {cite:p}`cowan2001magical`; directly accessible.

```{dropdown} Table: WM Model vs Embedded-Processes Model
| | Working Memory Model | Embedded-Processes Model |
|:--|:--|:--|
| Structure | Separate stores per code | States of LTM |
| Capacity limit | Component-specific limits; phonological loop: decay vs rehearsal (original account) | Focus of attention (~4 chunks) |
| Modality effects | Separate subsystems | Similar features interfere in activated LTM |
| Control | Central executive | Attention directs the focus |
```

```{attention} Q&A
:class: dropdown
*Key evidence?*

- Capacity ~4 chunks across verbal & visual tasks when rehearsal & chunking are blocked → 1 central limit.
- Modality-specific interference ← overlap of features in activated LTM; no separate stores needed.

*Variants?*

- Some models shrink the focus to 1 item inside a broader region of ~4 directly accessible items.

*How does this relate to a transformer's context & KV cache?*

- Context window / [KV Cache](../nlp/infer/cache.md#kv-cache) ↔ activated LTM: recent content, cheap to access.
- Attention weights ↔ focus: each query weights a few keys heavily.
- Weights ↔ LTM: knowledge stored in params.
- Breaks: the KV cache keeps exact past tokens up to the window limit, w/ no ~4-chunk cap. Every head & layer attends in parallel; the human focus is 1 serial bottleneck.
```

&nbsp;

### Working Memory Capacity
- **What**: Individual ability to keep info active while processing other info; measured by complex span. {cite:p}`daneman1980individual`
- **Why**: Simple span barely predicts reading comprehension. Storage *during* processing does.
- **How**: Reading span: read sentences aloud → keep each sentence's last word → recall the words in order → span = max #sentences.

```{note} Example
:class: dropdown
Set of 2 (illustrative):

- "The dog chased the cat around the garden."
- "The rain stopped just before noon."
- Recall: *garden, noon*.
```

```{attention} Q&A
:class: dropdown
*What does it predict?*

- Reading comprehension.
- Fluid intelligence (Gf): latent correlation median $r\approx.72$ → ~50% shared variance {cite:p}`kane2005working`.

*Why?*

- Executive-attention view: WMC = keep goals active & resist interference, not raw storage.

*WMC vs STM capacity?*

- STM span: storage only.
- Complex span: storage under concurrent processing → better predictor of Gf.

*Is WMC the same as intelligence?*

- No. ~50% shared variance → related but distinct.
```

&nbsp;

#### Working Memory Training
- **What**: Repeated practice on WM tasks to raise WMC & transfer the gain. {cite:p}`melbylervag2013working`
- **Why**: If WMC drives reasoning → train WMC → better reasoning.
- **How**: Adaptive span or n-back tasks over weeks → test trained & untrained abilities.

```{attention} Q&A
:class: dropdown
*Does it work?*

- Near transfer: reliable short-term gains on WM tasks. Verbal WM gains not sustained at follow-up.
- Far transfer (nonverbal & verbal ability, attention, decoding, arithmetic): no convincing evidence.

*Why can it fail?*

- Gains can come from task-specific strategies, not from more capacity.
- Correlation ≠ causation: WMC–Gf correlation does not imply that training WMC raises Gf.
```

&nbsp;

### Visual Working Memory
- **What**: Short-term store for visual objects; capacity ~3–4 objects. {cite:p}`luck1997capacity`
- **Why**: Visual input breaks up across eye movements & occlusion → hold objects briefly to compare them.
- **How**: Change detection: sample array (e.g., colored squares) → brief blank → test array → same or 1 item changed?

```{note} Math
:class: dropdown
Notations:
- $K$: #items in memory (capacity estimate).
- $N$: Set size.
- $H$: Hit rate: P("change" | change).
- $FA$: False-alarm rate: P("change" | no change).

Cowan's $K$ (single-probe change detection):

$$
K=N\,(H-FA)
$$
```

```{tip} Derivation
:class: dropdown
*Why does $H-FA$ estimate $K/N$?*

1. Probed item in memory w/ probability $K/N$ → correct response.
2. Otherwise → guess "change" at rate $g$.
3. Change trials: $H=K/N+(1-K/N)\,g$.
4. No-change trials: $FA=(1-K/N)\,g$.
5. Subtract: $H-FA=K/N$ → $K=N(H-FA)$.
```

```{attention} Q&A
:class: dropdown
*Objects or features?*

- Luck & Vogel: 4 objects w/ 4 features each ≈ as good as 4 single-feature objects → capacity counts objects.
- Caveat: 2 features from the *same* dimension (2 colors per object) do not come free; binding is not fully automatic {cite:p}`wheeler2002binding`.

*Relation to verbal STM?*

- Both ~4 → fits a central ~4-chunk limit.
- Verbal & visual loads interfere little → partly separate stores.
```

&nbsp;

#### Slots vs Resources
- **What**: Debate: VWM = a fixed #discrete slots vs a continuous resource shared across all items. {cite:p}`ma2014changing`
- **Why**: Change detection gives $K$ but not *precision* → is memory limited by number or by quality?
- **How**: Delayed estimation: report the exact color of a probed item on a color wheel → error distribution → fit models.
    - **Slots + averaging**: ~3 slots; extra items not stored → pure guesses; precision stops falling beyond capacity {cite:p}`zhang2008discrete`.
    - **Resource**: precision ⬇️ continuously as set size ⬆️; no item limit; precision varies across items & trials.

```{attention} Q&A
:class: dropdown
*Who wins?*

- Unresolved. Resource & variable-precision models fit many data sets; slot models stay competitive w/ added variability.

*How does this relate to information theory?*

- Resource view = limited total information about the display → allocate it across items → a [channel-capacity](../math/info.md#channel-capacity) style budget.
```

&nbsp;

### Long-Term Memory Taxonomy
- **What**: Split LTM into declarative (conscious recall: facts, events) vs nondeclarative (expressed in performance). {cite:p}`squire2004memory`
- **Why**: Amnesia spares some kinds of learning → LTM is not 1 system.
- **How**: Classify by: conscious access? flexible use in new contexts? speed of learning?

```{dropdown} Table: LTM Taxonomy
| Branch | Type | Example | Page |
|:--|:--|:--|:--|
| Declarative | Episodic | Your last birthday | [Episodic vs Semantic](#episodic-vs-semantic-memory) |
| Declarative | Semantic | Paris is in France | [Episodic vs Semantic](#episodic-vs-semantic-memory) |
| Nondeclarative | Procedural (skills, habits) | Riding a bike | [Skill Acquisition](learning.md#stages-of-skill-acquisition) |
| Nondeclarative | Priming & perceptual learning | Faster reading of a seen word | [Priming](#priming) |
| Nondeclarative | Simple classical conditioning | Fear of a tone paired w/ shock | [Classical Conditioning](learning.md#classical-conditioning) |
| Nondeclarative | Nonassociative learning | Habituation | [Habituation](learning.md#habituation) |
```

```{attention} Q&A
:class: dropdown
*Key evidence?*

- H.M.: bilateral medial temporal lobe resection → severe anterograde amnesia for facts & events {cite:p}`scoville1957loss`.
- Later tests: his motor skills (mirror drawing) still improved across days, w/o memory of practice.

*Is "systems" the right framing?*

- Contested. Processing views ([TAP](#transfer-appropriate-processing)) explain many dissociations by task demands, not by separate systems.

*How does this relate to LLMs?*

- Weights ↔ nondeclarative-like: knowledge shows in behavior; no source record.
- Retrieved documents & logs ↔ declarative-like: inspectable, citable → [Persistent Memory](../nlp/harness.md#persistent-memory).
- Analogy only.
```

&nbsp;

### Episodic vs Semantic Memory
- **What**: Episodic = personal events tied to time & place. Semantic = general facts w/o source context. {cite:p}`tulving1972episodic`
- **Why**: *Remembering having been there* ≠ *knowing that*.
- **How**:
    - Episodic: what + where + when; **autonoetic** awareness: re-experience the event {cite:p}`tulving1985memory`.
    - Semantic: **noetic** awareness: know w/o reliving.
    - Repeated episodes → shared content abstracted → semantic (semanticization).

```{attention} Q&A
:class: dropdown
*Separate systems or a continuum?*

- Debated. Semantic knowledge is built from episodes; patient dissociations are partial.

*Can animals have episodic memory?*

- "What-where-when" memory → episodic-*like*.
- Autonoetic awareness is hard to test w/o language.

*How does this relate to LLMs & agents?*

- Param knowledge ↔ semantic: content w/o source or time.
- Timestamped agent logs ↔ episodic → [Persistent Memory](../nlp/harness.md#persistent-memory).
- Missing source info → confident unsourced claims ↔ human source amnesia.

*What does this tell us about AC?*

- Autonoetic awareness ties memory to a self-model & subjective time → relevant to consciousness theories (AC notes).
```

&nbsp;

### Implicit Memory
- **What**: Past experience changes later performance w/o conscious recollection. {cite:p}`graf1985implicit`
- **Why**: Amnesic patients show near-normal implicit memory while explicit memory fails → 2 ways to express memory.
- **How**: Indirect test: no reference to the study episode (fragment completion, stem completion, perceptual identification) → facilitation vs unstudied baseline.

```{attention} Q&A
:class: dropdown
*Classic dissociations?*

- Amnesia: explicit ❌, implicit ✅.
- Deep encoding ⬆️ explicit recall; little effect on perceptual implicit tests.
- Change of modality (heard → read) ⬇️ perceptual priming more than recall.

*Implicit memory vs implicit learning?*

- Implicit memory: effect of specific prior episodes.
- Implicit learning: extraction of structure across many episodes → [Implicit Learning](learning.md#implicit-learning).

*Main confound?*

- Test awareness: participants notice the link & use explicit recall on an "implicit" test.
```

&nbsp;

#### Priming
- **What**: Prior exposure ⬆️ speed or accuracy of later processing of the same or a related stimulus. {cite:p}`tulving1982priming`
- **Why**: Direct behavioral measure of implicit memory.
- **How**: Study a word list → later complete fragments (A _ _ A _ _ I N → ASSASSIN) → studied words completed more often.

```{attention} Q&A
:class: dropdown
*Evidence of independence from recognition?*

- 1 h → 7 days: recognition ⬇️ a lot; fragment-completion priming unchanged.
- Priming equal for words judged "old" & "new" on a prior recognition test.

*Types?*

- Repetition (perceptual): same form.
- Semantic: related meaning → [Semantic Priming](language.md#semantic-priming).
- Conceptual: same meaning, different form.

*What about behavioral ("social") priming?*

- Different claim: a concept changes complex behavior.
- Flagship "elderly words → slower walking" failed to replicate; slowing appeared only when experimenters expected it {cite:p}`doyen2012behavioral`.
- → Robust repetition priming does not support behavioral-priming claims.

*How does this relate to LMs?*

- In-context copying: a token pattern seen earlier in the context becomes more probable → [Induction Head](../dl/repr/interp.md#induction-head).
- Analogy only: the LM effect lives in the context, not in changed weights.
```

&nbsp;

### Prospective Memory
- **What**: Remembering to perform an intended action at a future moment. {cite:p}`einstein1990normal`
- **Why**: Retrospective tests ask *what* happened. Daily life also needs *when to act*, w/o anyone asking.
- **How**:
    - **Event-based**: an external cue triggers the intention (see colleague → pass on message).
    - **Time-based**: self-initiated time checks (take pill at 3 pm).

```{note} Example
:class: dropdown
Typical lab design:

- Ongoing task: rate words for pleasantness.
- Intention: press F1 whenever the word *tortoise* appears.
- Measures: hit rate on the target; RT cost on the ongoing task (= monitoring cost).
```

```{attention} Q&A
:class: dropdown
*Monitoring or spontaneous retrieval?*

- Multiprocess framework: either costly strategic monitoring, or spontaneous retrieval when the cue is salient & tied to the intention {cite:p}`mcdaniel2000strategic`.
- Mix depends on the cue, the ongoing task & the person.

*Why do intentions fail?*

- Cue not noticed (attention on the ongoing task) or cue–intention link weak.
- Fix: specific if-then plans → [Implementation Intentions](execution.md#implementation-intentions).

*How does this relate to agents?*

- Agents offload it: time-based → scheduler; event-based → trigger on an event → [Goals, Continuations & Schedules](../nlp/harness.md#goals-continuations-schedules).
```

&nbsp;

## Encoding

### Levels of Processing
- **What**: Retention ⬆️ w/ depth of analysis at encoding: physical → phonemic → semantic. {cite:p}`craik1972levels`
- **Why**: Replace fixed stores w/ a process account: memory = byproduct of the analysis performed.
- **How**: Incidental orienting tasks set depth → surprise memory test.

```{note} Example
:class: dropdown
Orienting questions per word {cite:p}`craik1975depth`:

- Case: "Is the word in capital letters?"
- Rhyme: "Does the word rhyme with WEIGHT?"
- Sentence: "Would the word fit the sentence: *He met a ___ in the street*?"
- Surprise recognition: case < rhyme < sentence.
```

```{attention} Q&A
:class: dropdown
*Why does semantic processing win?*

- More elaboration → more links → more retrieval routes.
- More distinctive traces → less confusion.

*Cons?*

- Circular: "deep" is defined by better memory; no independent depth measure.
- Test-dependent: a rhyme test can reverse the advantage → [TAP](#transfer-appropriate-processing).

*Does rote rehearsal help?*

- Little for later recall. Elaborative rehearsal helps much more.
```

&nbsp;

### Encoding Specificity
- **What**: A cue aids recall only if its info was encoded together w/ the target. {cite:p}`tulving1973encoding`
- **Why**: Explains why strong prior associates can fail as cues, & why recognition can fail when recall succeeds.
- **How**: Trace = item + encoding context → retrieval = cue–trace match → overlap ⬆️ → recall ⬆️.

```{note} Example
:class: dropdown
- Study pair: *train* – **BLACK** (weak associate).
- Free-associate to *white* → people write **black** → then fail to recognize it as studied.
- Cue *train* → **BLACK** recalled.
- → Recognition failure of recallable words: the copy cue (*black* as color) ≠ encoded meaning (*black* w/ *train*).
```

```{attention} Q&A
:class: dropdown
*Does reinstating the study environment help?*

- Yes, but modestly: environmental context effects are reliable {cite:p}`smith2001environmental`.
- Effect ⬇️ when other cues dominate (outshining) or when people mentally reinstate the context.

*Cons?*

- Near-tautology: "overlap" is often inferred after the fact.
- Overlap is not enough: a cue linked to many traces fails (cue overload) → cue *diagnosticity* matters.

*How does this relate to RAG?*

- Dense retrieval = cue–trace matching: query embedding vs chunk embedding.
- Failure ↔ query–document mismatch: the right chunk exists but was encoded in terms the query does not share.
- Fixes mirror human ones: reinstate context (rewrite the query, add metadata) or store several cues per item (index several views of a chunk).
- Attention = soft content-addressable retrieval → [Modern Hopfield Network](../dl/gen/ebm.md#modern-hopfield-network).
```

&nbsp;

#### Context-Dependent Memory
- **What**: Recall ⬆️ when the test environment matches the study environment. {cite:p}`godden1975contextdependent`
- **Why**: Environment = part of the encoded context → a case of encoding specificity.
- **How**: 2×2 design: learn {land, underwater} × recall {land, underwater}.

```{note} Example
:class: dropdown
- Divers learned word lists on land or underwater.
- Original result: lists learned underwater best recalled underwater; lists learned on land best recalled on land.
```

```{attention} Q&A
:class: dropdown
*Replicated?*

- Direct replication w/ 16 divers: no same-context advantage, not even a trend {cite:p}`murre2021godden`.
- → The classic diving demo is unreliable. The general effect rests on the broader literature (see [Encoding Specificity](#encoding-specificity) Q&A).

*Recall vs recognition?*

- Recognition gives the item itself as a cue → context cue outshone → smaller effect expected.
```

&nbsp;

### Transfer-Appropriate Processing
- **What**: Memory ⬆️ when encoding processes match the processes the test requires. {cite:p}`morris1977levels`
- **Why**: Levels of processing claims semantic is always better → fails when the test is not semantic.
- **How**: Cross encoding type × test type → crossover interaction.

```{note} Example
:class: dropdown
Typical items:

- Semantic encoding: "The ___ had a silver engine." → TRAIN.
- Rhyme encoding: "___ rhymes with legal." → EAGLE.
- Standard recognition test → semantic encoding wins.
- Rhyme recognition ("Did a studied word rhyme with REGAL?") → rhyme encoding wins.
```

```{attention} Q&A
:class: dropdown
*Implication?*

- No encoding is good in itself. Memory = match between encoding & retrieval processes.

*Relation to implicit memory?*

- Perceptual implicit tests need perceptual processing → helped by perceptual encoding, not by semantic depth.
- → Explains why perceptual priming ignores depth of processing, w/o separate memory systems.
```

&nbsp;

### Generation Effect
- **What**: Self-generated items are remembered better than read items. {cite:p}`slamecka1978generation`
- **Why**: Same item, same time → memory ⬆️ only from *how* it is studied.
- **How**: Read *hot – COLD* vs generate *hot – C___* from a rule (antonym) → later test.

```{attention} Q&A
:class: dropdown
*How big?*

- Meta-analysis: ~.40 SD over 86 studies; large variation by moderator {cite:p}`bertsch2007generation`.

*Why?*

- Candidates: more semantic elaboration, more effort, more item-specific processing. No consensus.

*Relation?*

- Same family as retrieval practice: produce > passively read → [Testing Effect](#testing-effect).
```

&nbsp;

### Serial Position Effect
- **What**: U-shaped recall across list positions: primacy + recency. {cite:p}`murdock1962serial`
- **Why**: Position effects expose how stores, rehearsal & context shape recall.
- **How**: Present a list 1 item at a time → free recall → P(recall) per position.

```{attention} Q&A
:class: dropdown
*Why a U?*

- Dual-store account: recency ← items still in STM; primacy ← more rehearsals → LTM.
- Evidence (filled delay kills recency; slow rate lifts primacy) → [Modal Model](#modal-model).

*Long-term recency?*

- Distractor after every item, incl. the last → recency survives if all gaps scale together.
- → Recency depends on the ratio of spacing to retention interval → context accounts → [Temporal Context Model](#temporal-context-model).

*How does this relate to LLMs?*

- Long-context LMs: accuracy highest when the relevant info is at the start or end of the context; ⬇️ in the middle {cite:p}`liu2024lost`.
- Analogy only: LM causes are not rehearsal or STM decay.
```

&nbsp;

## Retrieval & Forgetting

### Forgetting Curve
- **What**: Retention vs time since learning: steep early loss, then slower loss. {cite:p}`ebbinghaus1885uber`
- **Why**: First quantitative law of memory → forgetting is lawful & measurable.
- **How**: Method of savings:
    1. Learn a list to criterion; record time.
    2. Wait $t$.
    3. Relearn to the same criterion; record time.
    4. Savings = fraction of the original learning time saved.

```{note} Math
:class: dropdown
Notations:
- $T_\text{learn}$: Original learning time.
- $T_\text{relearn}(t)$: Relearning time after interval $t$.

Savings:

$$
R(t)=\frac{T_\text{learn}-T_\text{relearn}(t)}{T_\text{learn}}
$$

- $R=1$: no relearning needed. $R=0$: no benefit from the first learning.
```

```{note} Example
:class: dropdown
Ebbinghaus as his own subject; rows of 13 nonsense syllables.

| $t$ | 20 min | 1 h | 9 h | 1 day | 2 days | 6 days | 31 days |
|:--|:--|:--|:--|:--|:--|:--|:--|
| Savings | 58.2% | 44.2% | 35.8% | 33.7% | 27.8% | 25.4% | 21.1% |

- 58% (20 min) → 34% (1 day): fast early loss. 34% → 21% (day 1 → day 31): slow late loss.
```

```{attention} Q&A
:class: dropdown
*Why savings, not recall?*

- More sensitive: an item you cannot recall still relearns faster → detects memory below the recall threshold.

*Replicated?*

- Yes. 1-subject replication (70 h of learning) gives a similar curve, w/ a jump upward at the 1-day point {cite:p}`murre2015replication`.

*Limits?*

- 1 subject; nonsense syllables; rote learning → meaningful material is forgotten more slowly.

*What causes forgetting?*

- Candidates: time-based decay, [Interference](#interference), retrieval failure (cue no longer matches → [Encoding Specificity](#encoding-specificity)).
```

&nbsp;

#### Power Law of Forgetting
- **What**: Retention falls as a power function of time, not an exponential. {cite:p}`wixted1991form`
- **Why**: Functional form constrains mechanism: constant vs declining rate of loss.
- **How**: Fit both forms to retention data → compare fits.

```{note} Math
:class: dropdown
Notations:
- $a$: Initial retention scale.
- $\tau$: Time constant.
- $b$: Power exponent.

Exponential vs power:

$$
R(t)=a\,e^{-t/\tau}
\qquad\text{vs}\qquad
R(t)=a\,t^{-b}
$$

Proportional loss rate:

$$
-\frac{d\ln R}{dt}=\frac{1}{\tau}
\qquad\text{vs}\qquad
-\frac{d\ln R}{dt}=\frac{b}{t}
$$

- Exponential: constant loss rate. Power: loss rate ⬇️ as the trace ages.
```

```{attention} Q&A
:class: dropdown
*Why does the form matter?*

- Power → older traces lose strength more slowly (Jost's law) → memories stabilize w/ age.
- Exponential → no such stabilization.

*Is the power law an averaging artifact?*

- Concern: averaging exponentials w/ different rates gives a power-like curve.
- Reply: geometric averaging & individual-subject curves still favor power {cite:p}`wixted1997genuine`.

*Where else does it appear?*

- ACT-R builds it in → [Rational Analysis of Memory](#rational-analysis-of-memory).
- Practice side: [Power Law of Practice](learning.md#power-law-of-practice).
```

&nbsp;

### Interference
- **What**: Forgetting caused by competition from other learned material. {cite:p}`mcgeoch1932forgetting`
- **Why**: Time itself does nothing → forgetting needs a cause → events during the interval.
- **How**:
    - **Proactive (PI)**: old learning ⬇️ recall of new learning.
    - **Retroactive (RI)**: new learning ⬇️ recall of old learning.
    - Similar cues & responses → competition at retrieval → interference ⬆️.

```{dropdown} Table: Interference Designs
| Design | Phase 1 | Phase 2 | Test |
|:--|:--|:--|:--|
| RI experimental | Learn A–B | Learn A–C | Recall A–B |
| RI control | Learn A–B | Rest / unrelated task | Recall A–B |
| PI experimental | Learn A–B | Learn A–C | Recall A–C |
| PI control | Rest / unrelated task | Learn A–C | Recall A–C |

- A: cue. B, C: different responses to the same cue.
```

```{attention} Q&A
:class: dropdown
*Decay vs interference?*

- Hard to separate: time always brings new events.
- Most lab evidence favors interference; pure time-based decay is still debated.

*How does this relate to catastrophic forgetting?*

- Backprop net trained on 1 set of facts, then a 2nd set → 1st set nearly wiped out; human RI in the matched design is gradual & partial {cite:p}`mccloskey1989catastrophic`.
- Cause: overlapping distributed weights + sequential, non-interleaved training → [Catastrophic Forgetting](../dl/train/issues.md#catastrophic-forgetting).
- Proposed human solution: slow interleaved learning → [Consolidation](#consolidation).
```

&nbsp;

### Retrieval-Induced Forgetting
- **What**: Retrieving some items ⬇️ later recall of related unpracticed items. {cite:p}`anderson1994remembering`
- **Why**: Retrieval is not neutral: it changes memory → competitors lose.
- **How**: Retrieval-practice paradigm:
    1. Study category–exemplar pairs (FRUIT–orange, FRUIT–banana, DRINK–vodka, …).
    2. Practice half the exemplars of half the categories (FRUIT–or___).
    3. Final test → 3 item types:
        - Rp+: practiced → best.
        - Nrp: from unpracticed categories → baseline.
        - Rp−: unpracticed, in practiced categories → worst.
    4. RIF = Nrp − Rp−.

```{attention} Q&A
:class: dropdown
*Inhibition or competition?*

- Inhibition: active suppression of competitors → impairment also w/ new cues.
- Non-inhibitory: strengthened Rp+ items block Rp− items at test.
- Meta-analysis: largely supports inhibition, w/ challenging results that depend on how RIF is tested {cite:p}`murayama2014forgetting`.

*Relation to the testing effect?*

- Retrieval: target ⬆️ ([Testing Effect](#testing-effect)), related non-targets ⬇️ (RIF).

*How does this relate to ML?*

- Analogy: a softmax or contrastive update raises the target & pushes competitors down.
```

&nbsp;

### Dual-Process Recognition
- **What**: Recognition = recollection (retrieve details of the episode) + familiarity (context-free sense of oldness). {cite:p}`yonelinas2002nature`
- **Why**: "I know that face, but I can't recall from where" → 2 sources of an "old" judgment.
- **How**:
    - Familiarity: fast, graded strength → signal detection ([SDT](perception.md#signal-detection-theory)).
    - Recollection: slower, all-or-none threshold retrieval of qualitative details.

```{note} Math
:class: dropdown
Notations:
- $P_R$: Recollection probability for studied items (threshold process).
- $d'$: Familiarity separation of old vs new items (equal-variance Gaussian).
- $\kappa$: Response criterion, measured from the midpoint of the 2 distributions.
- $\Phi$: Standard normal CDF.

Dual-process signal-detection (DPSD) model:

$$
\begin{align*}
P(\text{"old"}\mid\text{old})&=P_R+(1-P_R)\,\Phi\!\left(\tfrac{d'}{2}-\kappa\right)\\
P(\text{"old"}\mid\text{new})&=\Phi\!\left(-\tfrac{d'}{2}-\kappa\right)
\end{align*}
$$

- Sweep $\kappa$ → ROC curve.
- $P_R>0$ → ROC hits the y-axis above 0 & is asymmetric.
```

```{attention} Q&A
:class: dropdown
*Evidence?*

- ROC: asymmetric, y-intercept > 0 ← recollection; curvature ← familiarity.
- Speed: familiarity available earlier under response deadlines.
- Remember/know responses dissociate across manipulations.

*Single-process alternative?*

- Unequal-variance SDT also gives asymmetric ROCs (zROC slope < 1).
- Recollection may be continuous & sum w/ familiarity into 1 strength signal {cite:p}`wixted2007dual`.

*Relation?*

- Familiarity drives the [Recognition Heuristic](decision.md#recognition-heuristic).
```

&nbsp;

#### Remember-Know Paradigm
- **What**: After an "old" response, report *remember* (re-experience details) or *know* (familiar, no details). {cite:p}`tulving1985memory`
- **Why**: Measure recollection & familiarity separately via subjective report.
- **How**: Old/new judgment → if old: R or K → P(R) ≈ recollection; P(K)/(1−P(R)) ≈ familiarity (assumes independence).

```{attention} Q&A
:class: dropdown
*Cons?*

- K may only mean "weaker memory" → R/K = 2 confidence criteria on 1 strength axis → supports single-process accounts.
- Instructions shape how people use R vs K.

*What does this tell us about AC?*

- Phenomenology used as data → memory classes defined by type of awareness (autonoetic vs noetic).
```

&nbsp;

### Desirable Difficulties
- **What**: Study conditions that slow acquisition but ⬆️ long-term retention & transfer. {cite:p}`bjork1994memory`
- **Why**: Performance during training ≠ learning → fluent, easy study misleads learners & teachers.
- **How**: Add difficulties the learner can still overcome:
    - Space study sessions → [Spacing Effect](#spacing-effect).
    - Retrieve instead of reread → [Testing Effect](#testing-effect).
    - Mix problem types → [Interleaving](#interleaving).
    - Vary practice conditions; reduce feedback frequency; generate answers → [Generation Effect](#generation-effect).

```{attention} Q&A
:class: dropdown
*Why "desirable"?*

- Only if the learner can meet the difficulty. Too hard → no successful encoding or retrieval → no gain.

*Why do learners avoid them?*

- Fluency during study feels like learning → metacognitive illusion → [Judgments of Learning](execution.md#judgments-of-learning).

*Mechanism?*

- Bjork: storage strength vs retrieval strength.
    - Successful retrieval when retrieval strength is low → larger storage gain.
    - Easy conditions keep retrieval strength high → small storage gain.

*How does this relate to ML?*

- Train loss ≠ test loss ↔ training performance ≠ learning.
- Augmentation, dropout & noise slow training-loss decrease but can ⬆️ generalization. Analogy, not mechanism.
```

&nbsp;

#### Spacing Effect
- **What**: Spaced study sessions → better long-term retention than massed sessions of equal total time. {cite:p}`cepeda2006distributed`
- **Why**: Cramming feels efficient but fades fast.
- **How**: Insert gaps between sessions; the best gap ⬆️ w/ the retention interval.

```{attention} Q&A
:class: dropdown
*How long should the gap be?*

- Best gap ≈ 20–40% of a 1-week retention interval → ≈ 5–10% of a 1-year interval {cite:p}`cepeda2008spacing`.
- Gap too short or too long → retention ⬇️.

*Why does spacing work?*

- Candidates, not settled:
    - Deficient processing: a massed repeat gets less attention.
    - Encoding variability: spaced repeats store more contexts → more cues.
    - Study-phase retrieval: a spaced repeat makes you retrieve the earlier trace → retrieval practice.
- ACT-R version: activation-dependent decay → [Rational Analysis of Memory](#rational-analysis-of-memory).

*Expanding vs uniform intervals?*

- Evidence mixed. Spacing itself matters most.

*How do spaced repetition systems use this?*

- All: success → longer next interval; failure → shorter → expanding schedule.
- Leitner boxes: fixed interval per box; success → next box; failure → first box. No explicit $R(t)$ model.
- SM-2 (SuperMemo 2; Anki's legacy default): per-card ease factor scales the next interval. No explicit $R(t)$ model.
- FSRS (opt-in in Anki): predicts each card's retrievability (P(recall)) → schedules the review when it falls to the desired retention.
```

&nbsp;

#### Testing Effect
- **What**: Retrieving info ⬆️ long-term retention more than restudying it. {cite:p}`roediger2006testenhanced`
- **Why**: Tests do not only assess memory; they change it → retrieval is a learning event.
- **How**: Study → free-recall test (no feedback needed) vs restudy → delayed final test.

```{note} Example
:class: dropdown
Prose passage; S = 5-min study period, T = recall test.

| Condition | Final test after 5 min | Final test after 1 week |
|:--|:--|:--|
| SSSS | 83% | 40% |
| SSST | 78% | 56% |
| STTT | 71% | 61% |

- Order reverses w/ delay: restudy wins short-term; testing wins long-term.
- Repeated study also ⬆️ confidence → learners pick the worse method.
```

```{attention} Q&A
:class: dropdown
*Robust?*

- Yes. Meta-analysis: recall tests > recognition tests; effortful retrieval matters {cite:p}`rowland2014effect`.

*When does it fail?*

- Short delays: restudy can win.
- Retrieval fails & no feedback → little to strengthen.

*Why?*

- Candidates: elaborative retrieval, episodic-context updating, bifurcation (tested items: the retrieved ones get much stronger). Not settled.

*Relation?*

- Retrieval also ⬇️ related unpracticed items → [Retrieval-Induced Forgetting](#retrieval-induced-forgetting).
```

&nbsp;

#### Interleaving
- **What**: Mix exemplars of different categories or problem types instead of blocking by type. {cite:p}`kornell2008learning`
- **Why**: Blocking hides between-category contrasts → induction suffers.
- **How**: Study paintings by several artists in interleaved order (A B C A C B …) vs blocked (A A A … B B B …) → classify new paintings by artist.

```{attention} Q&A
:class: dropdown
*Key finding?*

- Interleaved study → better classification of new paintings.
- Learners still rated blocking as more effective, even after their own test showed the opposite.

*How big & when?*

- Meta-analysis: $g=0.42$ overall; paintings $g=0.67$; math $g=0.34$; words: blocking better ($g=-0.39$) {cite:p}`brunmair2019similarity`.
- Best when categories are similar to each other & items vary within a category.

*Why?*

- Discriminative contrast: adjacent items from different categories highlight the differences.
- Spacing is confounded: interleaving also spaces repeats of each category.

*How does this relate to ML training?*

- Interleaved ↔ shuffled i.i.d. minibatches. Blocked ↔ sequential task training → [Catastrophic Forgetting](../dl/train/issues.md#catastrophic-forgetting).
- Humans tolerate blocked training far better than standard NNs (see [Interference](#interference) Q&A).
```

&nbsp;

## Reconstruction

### Reconstructive Memory
- **What**: Recall rebuilds the past from fragments + general knowledge, not playback of a stored copy. {cite:p}`bartlett1932remembering`
- **Why**: Remembering = construction guided by current knowledge & attitudes → systematic distortion.
- **How**: Store gist & a few details → at recall, fill gaps w/ [schema](representation.md#schema) knowledge → output fits expectations.

```{note} Example
:class: dropdown
*The War of the Ghosts*: a Native American folk tale, reproduced repeatedly by English participants.

- Story got shorter.
- Unfamiliar items became familiar: *canoes* → *boats*; *hunting seals* → *fishing*.
- Strange parts were dropped or rationalized (e.g., the ghosts).
```

```{attention} Q&A
:class: dropdown
*Replicated?*

- Bartlett's method was informal.
- Close replication: forgetting over delays + rationalization & distortion that ⬆️ w/ retention interval; new content imported at long delays {cite:p}`bergman1999can`.

*Why would a reconstructive memory be adaptive?*

- Store compressed gist + rebuild on demand → cheap storage & generalization.
- Cost: errors that feel like real memories.

*How does this relate to LLMs?*

- Both generate plausible, gist-consistent detail when exact info is missing.
- Human false memory / confabulation ↔ LM hallucination. Analogy only.
```

&nbsp;

### Misinformation Effect
- **What**: Misleading info given after an event distorts memory of the event. {cite:p}`loftus1974reconstruction`
- **Why**: Courts use eyewitness memory as evidence → its malleability matters.
- **How**: Witness event → misleading question or narrative → later memory test → reports include the misinformation.

```{note} Example
:class: dropdown
Participants watched films of car crashes, then answered: "About how fast were the cars going when they ___ each other?"

| Verb | Mean speed estimate (mph) |
|:--|:--|
| smashed | 40.8 |
| collided | 39.3 |
| bumped | 38.1 |
| hit | 34.0 |
| contacted | 31.8 |

1 week later: "Did you see any broken glass?" (no glass in the film)

- *smashed*: 32% yes. *hit*: 14%. No speed question: 12%.
```

```{attention} Q&A
:class: dropdown
*Is the original memory overwritten?*

- Impairment view: misinformation replaces the trace.
- Alternatives: both traces coexist & the source is confused; or misinformation only fills gaps.
- Modified test (original vs a new item; misinformation not an option) → often no deficit → no proof of erasure {cite:p}`mccloskey1985misleading`.

*Relation?*

- Retrieval followed by new info → [Reconsolidation](#reconsolidation) offers a possible mechanism; human evidence is mixed.
```

&nbsp;

### DRM Paradigm
- **Name**: Deese–Roediger–McDermott paradigm {cite:p}`deese1959prediction,roediger1995creating`
- **What**: Study associates of 1 unpresented word → people falsely recall & recognize that word.
- **Why**: Reliable lab method to create false memories.
- **How**: Study list → free recall → recognition w/ remember/know judgments.

```{note} Example
:class: dropdown
- List: *bed, rest, awake, tired, dream, …* (all associates of **sleep**, which is never shown).
- 12-word lists: **sleep**-type lures recalled on 40% of lists.
- 15-word lists: 55%; later false recognition of lures ≈ hit rate for studied words.
- Falsely recalled lures: mostly "remember" (vivid), not "know".
```

```{attention} Q&A
:class: dropdown
*Why does it happen?*

- Activation-monitoring: list words activate the lure via [Spreading Activation](representation.md#spreading-activation) → source monitoring fails.
- Fuzzy-trace: strong gist trace ("sleep theme") w/o a verbatim trace.
- Both: gist drives the false memory.

*Does it model real-world false memories?*

- Debated: word associates ≠ life events.
- It shows false memories can be vivid & confident.
```

&nbsp;

### Consolidation
- **What**: Time-dependent stabilization of a new memory trace after encoding. {cite:p}`muller1900experimentelle`
- **Why**: New traces are fragile → disruption soon after learning ⬇️ memory; later disruption ⬇️ it less.
- **How**: Trace activity continues after learning (perseveration) → trace strengthens → new learning during this window disrupts it (retroactive interference).

```{attention} Q&A
:class: dropdown
*Behavioral evidence?*

- Müller & Pilzecker: interpolated learning soon after study ⬇️ recall more than the same learning later.
- Temporally graded retrograde amnesia: recent memories lost more than old ones (Ribot's law).

*Synaptic vs systems?*

- Synaptic: hours. Systems: weeks to years → [Systems Consolidation](#systems-consolidation).

*Why would consolidation be slow?*

- Complementary learning systems: fast hippocampal learning of episodes + slow, interleaved neocortical learning → avoids catastrophic interference {cite:p}`mcclelland1995why`.
- Offline replay interleaves old & new → ML analog: experience replay in [DQN](../rl/value.md#dqn).
```

&nbsp;

#### Systems Consolidation
- **What**: Time-dependent reorganization of declarative memory across hippocampal & neocortical systems. {cite:p}`squire1995retrograde,nadel1997memory`
- **Why**: Explain temporally graded retrograde amnesia: hippocampal damage spares old memories more than recent ones.
- **How**:
    - **Standard model**: hippocampus links cortical traces → repeated reactivation → cortical links strengthen → hippocampus no longer needed (all declarative memory).
    - **Multiple trace theory**: each retrieval adds a hippocampal trace; detailed episodic memory always needs the hippocampus; only semantic gist becomes cortical.

```{attention} Q&A
:class: dropdown
*Which model fits?*

- Debated. Some patients show limited gradients; detailed episodic recall of remote events is often impaired → favors multiple trace views.

*Behavioral signature?*

- Old memories become more semantic & less detailed → [Episodic vs Semantic Memory](#episodic-vs-semantic-memory).
```

&nbsp;

#### Reconsolidation
- **What**: Retrieval can make a consolidated memory labile again → it must restabilize. {cite:p}`nader2000fear`
- **Why**: Challenges "consolidate once, then fixed" → a window for memory updating after retrieval.
- **How**:
    1. Rats learn tone → shock fear ([Classical Conditioning](learning.md#classical-conditioning)).
    2. 1 or 14 days later: tone alone reactivates the memory.
    3. Protein-synthesis inhibitor into the amygdala right after reactivation → fear lost at later tests.
    4. No reactivation, or infusion 6 h after reactivation → fear intact.

```{attention} Q&A
:class: dropdown
*Does it hold in humans?*

- Mixed. A widely cited motor-sequence "updating" effect failed 4 direct replications; retrieval helped preserve the old memory instead {cite:p}`hardwicke2016postretrieval`.
- Boundary conditions (memory age, strength, prediction error at retrieval) are unclear.

*Why does it matter?*

- If robust: retrieval + disruption → treatment of fear & addiction memories.
- Retrieval = a moment of possible change → links to [Misinformation Effect](#misinformation-effect).
```

&nbsp;

## Memory Models

### Rational Analysis of Memory
- **What**: Memory availability tracks the probability that an item will be needed, given its history of use. {cite:p}`anderson1991reflections`
- **Why**: Explain forgetting laws as adaptation to environmental statistics, not as defects → [Rational Analysis](foundations.md#rational-analysis).
- **How**:
    1. Measure the environment: P(word in a *New York Times* headline, in parental speech, or a message from an email sender on day 101) vs its frequency & recency over the previous 100 days.
    2. Need odds = power functions of recency & frequency; spacing pattern matters too.
    3. Memory shows the same functions → memory = a store tuned to predicted need.
    4. [ACT-R](foundations.md#act-r) base-level activation implements this.

```{note} Math
:class: dropdown
Notations:
- $B_i$: Base-level activation of chunk $i$.
- $t_j$: Time since the $j$-th presentation of chunk $i$.
- $d$: Decay exponent.
- $A_i$: Total activation = $B_i$ + context term (spreading activation).

Base-level learning:

$$
B_i=\ln\sum_{j=1}^{n}t_j^{-d}
$$

- $n$: #presentations.
- ACT-R default: $d=0.5$.

Retrieval probability & latency:

$$
P_i=\frac{1}{1+e^{-(A_i-\tau)/s}},
\qquad
T_i=F\,e^{-A_i}
$$

- $\tau$: Retrieval threshold.
- $s$: Activation noise scale.
- $F$: Latency factor.

Activation-dependent decay {cite:p}`pavlik2005practice`:

$$
d_j=c\,e^{m_{j-1}}+a
$$

- $m_{j-1}$: Activation just before presentation $j$.
- $c$: Decay scale.
- $a$: Decay intercept.
- $c=0$ → constant decay $a$ → plain base-level learning.
```

````{important} Code
:class: dropdown
```python
import numpy as np

class BaseLevel:
    def __init__(self, d=0.5, c=0.0, tau=-5.0, s=0.4):
        self.d = d      ## decay intercept; ACT-R default 0.5
        self.c = c      ## c > 0 -> Pavlik & Anderson activation-dependent decay
        self.tau = tau  ## retrieval threshold
        self.s = s      ## activation noise scale

    def _m(self, times, decays, now):
        ## each past trace decays as a power fn of its age; log of summed strengths
        ages = now - np.asarray(times, dtype=float)
        return np.log(np.sum(ages ** -np.asarray(decays)))

    def activation(self, times, now):
        decays = []
        for j, tj in enumerate(times):
            ## activation just before study j sets that trace's decay; exp(-inf) = 0 for the 1st study
            m_prev = self._m(times[:j], decays, tj) if j else -np.inf
            decays.append(self.c * np.exp(m_prev) + self.d)
        return self._m(times, decays, now)

    def p_recall(self, times, now):
        ## noisy activation must exceed the threshold -> logistic
        return 1 / (1 + np.exp(-(self.activation(times, now) - self.tau) / self.s))

## Example: 3 studies (times in s), test 1 day after the LAST study
plain = BaseLevel(c=0.0)
varied = BaseLevel(c=0.25)  ## illustrative c, not a fitted value
for name, times in [("massed", [0, 10, 20]), ("spaced", [0, 600, 1200])]:
    now = times[-1] + 86400
    print(name, round(plain.activation(times, now), 2), round(varied.activation(times, now), 2))
## massed -4.58 -5.18
## spaced -4.59 -4.69
## plain: no spacing benefit; activation-dependent decay: spacing wins
print(round(varied.p_recall([0, 10, 20], 86420), 2), round(varied.p_recall([0, 600, 1200], 87600), 2))
## 0.39 0.69
```
````

```{attention} Q&A
:class: dropdown
*Why a log of summed power terms?*

- Each use = evidence of future need.
- Each use's contribution decays as a power of its age → matches [Power Law of Forgetting](#power-law-of-forgetting).
- Log → activation behaves like log need odds.

*Does base-level learning explain spacing?*

- Not alone: w/ test delay counted from the last study, plain base-level learning gives no spacing benefit (Code).
- Activation-dependent decay: high activation at study → that trace decays faster → massed repeats waste effort → spacing wins.

*Cons?*

- "Optimal" depends on which environment statistics are chosen; only a few environments measured.
- $d$, $\tau$, $s$ are fitted to data.

*How does this relate to caching & agent memory?*

- Base-level score = recency + frequency, like a blend of LRU & LFU eviction.
- Agent memory stores can rank entries by recency & frequency of use → [Persistent Memory](../nlp/harness.md#persistent-memory).
```

&nbsp;

### Temporal Context Model
- **What**: Items bind to a slowly drifting context vector; a recalled item reinstates its context → cues its study neighbors. {cite:p}`howard2002distributed`
- **Why**: STM-buffer models fail on long-term recency & on contiguity that survives delays.
- **How**:
    1. Each studied item updates context: old context fades, the item's input enters.
    2. Store item ↔ context associations (Hebbian outer products).
    3. Recall: current context cues items by similarity → recency.
    4. Recalled item retrieves its study context → cues items studied nearby → contiguity.
    5. Item's own input persists into *later* contexts → forward bias.

```{note} Math
:class: dropdown
Notations:
- $\mathbf{c}_i$: Context vector after item $i$; $\|\mathbf{c}_i\|=1$. The paper writes $\mathbf{t}_i$; renamed to avoid a clash w/ $t$ (time).
- $\mathbf{c}^\text{IN}_i$: Unit-length input to context from item $i$.
- $\beta\in(0,1)$: Drift rate.
- $\rho_i$: Normalizer that keeps $\|\mathbf{c}_i\|=1$.

Context drift:

$$
\mathbf{c}_i=\rho_i\,\mathbf{c}_{i-1}+\beta\,\mathbf{c}^\text{IN}_i,
\qquad
\rho_i=\sqrt{1+\beta^2\left[(\mathbf{c}_{i-1}\cdot\mathbf{c}^\text{IN}_i)^2-1\right]}-\beta\,(\mathbf{c}_{i-1}\cdot\mathbf{c}^\text{IN}_i)
$$

- Orthogonal inputs → $\rho=\sqrt{1-\beta^2}$ → $\mathbf{c}_i\cdot\mathbf{c}_j=\rho^{|i-j|}$ → context similarity decays geometrically w/ lag.
```

````{important} Code
:class: dropdown
```python
import numpy as np

class TemporalContext:
    def __init__(self, c0, beta=0.5):
        self.c = c0 / np.linalg.norm(c0)  ## unit-length start context
        self.beta = beta                  ## drift rate: share of new input per item

    def step(self, c_in):
        c_in = c_in / np.linalg.norm(c_in)
        dot = self.c @ c_in
        ## rho shrinks the old context just enough to keep ||c|| = 1
        rho = np.sqrt(1 + self.beta**2 * (dot**2 - 1)) - self.beta * dot
        self.c = rho * self.c + self.beta * c_in
        return self.c

## Example: 6 study items w/ orthogonal context inputs
I = np.eye(8)
tcm = TemporalContext(c0=I[7], beta=0.5)
ctx = [tcm.c.copy()] + [tcm.step(I[k]).copy() for k in range(6)]  ## ctx[k] = context after item k
enc = np.stack(ctx[:6])  ## item k (1..6) was encoded in context ctx[k-1]
## recalling item 3 reinstates its study context + its own input ~ ctx[3]
cue = ctx[3]
print(np.round(enc @ cue, 2))  ## [0.65 0.75 0.87 1.   0.87 0.75]
## item 4 (lag +1) = 1.0 > item 2 (lag -1) = 0.75 -> contiguity w/ forward asymmetry
```
````

```{attention} Q&A
:class: dropdown
*Which data does it explain?*

- Contiguity: after recalling item $i$, the next recall is most likely $i\pm1$; $i+1$ > $i-1$ (lag-CRP) {cite:p}`kahana1996associative`.
- Long-term recency: recency depends on context drift between study & test, not on a buffer → survives distractors if all gaps scale.

*Why the forward asymmetry?*

- Item $i$ is encoded w/ $\mathbf{c}_{i-1}$, but its input $\mathbf{c}^\text{IN}_i$ persists only in $\mathbf{c}_i,\mathbf{c}_{i+1},\dots$
- → Reinstated context overlaps more w/ later items' encoding contexts.
- The code uses the special case where the reinstated context ≈ $\mathbf{c}_i$.

*vs dual-store models?*

- No separate STM buffer → 1 mechanism for immediate & delayed recency.
- Later versions add semantic & source features to context.

*How does this relate to RNNs & SSMs?*

- Context = leaky linear recurrent state: decay $\rho$ + input $\beta$ → an exponential moving average of item inputs → [State Space Model](../nlp/ssm.md#state-space-model).
- Retrieved context = content-addressable lookup of a *past state*, which a plain RNN lacks.
```

&nbsp;
