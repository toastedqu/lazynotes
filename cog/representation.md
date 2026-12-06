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
# Representation
Format & structure of knowledge in the mind: representational formats, knowledge structures, concepts & categories, grounding, core knowledge.
Geometric similarity spaces (Shepard's universal law, conceptual spaces, RSA) live in the geometry-of-representation notes.

Notations:
- $X=\{x_1,\dots,x_m\}$: Observed positive examples of a concept.
- $h$: Hypothesis = candidate extension (set of objects) of a concept.
- $|h|$: Size of $h$ (#objects in its extension).
- $\mathcal{H}$: Hypothesis space.

&nbsp;

## Representational Format

### Mental Representation
- **What**: Internal state that carries information about something & that cognitive processes use.
    - Content (what it is about) ≠ vehicle (the format that carries it).
- **Why**: Behavior depends on absent, past, future & hypothetical things → stimulus-response links cannot explain it → the mind needs internal stand-ins.
- **How**: Candidate formats:
    - **Propositional**: amodal symbols in predicate-argument structure, e.g., `ON(cup, table)` → [CTM](foundations.md#computational-theory-of-mind).
    - **Analog / depictive**: format preserves the structure of the target (space, magnitude) → [Imagery Debate](#imagery-debate), [ANS](#approximate-number-system).
    - **Distributed**: activation pattern over many units; similarity = overlap → [Connectionism](foundations.md#connectionism).
    - **Grounded / modal**: partial re-enactment of perception & action states → [Grounded Cognition](#grounded-cognition).

```{attention} Q&A
:class: dropdown
*How do you test a format claim with behavior?*

- Find a processing cost that scales with a quantity only one format needs (angle, distance, ratio).
- Limit: format & process trade off → any behavior of format A + process A can be mimicked by format B + process B.
- → Behavior constrains format only together w/ assumptions about process.

*Does everyone accept mental representation?*

- No. Radical enactivist & dynamical-systems views deny that many tasks need internal representations → [Dynamical Systems Approach](foundations.md#dynamical-systems-approach), [4E Cognition](foundations.md#id-4e-cognition).
- Mainstream cog sci keeps representations for tasks about absent or abstract things.

*How does this relate to ML representations?*

- NN hidden states = distributed representations.
- Cog sci adds 2 demands: the state must be *about* something (content) & the system must *use* it.
- Linear probe finds information ≠ model uses it → causal intervention needed to show use.
```

&nbsp;

### Imagery Debate
- **What**: Dispute on the format of mental images: depictive (picture-like) vs propositional (description-like) {cite:p}`pylyshyn1973what`.
- **Why**: Introspection reports "pictures in the head".
    - Critique: a picture needs an inner viewer to interpret it → regress → the description that the viewer extracts does the real work.
- **How**:
    - **Depictive view (Kosslyn)**: image = quasi-spatial pattern in a visual buffer; spatial relations implicit; operations = scan, zoom, rotate.
    - **Propositional view (Pylyshyn)**: image = structured description; imagery effects ← tacit knowledge of how seeing works + task demands.
    - Test: processing time scales w/ a spatial quantity that a description does not need → [Mental Rotation](#mental-rotation), [Image Scanning](#image-scanning).

```{attention} Q&A
:class: dropdown
*Who won?*

- No clean winner.
- Behavior alone cannot settle it ← format-process tradeoff ([Mental Representation](#mental-representation) Q&A).
- Neuroimaging & neuropsychology moved many researchers toward a depictive component; the tacit-knowledge critique still explains some effects.

*What evidence moved the field?*

- Neuroimaging: visual imagery activates early, retinotopically organized visual cortex.
- Propositional reply: activation ≠ functional use of a spatial medium.

*Is the debate only about vision?*

- No. Same question for number ([ANS](#approximate-number-system)), space ([Cognitive Map](#cognitive-map)) & concepts ([Grounded Cognition](#grounded-cognition)): analog/modal vs amodal symbols.

*How does this relate to ML world models?*

- Pixel/video world models simulate in a depictive format.
- Symbolic planners use propositional state.
- Same tradeoff: depictive → spatial relations free, but costly to search; propositional → compact, but relations must be explicit.
```

&nbsp;

#### Mental Rotation
- **What**: Transform a mental image through intermediate orientations, like a physical rotation {cite:p}`shepard1971mental`.
- **Why**: Test whether imagery operations are analog: if the process passes through intermediate angles, time ∝ angle.
- **How**: Show 2 drawings of 3-D block objects → judge "same object" vs "mirror image" → measure RT vs angular difference.

```{note} Example
:class: dropdown
Shepard & Metzler (1971), 8 adults:
- Mean RT on "same" pairs: ≈ 1 s at 0° → 4–6 s at 180° (varies by person).
- RT linear in angle → rate ≈ 60°/s.
- Rotation in depth = as fast as rotation in the picture plane → people rotate a 3-D model, not a 2-D picture.
```

```{attention} Q&A
:class: dropdown
*Why does linear RT support an analog process?*

- A description has no "angle to traverse".
- Linear RT ← process passes through intermediate orientations.

*Why use mirror pairs?*

- No rotation aligns an object w/ its mirror image → a simple feature check fails → participants must align the shapes to decide.

*What weakens the analog claim?*

- Tacit knowledge: people know that physical rotation takes time & can mimic it.
- Strategy: people can rotate part by part; slope varies across people & stimuli.

*How does this relate to recognition & to CNNs?*

- Time cost ∝ angle → no orientation-invariant code for novel 3-D shapes → supports [View-Based Recognition](perception.md#view-based-recognition).
- CNNs lack built-in rotation equivariance; equivariant NNs build it in as an architectural prior.
```

&nbsp;

#### Image Scanning
- **What**: Shift focus across a mental image; time ∝ scanned distance {cite:p}`kosslyn1978visual`.
- **Why**: Earlier scanning data confounded distance w/ #parts passed → need a test where only distance varies.
- **How**: Memorize a map → image it → focus on one landmark → hear a target name → scan to it → respond on arrival.

```{note} Example
:class: dropdown
Fictional island w/ 7 landmarks (hut, tree, rock, well, lake, beach, marsh):
1. Participants draw the map from memory until accurate.
2. Each pair of landmarks → 1 scan trial → 21 distances.
3. Result: RT ⬆️ linearly w/ map distance.
4. Control: answer w/o instructions to use the image → distance has no effect on RT.
```

```{attention} Q&A
:class: dropdown
*Main critique?*

- Tacit knowledge & demand characteristics: participants know that scanning far takes longer → they reproduce the timing {cite:p}`pylyshyn1981imagery`.

*How do you separate a fixed medium from tacit knowledge?*

- Pylyshyn's test = cognitive penetrability.
- Effect changes w/ beliefs or instructions → tacit knowledge.
- Effect fixed regardless of beliefs → property of the medium.

*How does this relate to attention?*

- Image scanning = covert attention shift over an internal display → analog of the [spotlight](attention.md#spotlight-zoom-lens).
```

&nbsp;

### Dual Coding Theory
- **What**: Two separate but linked memory codes: verbal & nonverbal (imagery) {cite:p}`paivio1971imagery`.
- **Why**: Concrete words & pictures are remembered better than abstract words → one amodal code does not predict this.
- **How**:
    1. Concrete item → both codes (word + image) → 2 retrieval routes.
    2. Abstract item → mainly verbal code → 1 route.
    3. Referential links connect the codes → each code can cue the other.

```{attention} Q&A
:class: dropdown
*Evidence?*

- Concreteness effect: concrete words > abstract words in recall.
- Picture superiority effect: pictures > their names in recall.
- Imagery instructions ⬆️ paired-associate recall.

*Alternative account?*

- Single code w/ context: concrete words link more easily to prior knowledge → easier retrieval w/o a separate image code.

*Is dual coding the same as learning styles?*

- No.
- Dual coding: 2 linked codes help everyone.
- Learning styles: match teaching modality to a "visual" or "verbal" learner → no good evidence for this matching benefit {cite:p}`pashler2008learning`.

*How does this relate to multimodal models?*

- CLIP-style training links an image code & a text code in one space → cross-modal cueing.
- Analogy only: dual coding claims 2 separate stores, not one joint embedding.
```

&nbsp;

### Cognitive Map
- **What**: Internal map-like model of the environment's layout that supports flexible routes {cite:p}`tolman1948cognitive`.
- **Why**: Stimulus-response chains predict fixed learned routes. Rats learn w/o reward & take new paths → they learn the layout, not only responses.
    - Tolman: narrow "strip map" (one route) vs comprehensive map (layout).
- **How**: Explore → encode places & spatial relations (reward not needed) → at test, combine relations → plan a new path.

```{attention} Q&A
:class: dropdown
*Evidence?*

- [Latent learning](learning.md#latent-learning): rats explore w/o reward → fast performance once reward appears.
- Sunburst maze: after the trained path was blocked, some rats chose a new path toward the goal's location.

*Is the shortcut evidence solid?*

- Contested. Simpler mechanisms explain most "novel shortcuts": landmark guidance or path integration {cite:p}`bennett1996do`.
- Broad definition (any internal representation of space) → trivially met.
- Strong definition (layout memory that supports novel shortcuts) → not conclusively shown in animals.

*Neural support?*

- Hippocampal place cells & entorhinal grid cells → map-like spatial code.

*Beyond space?*

- Active hypothesis: the same machinery maps abstract relational spaces (social, conceptual).

*How does this relate to RL?*

- Cognitive map = learned world model → [Model-Based RL](../rl/model.md#model-based-rl): plan in the model, not from cached values.
- Latent learning = model learning w/o reward.
- Successor representation = intermediate: a predictive map of expected future states.
```

&nbsp;

## Knowledge Structures

### Semantic Network
- **What**: Concepts as nodes; relations as labeled links (ISA, HAS, CAN) {cite:p}`collins1969retrieval`.
- **Why**: Store facts economically & answer questions by inference, not by lookup of every fact.
    - **Cognitive economy**: store a property at the highest node it applies to ("has skin" at ANIMAL, not at CANARY).
- **How**: Verify "A canary has skin" → start at CANARY → follow ISA links up (BIRD → ANIMAL) → find the property → each link adds time.

```{note} Example
:class: dropdown
Sentence verification, RT ⬆️ w/ #levels traversed:
- Property: "A canary can sing" (level 0) < "A canary can fly" (level 1) < "A canary has skin" (level 2).
- Category: "A canary is a canary" < "A canary is a bird" < "A canary is an animal".
```

```{attention} Q&A
:class: dropdown
*What broke the hierarchical model?*

- Typicality: "A robin is a bird" < "A penguin is a bird" in RT at the same link distance → [Typicality Effects](#typicality-effects).
- Reverse distance: for mammals, "X is an animal" can be faster than "X is a mammal" {cite:p}`rips1973semantic`.
- Frequency confound: people rarely state high-level properties of specific items ("canaries have skin") → slow ← weak association, not hierarchy.
- Strict cognitive economy fails: people also store many inherited properties directly.

*What replaced it?*

- [Spreading Activation](#spreading-activation): network organized by relatedness, not strict hierarchy.
- Feature-based models: compare feature lists, not links.

*How does this relate to knowledge graphs & LLMs?*

- Knowledge graph = engineering descendant: (head, relation, tail) triples; ISA inheritance = ontology subclass reasoning.
- LLMs store relational facts distributed in weights, not in explicit nodes.
```

&nbsp;

#### Spreading Activation
- **What**: Retrieval as activation that spreads from cued nodes along links & weakens w/ distance & time {cite:p}`collins1975spreading`.
- **Why**: Hierarchical network fails on typicality & relatedness → need a network organized by semantic relatedness.
- **How**:
    1. Link strength ∝ relatedness (FIRE ENGINE–RED: strong; FIRE ENGINE–ROSE: weak, via RED).
    2. Cue → node active → activation spreads in parallel to neighbors → decays w/ distance & time.
    3. Activation from 2 cues meets → path found → evaluate the relation.
    4. Pre-activated node → faster later access → [Semantic Priming](language.md#semantic-priming).

```{attention} Q&A
:class: dropdown
*Pros?*

- Explains semantic priming, typicality (typical members = stronger links) & relatedness effects in one mechanism.

*Cons?*

- Free link strengths → fits almost any result → hard to falsify.

*How does this relate to ACT-R?*

- ACT-R memory retrieval uses spreading activation from context sources + base-level activation → [ACT-R](foundations.md#act-r), [Rational Analysis of Memory](memory.md#rational-analysis-of-memory).

*How does this relate to graph ML?*

- Personalized PageRank = spreading activation w/ decay & restart at the cue node.
- Label propagation on graphs = same diffusion idea.
```

&nbsp;

### Schema
- **What**: Organized generic knowledge of a type of object, event, or situation that shapes encoding & recall {cite:p}`bartlett1932remembering`.
- **Why**: Recall is not a copy. People change unfamiliar stories toward their own cultural expectations → memory uses prior knowledge structures.
- **How**:
    1. Input → match to a schema → fit details into it.
    2. Missing details → filled from schema defaults.
    3. Recall → rebuild from schema + a few stored details → errors drift toward the schema → [Reconstructive Memory](memory.md#reconstructive-memory).

```{note} Example
:class: dropdown
"The War of the Ghosts" (a Native American folk tale), recalled by English participants:
- Repeated reproduction: same person recalls it many times over days to years.
- Serial reproduction: person A's recall → person B → ...
- Result: story shorter; unfamiliar elements (ghosts, supernatural cause) dropped or rationalized; story becomes more conventional.
```

```{attention} Q&A
:class: dropdown
*Pros?*

- Explains fast comprehension, inference of unstated details & systematic recall errors w/ one idea.

*Cons?*

- Vague: what counts as a schema? How does the mind select one? → later formalized as [Script](#script) & [Frame](#frame).

*Is Bartlett's finding robust?*

- Bartlett's method was informal (no fixed instructions, no statistics); partial replications often failed.
- A close replication of his procedure found rationalization & distortion that ⬆️ w/ delay {cite:p}`bergman1999can`.

*How does this relate to Piaget?*

- Piaget's assimilation (fit input to a schema) & accommodation (change the schema) use the same construct → [Piaget's Stages](learning.md#piagets-stages).

*How does this relate to LLMs?*

- Analogy: an LM fills gaps w/ high-prior continuations → some hallucinations = schema-consistent intrusions.
```

&nbsp;

#### Script
- **What**: Schema for a stereotyped event sequence: ordered actions, roles, props, entry conditions & results {cite:p}`schank1977scripts`.
- **Why**: Stories omit most steps ("She ordered lobster, paid & left") → readers infer them → AI story understanding needs stored event knowledge.
- **How**: Header cue (enter a restaurant) → activate script → expect next scenes (enter → order → eat → exit) → fill unstated actions → mark deviations as important.

```{note} Example
:class: dropdown
Restaurant script in human memory {cite:p}`bower1979scripts`:
- People largely agree on actors, props, actions, action order & scene boundaries.
- Recall & recognition include script actions that the text never stated; this ⬆️ w/ more related script texts.
- Texts w/ scrambled action order → recalled closer to the canonical order.
```

```{attention} Q&A
:class: dropdown
*Pros?*

- Explains inference of unstated events & recall intrusions w/ a concrete data structure.

*Cons?*

- AI scripts needed hand-coding → brittle on new combinations → commonsense-knowledge bottleneck.

*How does this relate to LLMs?*

- LLMs acquire script-like event knowledge implicitly from text → no hand-coding, but no explicit structure to inspect.
```

&nbsp;

#### Frame
- **What**: Data structure for a stereotyped situation: named slots w/ default values, constraints & attached procedures {cite:p}`minsky1974framework`.
- **Why**: Logic-style AI lacked defaults & fast expectations → Minsky: perception & reasoning start from a retrieved stereotype, then adjust.
- **How**: Recognize the situation → retrieve a frame → fill slots from input → empty slots keep defaults → mismatch → switch to a related frame in the frame system.

```{note} Example
:class: dropdown
BIRD frame:
- Slots: covering = feathers; locomotion = flies (default); size; habitat.
- PENGUIN inherits from BIRD, overrides locomotion = swims & walks.
- → Default inheritance w/ exceptions = nonmonotonic reasoning (new info can retract a conclusion).
```

```{attention} Q&A
:class: dropdown
*Frame vs script?*

- Frame = structure of a situation or object.
- Script = frame for an event sequence (adds temporal order).

*Legacy?*

- Frame languages → object-oriented classes (fields + defaults + methods), description logics, ontologies.

*How does this relate to modern NLP?*

- Slot filling in dialog systems (intent + slots), structured outputs w/ a JSON schema = frames.
```

&nbsp;

## Concepts & Categories

### Classical View
- **What**: Concept = set of individually necessary & jointly sufficient features {cite:p}`smith1981categories`.
- **Why**: Clean logic: membership all-or-none; definitions combine w/ AND/OR → fits logic-based theories of meaning.
- **How**: Check each defining feature → all present → member; any missing → nonmember.

```{note} Example
:class: dropdown
BACHELOR = unmarried ∧ adult ∧ male.
- Is the Pope a bachelor? A man in a 10-year unmarried partnership?
- → Definition is satisfied, but intuition says "not a good case".
```

```{attention} Q&A
:class: dropdown
*Why did it fall?*

- Few everyday concepts have agreed definitions (Wittgenstein: GAME).
- Borderline items: people disagree w/ each other & change their own answer when asked again later {cite:p}`mccloskey1978natural`.
- Graded typicality inside categories → [Typicality Effects](#typicality-effects).

*What survives?*

- Technical & legal concepts (prime number, felony) are definitional.
- Hybrid view: a definitional core for meaning + typical features for fast identification.

*How does this relate to ML?*

- Rule learners & decision lists = classical view.
- Natural categories have fuzzy boundaries → probabilistic classifiers fit better.
```

&nbsp;

### Prototype Theory
- **What**: Concept = summary of the category's typical features; membership = graded similarity to this summary {cite:p}`rosch1975cognitive`.
- **Why**: Classical view fails: categories have best examples, borderline cases & no shared definition.
- **How**:
    1. Abstract a prototype: features weighted by how often members have them.
    2. New item → similarity to each prototype → assign to the most similar.
    3. Typicality = similarity to the prototype.

```{note} Example
:class: dropdown
Prototype abstraction w/ dot patterns {cite:p}`posner1968on`:
1. Make a random dot pattern = prototype. Never show it.
2. Train classification on distorted versions of it.
3. Test: unseen prototype classified ≈ as well as the trained patterns & better than new distortions.
4. Higher training variability → better classification of highly distorted new items.
```

```{attention} Q&A
:class: dropdown
*Rosch's evidence?*

- Typicality ratings agree across people.
- Typical members: verified faster, listed first, learned earlier.
- Family resemblance predicts typicality → [Family Resemblance](#family-resemblance).

*Does the dot-pattern result prove stored prototypes?*

- No. The prototype is similar to all trained items → summed similarity to stored items also favors it → [Exemplar Theory](#exemplar-theory) predicts the same result.

*Cons?*

- Discards information people use: variability, feature correlations, specific atypical members.
- Composition fails → [Conceptual Combination](#conceptual-combination).
- Ignores causal knowledge → [Theory-Theory](#theory-theory).

*How does this relate to ML?*

- Prototype model = nearest-centroid classifier w/ a similarity function; cf. centroids in [K-Means](../ml/unsupervised.md#k-means).
- Prototypical networks for few-shot learning: class prototype = mean embedding of the support examples.
```

&nbsp;

#### Typicality Effects
- **What**: Members of a category differ in how good an example they are; this predicts processing speed & inference {cite:p}`rips1973semantic`.
- **Why**: Classical definitions do not explain graded speed, production order & inductive strength among equally valid members.
- **How**: Measure typicality by ratings, verification RT, production order, learning speed & strength of inductive inference → the measures correlate.

```{attention} Q&A
:class: dropdown
*Classic finding?*

- "A robin is a bird" is verified faster than "A penguin is a bird".

*Does typicality prove graded membership?*

- No. Well-defined categories also show typicality {cite:p}`armstrong1983what`:
    - 3 rated a better odd number than 501.
    - Mother rated a better female than comedienne.
- → Typicality reflects identification heuristics; it does not show that the concept itself is graded.

*How does this relate to classifier confidence?*

- High confidence ≠ "more of a member" by definition → same distinction between identification & meaning.
```

&nbsp;

#### Family Resemblance
- **What**: Category structure where members share overlapping features but no feature is common to all {cite:p}`rosch1975family`.
    - Term from Wittgenstein (GAME); Rosch & Mervis made it measurable.
- **Why**: Explain category coherence & graded typicality w/o a definition.
- **How**:
    1. List the attributes of each member.
    2. Weight each attribute by #members that have it.
    3. Member's family-resemblance score = sum of its attribute weights.
    4. Score ⬆️ → typicality ⬆️. Typical members also share few attributes w/ contrast categories.

```{attention} Q&A
:class: dropdown
*Evidence?*

- 6 superordinate categories (furniture, vehicle, fruit, weapon, vegetable, clothing), 20 members each → family resemblance & typicality correlate ≈ .84–.93.
- Artificial categories of letter strings → same pattern under control.

*Limit?*

- Which features count? Any 2 things share infinitely many features → feature listing depends on theories & context → [Theory-Theory](#theory-theory).
```

&nbsp;

### Exemplar Theory
- **What**: Concept = stored individual instances; categorize by summed similarity to the stored members {cite:p}`medin1978context`.
- **Why**: Prototypes discard information people use: variability, feature correlations, atypical members & specific old items.
- **How**:
    1. Store each experienced instance w/ its label.
    2. New item → similarity to every stored instance.
    3. Similarity is multiplicative across features → a mismatch on one feature cuts similarity sharply → close exemplars dominate.
    4. Category w/ the largest summed similarity wins.

```{attention} Q&A
:class: dropdown
*Evidence?*

- Artificial categories (e.g., the 5-4 structure): exemplar models fit classification better than prototype models.
- People classify old atypical items well & use feature correlations → a summary prototype cannot do this.

*Prototype vs exemplar: settled?*

- No. Exemplar models fit most small artificial-category data.
- Prototype-like abstraction can fit better early in learning & w/ large, poorly differentiated categories {cite:p}`smith1998prototypes`.
- Cluster models interpolate: 1 cluster = prototype; 1 cluster per item = exemplar.

*Cons?*

- Store everything → memory & compute ⬆️.
- No explicit abstraction → weak at rule-like generalization far from stored items.

*How does this relate to ML?*

- Exemplar model = soft [KNN](../ml/supervised.md#knn) / kernel classifier.
- = Attention over a memory: keys = stored items, values = labels, weights = normalized similarity.
- Few-shot in-context learning & retrieval-augmented classification behave exemplar-like.
```

&nbsp;

#### Generalized Context Model
- **What**: Exemplar model: attention-weighted distance → exponential similarity → summed per category → choice rule {cite:p}`nosofsky1986attention`.
- **Why**: Link exemplar models to similarity scaling & selective attention → one model for identification & categorization of the same stimuli.
- **How**:
    1. Place items in a psychological space (e.g., from similarity ratings).
    2. Compute distance to each exemplar; attention weights stretch relevant dims & shrink irrelevant dims.
    3. Similarity decays exponentially w/ distance, as in Shepard's generalization gradient {cite:p}`shepard1987toward`.
    4. Sum similarity per category → choice probability ∝ bias × summed similarity.

```{note} Math
:class: dropdown
Notations:
- IO:
    - $\mathbf{x}$: Probe item (point in psychological space).
    - $\mathbf{x}_i$: Stored exemplar $i$.
- Params:
    - $w_j\ge 0$: Attention weight on dim $j$; $\sum_j w_j=1$.
    - $c>0$: Sensitivity (steepness of the similarity gradient).
    - $b_k$: Response bias for category $k$.
- Hyperparams:
    - $r$: Distance metric ($r=1$: city-block; $r=2$: Euclidean).
- Misc:
    - $\mathcal{C}_k$: Index set of stored exemplars of category $k$.

Model:

$$
d(\mathbf{x},\mathbf{x}_i)=\Big(\sum_j w_j\,|x_j-x_{ij}|^r\Big)^{1/r},\qquad s(\mathbf{x},\mathbf{x}_i)=e^{-c\,d(\mathbf{x},\mathbf{x}_i)}
$$

$$
P(k\mid\mathbf{x})=\frac{b_k\sum_{i\in\mathcal{C}_k}s(\mathbf{x},\mathbf{x}_i)}{\sum_{k'}b_{k'}\sum_{i\in\mathcal{C}_{k'}}s(\mathbf{x},\mathbf{x}_i)}
$$

- Variant: Gaussian gradient $s=e^{-c\,d^2}$.
```

````{important} Code
:class: dropdown
```python
import numpy as np

class GCM:
    def __init__(self, w, c=1.0, r=1, bias=None):
        self.w = np.asarray(w, float)  ## attention weights over dims, sum to 1
        self.c, self.r, self.bias = c, r, bias

    def fit(self, X, y):
        ## "training" = store every exemplar w/ its label; no abstraction
        self.X, self.y = np.asarray(X, float), np.asarray(y)
        self.classes = np.unique(self.y)
        return self

    def predict_proba(self, x):
        ## attention-weighted Minkowski distance to every stored exemplar
        d = (self.w * np.abs(self.X - x) ** self.r).sum(axis=1) ** (1 / self.r)
        s = np.exp(-self.c * d)  ## exponential similarity gradient
        ## summed similarity per category -> biased choice rule
        S = np.array([s[self.y == k].sum() for k in self.classes])
        b = np.ones(len(self.classes)) if self.bias is None else np.asarray(self.bias, float)
        return b * S / (b * S).sum()

## Example
X = [[0, 0], [0, 1], [3, 3], [3, 2]]
y = [0, 0, 1, 1]
x = np.array([1, 1])
print(GCM(w=[0.5, 0.5], c=1).fit(X, y).predict_proba(x))  ## ≈ [0.73 0.27]
print(GCM(w=[0.5, 0.5], c=2).fit(X, y).predict_proba(x))  ## ≈ [0.88 0.12]: steeper gradient -> closer exemplars dominate
```
````

```{attention} Q&A
:class: dropdown
*Why attention weights?*

- Categorization often depends on few dims → stretch them → items differing on them look less similar.
- Same stimuli, different tasks → different optimal weights → explains why identification & categorization data differ.

*What does $c$ do?*

- $c$⬆️ → steep gradient → nearest exemplar dominates (≈ 1-NN).
- $c$⬇️ → similarity differences flatten → response → category base rates × biases.
- $c=0$ → $s=1$ for every exemplar → $P(k\mid\mathbf{x})=b_k|\mathcal{C}_k|/\sum_{k'}b_{k'}|\mathcal{C}_{k'}|$ → probe has no effect.

*Limits?*

- Attention weights are fit to data, not learned by the model.
- ALCOVE adds error-driven learning of the attention weights.

*How does this relate to transformer attention & metric learning?*

- Normalized $e^{-c\,d}$ over stored items = softmax attention w/ keys = exemplars, values = one-hot labels, logits = $-c\,d$.
- Learned $w_j$ = diagonal metric learning.
```

&nbsp;

### SHJ Category Types
- **Name**: Shepard-Hovland-Jenkins category types {cite:p}`shepard1961learning`
- **What**: 6 logical ways to split 8 stimuli (3 binary dims) into 2 categories of 4; benchmark for category-learning models.
- **Why**: Test what makes a category hard to learn: #relevant dims & rule complexity, not only raw similarity.
- **How**: Learn each type by trial-&-error feedback → count errors to criterion.
    - **Type I**: 1 relevant dim.
    - **Type II**: XOR on 2 dims; 3rd dim irrelevant.
    - **Types III–V**: 1-dim rule + exceptions; Type IV is linearly separable (prototype-like).
    - **Type VI**: all 3 dims needed (3-bit parity); no rule on fewer dims → often learned item by item.
    - Classic difficulty order: I < II < III ≈ IV ≈ V < VI.

```{attention} Q&A
:class: dropdown
*Why does it matter?*

- Similarity-based generalization w/o selective attention predicts Type II harder than Type IV.
- Classic data: II easier → learners attend to relevant dims → motivates GCM attention weights & ALCOVE.

*Is the Type II advantage robust?*

- No. Type II < Type IV appears only under specific conditions; Type IV is often equal or easier {cite:p}`kurtz2013human`.
- → Models tuned to the classic order need re-checking.

*How does this relate to ML?*

- Type II = XOR; Type VI = 3-bit parity → hard for similarity-based & linear learners.
- Difficulty tracks Boolean complexity of the shortest rule.
```

&nbsp;

### Theory-Theory
- **What**: Concepts are embedded in naive causal theories that explain why features co-occur {cite:p}`murphy1985role`.
- **Why**: Similarity is too unconstrained: any 2 things share infinitely many features → theories select which features matter & why.
- **How**:
    1. Concept = features + causal or explanatory links (wings → flight → nests in trees).
    2. Feature weight ⬆️ if causally central.
    3. Categorize by best explanation, not only by feature match.

```{attention} Q&A
:class: dropdown
*Evidence?*

- Categorization can diverge from similarity → [Similarity-Categorization Dissociation](#similarity-categorization-dissociation).

*Cons?*

- "Theory" is vague → hard to model.
- Formal version: causal graphical models → [Causal Bayes Nets in Cognition](reasoning.md#causal-bayes-nets-in-cognition).

*Same term elsewhere?*

- Theory-theory of [Theory of Mind](language.md#theory-of-mind): children build an intuitive theory of others' minds. Same core claim: knowledge = intuitive theories.

*How does this relate to ML?*

- Similarity-based classifier → uses any correlated feature (including spurious ones).
- Causally central features → more robust under distribution shift.
```

&nbsp;

#### Similarity-Categorization Dissociation
- **What**: Item judged more similar to category A but more likely a member of category B {cite:p}`rips1989similarity`.
- **Why**: Test whether categorization reduces to similarity; a dissociation → categorization also uses knowledge of what constrains each category.
- **How**: Describe an item w/ few features → collect similarity judgments & categorization judgments for the same 2 categories → compare.

```{note} Example
:class: dropdown
Pizza vs quarter:
- Object w/ a diameter halfway between a typical quarter & a typical pizza.
- Rated more similar to a quarter.
- Judged more likely a pizza ← quarter size is fixed by convention; pizza size varies.
- → Categorization ≠ similarity.
```

```{attention} Q&A
:class: dropdown
*Is the dissociation robust?*

- Partly. It appears w/ sparse item descriptions & think-aloud; w/ rich descriptions, categorization follows similarity again {cite:p}`smith1994similarity`.
- → People can categorize by rule or by similarity, depending on the task.
```

&nbsp;

### Psychological Essentialism
- **What**: Belief that category members share a hidden essence that causes their observable features {cite:p}`medin1989comments`.
    - Claim about people's beliefs (an "essence placeholder"), not about whether essences exist.
- **Why**: People keep category membership when surface features change → membership is not surface similarity.
- **How**: Hidden essence (often unknown) → causes typical features → surface features = fallible cues → under conflict, trust origin & insides over looks.

```{note} Example
:class: dropdown
Transformation studies {cite:p}`keil1989concepts`:
- A raccoon is surgically changed to look & smell like a skunk.
- Older children & adults: still a raccoon. Younger children more often: now a skunk.
- Artifact version (coffeepot rebuilt into a birdfeeder): people accept the change of kind.
```

```{attention} Q&A
:class: dropdown
*Which categories?*

- Strong for natural kinds (animals, chemical elements); weak for artifacts (defined by function).
- Also applied to social categories → risk: essentialist beliefs about social groups support stereotyping.

*Is essentialism correct biology?*

- No. Species have no fixed essence (population variation) → essentialism = useful heuristic, not science.

*How does it relate to theory-theory?*

- Essence = placeholder cause inside an intuitive theory → [Theory-Theory](#theory-theory).

*How does this relate to ML?*

- Contrast: image classifiers often rely on surface cues (texture, background) → shortcut learning.
- Children reject surface cues for natural kinds once they know the origin.
```

&nbsp;

### Basic Level Category
- **What**: Middle taxonomic level (DOG, not ANIMAL or DALMATIAN) where categories are most informative & most distinct {cite:p}`rosch1976basic`.
- **Why**: A taxonomy has many levels; cognition prefers one: it balances within-category similarity & between-category difference.
- **How**: Basic level = most inclusive level where members:
    - share many attributes;
    - have similar overall shapes → an average shape is recognizable;
    - share motor interactions (how you sit on a chair).

```{attention} Q&A
:class: dropdown
*Evidence?*

- Fastest naming & category verification.
- First nouns that children learn; default label in speech; often short names.

*Why this level?*

- Superordinate (FURNITURE): distinct, but members share few features → low informativeness.
- Subordinate (KITCHEN CHAIR): informative, but overlaps w/ siblings → low distinctiveness.
- Basic (CHAIR): best tradeoff.

*Is the basic level fixed?*

- No. Expertise shifts it down: dog & bird experts identify at the subordinate level as fast as at the basic level {cite:p}`tanaka1991object`.

*How does this relate to ML datasets?*

- Label granularity is a design choice: ImageNet-1k has > 100 dog-breed classes (subordinate) & few superordinate labels → its "default level" ≠ the human basic level.
```

&nbsp;

### Ad Hoc Category
- **What**: Category built on the fly to serve a goal (e.g., "things to take from one's home during a fire") {cite:p}`barsalou1983ad`.
- **Why**: Stored categories cannot cover every goal → cognition must assemble new categories in context.
- **How**: Goal → retrieve candidates from memory → filter by goal-relevant ideals (irreplaceable, portable) → temporary category.

```{attention} Q&A
:class: dropdown
*Evidence?*

- Ad hoc categories show graded typicality, like common categories.
- They are not well established in memory: category–member links are weak until a context activates them.
- Members violate the correlational structure of the environment (children & photo albums share few features).

*What drives typicality here?*

- Closeness to a goal ideal, not to a central tendency → typicality ≠ similarity to the average member.

*How does this relate to ML?*

- Zero-shot classification by a text prompt = ad hoc category defined at test time.
- Goal-conditioned retrieval ("items useful for X") builds the same kind of category.
```

&nbsp;

### Conceptual Combination
- **What**: Building a complex concept from simpler ones (PET FISH, STONE LION) {cite:p}`osherson1981on`.
- **Why**: Thought & language are compositional → a theory of concepts must explain combination.
- **How**: Modifier → selects or changes a slot of the head concept (RED APPLE: color slot) + world knowledge adds emergent features (PET FISH lives in a bowl).

```{note} Example
:class: dropdown
Guppy:
- Typical PET FISH.
- Neither a typical PET nor a typical FISH.
- Fuzzy-set rule: membership in a conjunction = min of the memberships → cannot exceed either constituent.
- → Prototypes do not combine by simple fuzzy-set rules.
```

```{attention} Q&A
:class: dropdown
*Why does it matter?*

- Compositionality argument: concepts must compose; prototypes do not compose predictably → critics conclude that prototypes cannot be concepts.

*Responses?*

- Slot-based models: the modifier changes specific slots of the head.
- Knowledge-based models: world knowledge supplies emergent features.
- Hybrid: prototypes for identification, a compositional core for meaning.

*How does this relate to embeddings?*

- Vector addition (pet + fish) faces the same problem: emergent features & typicality need world knowledge, not arithmetic.
```

&nbsp;

### Bayesian Concept Learning
- **What**: Infer a concept's extension from a few positive examples by Bayesian inference over hypotheses {cite:p}`tenenbaum1999rules`.
- **Why**: People generalize from 1–3 positive examples, sometimes rule-like & sometimes graded → rule-only & similarity-only models each explain only one regime.
- **How**:
    1. Hypothesis space $\mathcal{H}$ (e.g., even numbers, powers of 2, numbers 10–20).
    2. Prior: simple, natural hypotheses get more mass.
    3. Likelihood: [Size Principle](#size-principle) → small consistent hypotheses win.
    4. Posterior by [Bayes' rule](../math/prob/bayes.md#bayes-rule).
    5. Generalize by averaging over hypotheses (hypothesis averaging) → [Posterior Predictive](../math/prob/bayes.md#posterior-predictive-distribution).

```{note} Math
:class: dropdown
Notations:
- IO:
    - $y$: New test object (overrides Tier-1 $y$ = output).
- Misc:
    - $C$: Unknown target concept.

Model:

$$
P(h\mid X)\propto P(h)\,P(X\mid h)
$$

$$
P(y\in C\mid X)=\sum_{h\in\mathcal{H}:\,y\in h}P(h\mid X)
$$

- $P(X\mid h)$: [Size Principle](#size-principle) likelihood.
```

```{note} Example
:class: dropdown
Number game (integers 1–100):
- $X=\{16\}$ → "even", "powers of 2", "squares", "multiples of 4" all fit → graded generalization (Code below: $P(32)\approx 0.69$, $P(36)\approx 0.49$, $P(6)\approx 0.06$).
- $X=\{16,8,2,64\}$ → "powers of 2" (6 numbers: 2…64) vs "even" (50 numbers):
    - Likelihood ratio $=(50/6)^4\approx 4800$ → "powers of 2" dominates → rule-like generalization ($P(32)\approx 1$, $P(36)\approx 0$).
```

````{important} Code
:class: dropdown
```python
class NumberGame:
    def __init__(self, hypotheses, prior=None):
        self.H = {name: set(ext) for name, ext in hypotheses.items()}
        self.prior = prior or {name: 1 / len(self.H) for name in self.H}

    def posterior(self, X):
        ## size principle: m draws from h -> (1/|h|)^m; 0 if any example falls outside h
        unnorm = {h: self.prior[h] * (len(ext) ** -len(X) if set(X) <= ext else 0.0)
                  for h, ext in self.H.items()}
        Z = sum(unnorm.values())
        return {h: p / Z for h, p in unnorm.items()}

    def generalize(self, X, y):
        ## hypothesis averaging: sum posterior mass of hypotheses that contain y
        return sum(p for h, p in self.posterior(X).items() if y in self.H[h])

## Example
R = range(1, 101)
H = {
    "even": [x for x in R if x % 2 == 0],
    "odd": [x for x in R if x % 2 == 1],
    "squares": [x for x in R if int(x ** 0.5) ** 2 == x],
    "powers of 2": [2, 4, 8, 16, 32, 64],
    "multiples of 4": [x for x in R if x % 4 == 0],
    "multiples of 10": [x for x in R if x % 10 == 0],
}
g = NumberGame(H)
print(round(g.generalize([16], 32), 2), round(g.generalize([16], 36), 2))                ## 0.69 0.49
print(round(g.generalize([16, 8, 2, 64], 32), 2), round(g.generalize([16, 8, 2, 64], 36), 2))  ## 1.0 0.0
```
````

```{attention} Q&A
:class: dropdown
*How does it unify rules & similarity?*

- Few examples or overlapping hypotheses → posterior spread out → graded, similarity-like generalization.
- More examples → one hypothesis dominates → rule-like generalization.
- 2 classic models = special cases: similarity w/o size principle; most-specific-rule w/o averaging.

*Evidence beyond numbers?*

- Word learning {cite:p}`xu2007word`: 1 Dalmatian labeled "fep" → extend to other dogs fairly often; 3 Dalmatians → extend almost only to Dalmatians.

*Cons?*

- Hypothesis space & prior are hand-designed.
- Computational-level only: says what is inferred, not how → sampling approximations & [Resource-Rational Analysis](foundations.md#resource-rational-analysis).

*How does it relate to adjacent topics?*

- Framework → [Bayesian Models of Cognition](foundations.md#bayesian-models-of-cognition).
- Property induction across categories → [Category-Based Induction](reasoning.md#category-based-induction).
- ML: few-shot concept learning; Bayesian program induction.
```

&nbsp;

#### Size Principle
- **What**: Under strong sampling, a consistent hypothesis has likelihood $(1/|h|)^m$ → smaller hypotheses are favored exponentially in $m$ {cite:p}`tenenbaum2001generalization`.
- **Why**: Explains the "suspicious coincidence": if the concept were broad, why do all examples fall in a narrow subset?
- **How**: Each example = random draw from the concept's extension → narrow concept → each draw more probable → product over $m$ examples.

```{note} Math
:class: dropdown
Likelihood:

$$
P(X\mid h)=\begin{cases}|h|^{-m} & X\subseteq h\\ 0 & \text{otherwise}\end{cases}
$$

- Strong sampling: $x_1,\dots,x_m\overset{\text{iid}}{\sim}\text{Uniform}(h)$.
- Weak sampling (examples chosen independently of the concept): $P(X\mid h)$ = same constant for every consistent $h$ → no size preference.
```

```{attention} Q&A
:class: dropdown
*How does the learner avoid over-generalization w/o negative examples?*

- Broad hypotheses stay consistent but lose likelihood w/ each example → implicit negative evidence.

*When does it fail?*

- Weak-sampling contexts: examples are not drawn from the concept by a teacher (e.g., the learner picks them) → size preference should disappear.

*How does this relate to Occam's razor?*

- Bayesian Occam factor: a hypothesis that spreads probability over many possible data sets assigns less to each → [Occam's Razor](../ml/misc.md#occams-razor).

*How does this relate to Shepard's law?*

- Tenenbaum & Griffiths recover Shepard's exponential generalization gradient as a special case of Bayesian generalization → geometry-of-representation notes.
```

&nbsp;

## Grounding

### Symbol Grounding Problem
- **What**: Problem: how symbols get intrinsic meaning, not meaning borrowed from an outside interpreter {cite:p}`harnad1990symbol`.
- **Why**: A pure symbol system defines symbols only by other symbols → circular, like learning Chinese from a Chinese-Chinese dictionary.
- **How**: Harnad's proposal: ground symbols bottom-up in nonsymbolic representations.
    1. **Iconic representations**: analogs of sensory projections → discriminate inputs.
    2. **Categorical representations**: learned or innate feature detectors that pick out invariant features → identify categories.
    3. **Symbols**: names of these categories → combine into composite symbols ("zebra" = "horse" & "stripes").

```{attention} Q&A
:class: dropdown
*How does it relate to the Chinese Room?*

- Searle: syntax alone is not sufficient for semantics.
- Harnad turns this into an engineering question: which nonsymbolic links fix meaning?

*Do LLMs have the problem?*

- Contested.
- Against grounding: a system trained only on form cannot learn meaning (the relation of form to the world & to communicative intent) {cite:p}`bender2020climbing`.
- For partial meaning: meaning partly = conceptual role (relations among concepts) → text-only models can capture that part.
- Multimodal & embodied training add sensorimotor links → partial answer to Harnad's demand.

*How does it relate to grounded cognition?*

- Symbol grounding: how symbols link to the world.
- [Grounded Cognition](#grounded-cognition): a stronger claim → concepts themselves are modal re-enactments.
```

&nbsp;

### Grounded Cognition
- **What**: Cognition uses modal simulations, bodily states & situated action, not only amodal symbols {cite:p}`barsalou2008grounded`.
- **Why**: Amodal symbols raise the [Symbol Grounding Problem](#symbol-grounding-problem) & ignore evidence that sensorimotor systems take part in thought.
- **How**:
    1. Experience → modality-specific states (vision, action, emotion) captured in memory.
    2. Concept use → partial re-enactment (simulation) of these states.
    3. Simulation supports categorization, inference & language comprehension.

```{attention} Q&A
:class: dropdown
*Evidence?*

- Comprehension engages modality-specific processes, e.g., match effects between the shape implied by a sentence & a pictured object.
- Switching modality between property checks (loud → bright) costs time.

*What failed to replicate?*

- Action-sentence compatibility effect ("Close the drawer" → faster away-from-body responses): 18-lab preregistered replication found ≈ 0 effect {cite:p}`morey2022preregistered`.

*Main critique?*

- Modal activation may be a downstream side effect of amodal processing, not part of the concept.
- → Needs causal tests (lesions, interference), not only co-activation.

*How does this relate to 4E cognition?*

- Grounded cognition = representational claim (simulation).
- [4E Cognition](foundations.md#id-4e-cognition) = broader: embodied, embedded, enactive, extended.
```

&nbsp;

### Conceptual Metaphor
- **What**: Abstract concepts structured by systematic mappings from concrete source domains (ARGUMENT IS WAR, MORE IS UP) {cite:p}`lakoff1980metaphors`.
- **Why**: Everyday language about abstract domains is pervasively & systematically metaphorical → claim: metaphor is in thought, not only in words.
- **How**: Concrete source domain (JOURNEY) → mapping → abstract target domain (LOVE): travelers = lovers, vehicle = relationship, destination = goals → source inferences transfer ("we're at a crossroads" → must choose a direction).

```{attention} Q&A
:class: dropdown
*Evidence?*

- Linguistic systematicity: whole families of expressions follow one mapping ("attack a position", "defend a claim", "win an argument").
- Time is described in spatial terms across many languages ("ahead", "behind").

*Is metaphor in thought, not only in language?*

- Live debate: linguistic patterns alone cannot show that the mapping is used in reasoning.
- Behavioral-priming tests of "embodied" metaphors have a poor record, e.g., physical warmth → interpersonal warmth failed to replicate {cite:p}`lynott2014replication`.

*How does this relate to analogy?*

- Conceptual metaphor = conventionalized, stored analogy → [Structure-Mapping Theory](reasoning.md#structure-mapping-theory).
```

&nbsp;

## Innate Foundations

### Core Knowledge
- **What**: Small set of innate, domain-specific systems: objects, agents (actions), number, space; possible 5th: social partners {cite:p}`spelke2007core`.
- **Why**: Infants show structured expectations before much learning → learning needs a starting structure.
- **How**: Each system = principles that pick out entities in its domain & support inferences:
    - **Objects**: cohesion (move as bounded wholes), continuity (connected, unobstructed paths), contact (no action at a distance).
    - **Agents**: goal-directed, efficient action.
    - **Number**: approximate magnitudes → [ANS](#approximate-number-system); small exact sets → [Subitizing](#subitizing).
    - **Space**: geometry of the surface layout (distance, angle, sense).
    - Shared signature limits across ages, species & cultures; persist in adults.

```{attention} Q&A
:class: dropdown
*How does it relate to Piaget?*

- Piaget: object permanence at ≈ 8–12 months (manual search tasks) → [Piaget's Stages](learning.md#piagets-stages).
- Looking-time tasks suggest earlier expectations → search tasks may underestimate knowledge ← motor & planning demands.

*Main critique?*

- Rich vs lean interpretation: longer looking may reflect perceptual novelty or familiarity, not conceptual expectation → [Violation-of-Expectation Paradigm](#violation-of-expectation-paradigm).
- "Innate" ≠ present at birth; it means not learned from experience in that domain.

*How does it relate to language acquisition?*

- Same nativism question as [Poverty of the Stimulus](language.md#poverty-of-the-stimulus).

*How does this relate to ML?*

- Core knowledge = inductive biases built by evolution → [Inductive Bias](../ml/misc.md#inductive-bias).
- Proposal for AI: build intuitive physics & intuitive psychology priors in, not learn them from scratch.
```

&nbsp;

#### Violation-of-Expectation Paradigm
- **What**: Infer infant expectations from longer looking at events that violate them {cite:p}`baillargeon1985object`.
- **Why**: Infants cannot answer questions or act reliably → looking time = the measure available.
- **How**:
    1. Habituate the infant to an event.
    2. Show a possible event & an impossible event.
    3. Longer looking at the impossible event → infant expected otherwise.

```{note} Example
:class: dropdown
Drawbridge study, 5-month-olds:
1. Habituation: a screen rotates 180° back & forth like a drawbridge.
2. A box is placed behind the screen.
3. Possible event: screen stops when it would hit the hidden box (shorter, novel motion).
4. Impossible event: screen rotates the full 180°, through the box's location (familiar motion).
5. Result: longer looking at the impossible event → infants represent the hidden box.
```

```{attention} Q&A
:class: dropdown
*Is the drawbridge result solid?*

- Contested. Without any box, infants also look longer at the 180° rotation ← preference for more motion → perceptual account, not object permanence {cite:p}`rivera1999drawbridge`.
- The debate is still open; later studies added controls for such perceptual preferences.

*General limits?*

- Looking time is ambiguous: novelty preference vs familiarity preference.
- Small samples & varied methods → large multi-lab replication efforts in infant research.
```

&nbsp;

### Approximate Number System
- **What**: Nonverbal system that represents the approximate numerosity of sets {cite:p}`feigenson2004core`.
- **Why**: Infants & animals discriminate large sets w/o counting → need a preverbal number representation.
- **How**: Set → noisy magnitude whose noise grows w/ numerosity → discrimination depends on the ratio, not on the difference → [Weber's Law](perception.md#webers-law).

```{note} Math
:class: dropdown
Notations:
- IO:
    - $N_1,N_2$: Numerosities of 2 sets (not Tier-1 $n$ = #features).
- Params:
    - $w$: Weber fraction (internal noise scale).
- Misc:
    - $\Phi$: Standard normal CDF.

Model (scalar variability):

$$
\hat N\sim\mathcal{N}\big(N,\,(wN)^2\big)
$$

$$
P(\text{correct})=\Phi\!\left(\frac{|N_1-N_2|}{w\sqrt{N_1^2+N_2^2}}\right)
$$

- $\hat N_1-\hat N_2\sim\mathcal{N}\big(N_1-N_2,\;w^2(N_1^2+N_2^2)\big)$ → P(sign correct) = $\Phi$ term.
- Scaling $N_1,N_2$ by the same factor leaves $P$ unchanged → ratio dependence.
```

```{note} Example
:class: dropdown
Adult $w\approx 0.11$:
- 9 vs 10 → $P\approx 0.75$.
- 18 vs 20 → $P\approx 0.75$ (same ratio).
- 10 vs 20 → $P\approx 1.00$.
```

```{attention} Q&A
:class: dropdown
*How does acuity develop?*

- $w$⬇️ w/ age: 6-month-olds discriminate 8 vs 16 (1:2) but not 8 vs 12 (2:3).
- Adults in numerate cultures discriminate ≈ 9:10 to 10:11 ratios; acuity reaches adult level late in childhood.

*Does ANS acuity predict math ability?*

- Weakly. Meta-analysis of cross-sectional studies: $r\approx .20$ {cite:p}`chen2014association`.
- Causal direction & confounds (general cognitive ability, inhibitory control) still debated.

*Is the ANS truly about number?*

- Debated: area, density & item size co-vary w/ number → studies must control them; it is hard to control all at once.

*Linear w/ scalar noise vs log-compressed code?*

- Both predict ratio dependence → behavior alone barely separates them.
```

&nbsp;

#### Subitizing
- **What**: Fast, accurate, confident enumeration of small sets {cite:p}`kaufman1949discrimination`.
- **Why**: RT & errors change slope at a small set size → small sets use a different process from counting & estimation.
    - Kaufman et al.: break near 6 dots. Most later estimates: ≈ 3–4 items.
- **How**: Small set → each item gets a parallel attentional index (object file) → read #indices → exact number; set > capacity → counting (slow, serial) or ANS estimation (approximate).

```{attention} Q&A
:class: dropdown
*Evidence?*

- Within range: ≈ 40–200 ms per extra item, near-zero errors.
- Beyond range (counting): ≈ 250–350 ms per item, errors ⬆️.
- Explanation: limited-capacity indexing of items (FINSTs) before serial attention {cite:p}`trick1994why`.

*How does it relate to the ANS?*

- 2 core number systems: small exact sets (object tracking, limit ≈ 3–4) vs large approximate sets (ANS, ratio limit).
- Infants: success on small exact sets & on large sets w/ big ratios, but failure on mixed small-vs-large comparisons → evidence for 2 systems.

*How does it relate to working memory?*

- Same ≈ 3–4 item limit as [Visual Working Memory](memory.md#visual-working-memory) & multiple-object tracking → shared object-indexing capacity is a candidate explanation.
```

&nbsp;
