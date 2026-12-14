---
name: handbook-figure
description: Create, revise and place explanatory SVGs before What in Lazynotes. Use on request or automatically when a diagram, plot or visual comparison makes a handbook concept easier to understand. Skip unrelated edits, personal notes and text-only requests.
user-invocable: true
disable-model-invocation: false
---

# Handbook figure

Brief: $ARGUMENTS

Treat the brief as a concept plus optional art direction, placement, example, notation,
constraints or requested edits. On automatic invocation, use the current task and the
surrounding concept. Explicit user choices take precedence over visual defaults.

## Decide whether to draw

For automatic use, identify what the reader can see faster than they can read it.
Draw the encoder and decoder connections, a changing mask or a probability cutoff.
Skip a figure that repeats a definition, a short list or a simple calculation.
Do not assign one image to every heading. RL, Setup, Algorithms and Practice in
`nlp/post/rl.md` need no figure. Keep a shared example in the text when you omit a figure.

Examples:

- `/handbook-figure PagedAttention — show physical blocks 7 and 2 for six tokens`
- `/handbook-figure nlp/infer/dec.md#top-k — compare k=2 and k=3 with the existing probabilities`

## Locate the concept

1. Work from the directory containing `myst.yml`. Read the repository instructions.
   Only search study pages registered in the live TOC. Never access `real/`, inactive
   notes or generated files to find a concept.
2. Prefer an explicit path and heading or label, then a matching definition, then
   an alias in the relevant chapter. Read the concept, adjacent headings, existing
   figures and any linked definition. A mention is not the canonical location.
   If two targets remain equally plausible, ask. Do not invent a page for a figure-only
   request. If the task includes a new concept, place the figure in that new entry.
3. Identify one visible claim and the most likely misreading. Reuse an accurate figure.
   If the main figure comes after What, move it with its caption. Do not duplicate it.
   Check other uses before changing a shared asset.

## Draw the information

Read the closest example in `images/nlp-decoding/` before drawing. Use `beam.svg`
for branching paths, `speculation.svg` for a state change, `temperature.svg` for
distributions, or `top-k.svg` and `top-p.svg` for a controlled comparison.

**Comparison example:** Both plots use the same five tokens, positions and probabilities.
Top-k keeps two tokens. Top-p keeps three to reach 80%. The reader can see why *ran*
survives one rule but not the other. A box labeled “Top-p” cannot show that difference.

- Use an original, self-contained SVG in `images/<chapter>/<concept>-<claim>.svg`
  or follow the existing asset's name. No remote fonts, embedded scripts, screenshots,
  generic diagram generators or external uploads. Keep labels editable as text.
- Start from concrete objects and values, not the section headings. Show a state change
  in aligned frames, a mapping with matching IDs, a distribution on labeled axes, or a
  comparison on one scale. Split unrelated claims. Keep unchanged geometry fixed.
- Default canvas: `viewBox="0 0 600 H"` with numeric height, rounded 18-unit corners,
  22–32 units of padding. Use system sans, 20–24 units for key labels, 17–18 only
  for secondary labels. Prefer two panels stacked over shrinking type.
- Use paper `#f3f6f4`, ink `#12383e`, teal `#11695f` on mint `#b4e6d7`, and
  rust `#913d13` on apricot `#ffdcad`. Use muted gray for unavailable states.
  Pair color with a shape, label, line style or position. No decorative UI.
- Give the SVG a descriptive title. Verify quantities independently: compute coordinates
  from the actual data; check indices, endpoints, totals and units. Label schematics
  and toy data as such. Never present an invented result as a measurement.

## Generate SVGs with Python

Use a temporary local Python 3 script for plots, repeated shapes and related figures.
For a small change to one label or shape, edit the SVG directly.

1. Store the example data once. Use `math` to calculate the quantities in the explanation.
2. Write small drawing functions for the shapes, arrows and text the concept needs.
   Map data to coordinates on a shared scale. For a probability bar of width `W`,
   use `W * p` for the filled width. Round only the displayed percentage.
3. Use `xml.etree.ElementTree` to write each SVG, or escape text with `html.escape`
   when you build SVG strings. Keep each label in a `<text>` element.
4. Run the script with `python3`. Parse each file with `xml.etree.ElementTree.parse`.
   Check the values independently. Inspect the rendered figures and fix the layout.
5. Keep the editable SVGs and MyST references. Remove the temporary script.
   The book must not need Python to display a figure.

## Place and verify

Put the main figure and caption below the concept heading, **before What**.
Leave one blank line after the figure directive. `handbook.css` adds the gap before **What**.
Place additional figures beside the steps or equations they explain, before all cards.
Keep cards collapsed at the end in this order: Table, Q&A, Derivation.
Use a path relative to the page. Example from `nlp/infer/dec.md`:

````markdown
### Top-k

```{figure} ../../images/nlp-decoding/top-k.svg
:alt: Top-k retains sat and slept. Their combined probability is 65%.
:width: 100%

The two highest scores account for 65% of the probability mass.
```

{span .concept-label}`What:` Keep a fixed **count** of the most probable tokens.
````

The figure comes first. Label its objects and units so the reader can interpret it
without the definition. A caption states the result, not
instructions for reading. Keep equations in MyST. Do not append a tutorial, code,
quiz, or gallery. Preserve labels and reuse the canonical section in cross-chapter links.

Parse the SVG as XML. Build the book with `~/.virtualenvs/jb2/bin/jupyter-book build --html`.
Verify the image loads at the intended heading and inspect it rendered at normal and
phone widths. Check the gap between the caption and **What**. Check cropped labels, overlaps, contrast, legibility, math agreement,
and light/dark backgrounds. Fix failures before reporting the page, heading and asset.
If rendering is unavailable, say which checks remain. Never publish as part of this skill.
