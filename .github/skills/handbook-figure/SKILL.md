---
name: handbook-figure
description: Create, revise and place original explanatory SVG figures in Lazynotes. Use for requests to illustrate a concept, add or update a diagram, plot or visual comparison, and automatically when writing or revising a handbook concept whose mechanism lacks an accurate visual. Not for unrelated edits, personal notes, or text-only requests.
user-invocable: true
disable-model-invocation: false
---

# Handbook figure

Brief: $ARGUMENTS

Treat the brief as a concept plus optional art direction, placement, example, notation,
constraints or requested edits. On automatic invocation, use the current task and the
surrounding concept. Explicit user choices take precedence over visual defaults.

Examples:

- `/handbook-figure PagedAttention — show physical blocks 7 and 2, then highlight the address of mat`
- `/handbook-figure mind/detection.md#decision-threshold — compare thresholds 5 and 3; use the existing scores`

## Locate the concept

1. Work from the directory containing `myst.yml`. Read the repository instructions.
   Only search study pages registered in the live TOC. Never access `real/`, inactive
   notes or generated files to find a concept.
2. Prefer an explicit path and heading or label, then a matching definition, then
   an alias in the relevant chapter. Read the concept, adjacent headings, existing
   figures and any linked definition. A mention is not the canonical location.
   If two targets remain equally plausible, ask. Do not invent a page for a figure-only
   request. If the task includes a new concept, place the figure in that new entry.
3. Identify one visible claim and the most likely misreading. Reuse an accurate figure
   if it already makes the claim. For a revision, check other uses before changing an
   asset in place. Never silently change another concept's example.

## Draw the information

Read the closest local example before drawing. Use `images/pilot/mask.svg` for visibility,
`cache.svg` for changing state, `blocks.svg` and `lookup.svg` for address translation,
`images/evaluation/roc.svg` for quantitative plots, or `images/pilot/harbor-a.svg` and
`harbor-b.svg` for a controlled visual contrast.

- Use an original, self-contained SVG in `images/<chapter>/<concept>-<claim>.svg`
  or follow the existing asset's name. No remote fonts, scripts, embedded screenshots,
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

## Place and verify

Insert the overview immediately after the defining sentence. Put a detail figure under
the heading it explains, beside its equation. Use a relative path from the page:

````markdown
```{figure} ../images/evaluation/roc.svg
:alt: The example ROC passes through a false-alarm rate of 0.25 and a hit rate of 0.75.
:width: 100%

At threshold 5, three changes and one unchanged scene score positive.
```
````

Replace the example text with the actual takeaway. A caption states the result, not
instructions for reading. Keep equations in MyST. Do not append a tutorial, code,
quiz, or gallery. Preserve labels and reuse the canonical section in cross-chapter links.

Parse the SVG as XML. Build the book with `~/.virtualenvs/jb2/bin/jupyter-book build --html`.
Verify the image loads at the intended heading and inspect it rendered at normal and
phone widths. Check cropped labels, overlaps, contrast, legibility, math agreement,
and light/dark backgrounds. Fix failures before reporting the page, heading and asset.
If rendering is unavailable, say which checks remain. Never publish as part of this skill.
