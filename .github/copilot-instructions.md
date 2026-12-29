# Lazynotes

## Scope

- Write a public STEM reference handbook. Do not write tutorials or personal notes.
- Support machine learning interviews and independent study of artificial intelligence and artificial consciousness.
- Apply the requested scope to each concept. Cover both goals by default.
- For interviews, cover standard questions, design choices, trade-offs, and failure cases.
- For independent study, include prerequisites, assumptions, derivations, limits, and links to related concepts.
- Preserve accuracy and completeness. Then minimize text.
- Change only the requested content. Preserve unrelated work.
- Do not read or change `real/`. Exclude it from searches and bulk operations.

## Language

- Use ASD-STE100 style. Use common words and precise technical terms.
- Use one term for each concept. Use a pronoun only when its meaning is clear.
- Use the active voice. Use the imperative for instructions and procedures.
- Limit instructions to 20 words per sentence. Limit descriptions to 25 words per sentence.
- Give the answer first. State one idea per bullet.
- Use short phrases when they preserve the full meaning.
- Use familiar symbols for relationships. Use arrows for transitions and cause and effect.
- Split long chains into steps. Explain each non-obvious step.
- Number consecutive steps. Use unordered lists for parallel facts.
- Indent each list level with four spaces. Do not use tabs for indentation.
- Keep a nested bullet only if merging it into its parent removes information.
- Use bold for labels, defined terms, and named mechanisms.
- Remove filler, repetition, hedging, and commentary about the writing process.
- State conditions and uncertainty directly. Distinguish facts, hypotheses, predictions, and measurements.

## Pages

1. Find the existing definition. Extend it or link to its heading with a relative path.
2. Place new concepts beside related concepts. Put prerequisites before the concepts that use them.
3. For a complete page, include standard concepts and the prerequisites for independent study.
4. Register new pages under `project.toc` in `myst.yml`. Keep inactive sections inactive.
5. Preserve existing metadata, heading labels, and incoming links.

Start each new STEM page with this MyST front matter:

```yaml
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
```

- Use one `#` title. Limit the optional scope statement to three lines.
- Use `##` for topic groups or top-level concepts, `###` for concepts, and `####` for variants.
- Define a group with `- **What**:` if the group names a concept.
- Leave an organizational heading empty.
- Separate sibling concepts with `&nbsp;` on its own line. Leave a blank line on each side.
- Do not use horizontal rules or heading borders.

## Concept bullets

Use this order below each concept heading:

```markdown
### <Concept>
- **Name**: <Full expansion>
- **What**: <Distinguishing feature>
- **Why**: <Problem or motivation>
- **How**:
    1. <First step>
    2. <Next step and result>
```

- **Name**: Expand all-capital initialisms and mixed-case acronyms with non-obvious expansions. Omit this bullet for ordinary names.
- **What**: Define every concept with the shortest accurate phrase. Keep each condition that changes the meaning.
- **Why**: State the problem first. Give the motivation if no specific problem applies. Omit only if neither applies.
- **How**: Explain the mechanism from input to result. Omit only if the concept has no mechanism.
- Use bold sublabels for distinct processes, such as **Training** and **Inference**.
- Keep the mechanism clear without the optional blocks. Do not repeat equations or evaluations here.
- Use only these four top-level labels. Do not replace the bullets with tabs.
- Use `handbook-figure` when a figure explains a relationship more clearly than text.
- Put the main figure and caption before the bullet list. Include alternative text and state the result in the caption.

## Optional blocks

Add each applicable block after the bullets in this order. Omit empty blocks.
Use the directive shown below. Add `:class: dropdown` to each directive except `{dropdown}`.
Do not add Code cards or executable cells.

1. `{note} Math`: State the equations and their conditions.
2. `{tip} Derivation`: Number the steps. Give the reason for each non-obvious transformation.
3. `{note} Example`: Trace one concrete case from its starting conditions to the result. Explain what the result shows.
4. `{dropdown} Table: <Name>`: Compare variants or properties. Align columns left. Define table-specific notation below the table.
5. `{attention} Q&A`: Cover benefits, costs, assumptions, design choices, failure cases, and related concepts.

Italicize each Q&A question on a separate line. Leave a blank line before the answer.
Use bullets for answers. Separate question and answer pairs with a blank line.
Put *Pros?* and *Cons?* first when applicable. State the conditions for each benefit and cost.

## Notation

- Follow the global notation in `intro.md`.
- Put a visible `Notations:` list after the page title and scope statement, before the first separator.
- Include only symbols that multiple concepts share. Omit the list if no symbols qualify.
- Define local symbols in the Math block under `Notations:`. Omit inherited definitions.
- Use one symbol per bullet. Specify dimensions, indices, units, and valid ranges.
- State each local change to an inherited meaning. Use the narrowest definition in its scope.
- Map conflicting source notation to handbook notation. Use the same symbols in figures, equations, and examples.

## Math blocks

Group local notation in this order: `IO:`, `Params:`, `Hyperparams:`, `Misc:`. Omit empty groups.
Select the body labels by concept:

- Module or layer: `Forward:`, `Backward:`.
- Model: `Model:`, `Inference:`, `Training:`.
- Algorithm: `Process:` with numbered steps, then `Objective:`.
- Definition: Give the definition, then list its properties.

State assumptions before using them. Define new quantities immediately below the equation that introduces them.
Use `$...$` for inline math. Put display equations between `$$` delimiters with blank lines before and after.
Align each display with its list content. Use `align*` for multiple lines and `cases` for piecewise definitions.
Use Vector and Tensor tabs only for parallel formulations of the same module.
Link to the applicable evaluation section instead of adding metrics to the Math block.

## Sources

1. Check recent methods, empirical results, numerical defaults, and disputed claims against primary sources.
2. State material disagreements directly. Omit claims that you cannot verify.
3. Search `references.bib` for the work. Reuse its key.
4. Verify the title, author order, year, and venue before adding an entry to the matching subject group.
5. Use lowercase `<firstauthorsurname><year><firsttitleword>` for papers. Use a short topical key for books and notes.
6. Put `` {cite:p}`key` `` at the end of **Name** or, without **Name**, at the end of **What**.
7. Cite the concept once. Cite a different source at the specific empirical claim it supports.
8. Use `` {cite:t}`key` `` for textual attribution. Do not add a page-level references section.

## Verification

1. Read each changed concept from its heading. Check the definition, mechanism, assumptions, and limits.
2. Recalculate examples. Check derivations, dimensions, indices, units, and limiting cases.
3. Parse changed SVG files as XML. Compare figures with the text and calculations.
4. Build with `~/.virtualenvs/jb2/bin/jupyter-book build --html`. Do not edit `_build/`.
5. Use only `~/.virtualenvs/jb2` for Jupyter Book. Do not install packages without an explicit request.
6. Check headings, lists, collapsed blocks, links, citations, and equations at desktop and phone widths in both themes.
7. Fix errors introduced by the changes. Publish only on explicit request.

## Independent factual review

1. Request a read-only review after each round of handbook content changes.
2. Select the strongest available model from a different provider. Specify the model when starting the review.
3. Supply the changed sections, figures, notation, and necessary context.
4. Limit file access to changed handbook files and `references.bib`. Exclude `real/`.
5. Permit web searches. Require primary sources for factual claims, figures, and citations.
6. Request checks of equations, derivations, dimensions, indices, and numerical results.
7. Request only factual errors, evidence, and corrections.
8. Verify each finding independently. Correct confirmed errors.
9. Report accepted corrections, rejected findings with reasons, and unresolved issues.
10. State when a review by another provider was not possible.
