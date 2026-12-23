# Lazynotes

## Scope

- Write a public STEM reference handbook. Do not write a tutorial.
- Support machine learning research engineering interviews and independent study of artificial superintelligence and artificial consciousness.
- Design for readers with ADHD. Make each concept easy to find, scan, and resume.
- Give accuracy and completeness first priority. Then minimize text.
- Keep necessary assumptions, reasoning, calculations, and limitations.
- Exclude personal notes, study queues, progress tracking, and tutoring sessions.
- Do not read or change `real/`. Exclude it from all searches and bulk operations.
- Change only the requested content. Preserve unrelated work.

## Language

- Use ASD-STE100 style. Use short sentences, common words, and precise technical terms.
- Use the active voice. Use the imperative for instructions and procedures.
- Limit instructions to 20 words per sentence. Limit descriptions to 25 words per sentence.
- State one idea per sentence. Use one term for each concept.
- Expand unfamiliar abbreviations at first use.
- Use familiar symbols instead of words when the meaning is clear.
- Use arrows for transitions and cause and effect. Use equations for mathematical relationships.
- Split long chains into steps. Keep the reason for each non-obvious step.
- Use numbered lists for sequences. Use unordered lists for parallel facts.
- Use one sentence per list item. Add a second sentence only to preserve a necessary connection.
- Nest lists to show dependencies. Indent each level with four spaces.
- Use bold for key distinctions. Do not add decorative symbols or text colors.
- Remove filler, repetition, hedging, and commentary about the writing process.
- State the conditions and limits of a claim. Distinguish facts, hypotheses, predictions, and measurements.

## Page structure

- Use MyST Markdown and Jupyter Book 2.
- Preserve the subject, chapter, and page hierarchy in `myst.yml`.
- Register new pages under `project.toc`. Keep inactive sections inactive.
- Preserve page metadata, heading labels, and incoming links.
- Find the existing definition before adding a concept. Extend it or link to it.
- Use one page title. Use concept names as headings.
- Organize headings as a tree. Put each prerequisite before the concepts that use it.
- Keep variants under their parent concept. Do not split pages without a request.
- For a complete page, cover the standard concepts and the prerequisites for independent study.
- Connect concepts through the problem that remains unsolved.
- Link directly to the relevant heading. Use relative paths for links between pages.
- Put `&nbsp;` on a separate line between sections. Leave a blank line on each side.
- Do not use horizontal rules or heading borders.

### Parent concepts

- Treat each heading with child headings as a parent. Apply this rule to the page title.
- Define the parent in one short sentence.
- Add one short sentence about its purpose only if necessary.
- Do not add labels, tabs, cards, or figures to a parent.
- Move technical details to the applicable leaf. Keep shared mechanisms in a separate leaf when necessary.

### Notations

- Put `Notations:` immediately after the page description.
- Use a visible unordered list. Include only symbols that multiple concepts use.
- Omit the list if no concepts share notation.
- Define each symbol before first use. Give each symbol one meaning within its scope.
- Keep local definitions in the applicable tab. Do not repeat shared definitions.
- Do not add notation override notices.
- Use the same symbols, units, and values across related concepts, equations, and figures.

## Leaf concepts

- Treat a heading without child headings as a leaf.
- Give each leaf one independent MyST `{tab-set}`. Use `{tab-item}` for each tab.
- Use this order: **Insight**, **Math**, **Q&A**, **Example**.
- Always include **Insight**. Select it by default.
- Include each other tab only when it adds relevant information.
- Keep tab selections independent. Do not synchronize tabs.
- Align tabs beside the concept name when space permits. Keep the standard active underline.
- Keep tab content free of borders, outlines, and shadows. Use `handbook.css` for layout.
- Use bold text for section titles inside tabs. Do not add headings to the page outline.
- Put comparisons in the applicable tab. Do not add separate cards, code sections, or executable cells.

### Insight

- Use **What**:, **Why**:, and **How**: in this order.
- Start each label in a separate paragraph. Never put a label in a list.
- **What**: Define the concept in exactly one sentence. State its distinguishing feature.
- **Why**: State the problem and the reason for the concept.
- **How**: Describe the mechanism from input to result.
- For **Why** and **How**, use one sentence when sufficient.
- For longer answers, put the list below the label. Number consecutive steps. Use bullets for parallel facts.
- Make the mechanism clear without requiring another tab.

### Math

- Start with one sentence about what the calculation determines and why it matters.
- Use these bold labels in order: **Notations**, **Definitions**, **Assumptions**, **Equations**, **Derivations**.
- Omit sections that do not apply. Keep each label on a separate line.
- Define local symbols, dimensions, indices, units, and valid ranges.
- Use bullets for definitions and assumptions. State when each result applies.
- Introduce each equation by its purpose. Explain what the result means for the concept.
- Number derivation steps. State the reason for each non-obvious transformation.
- Explain the mechanism before introducing an analogy. Put optional background in **Q&A**.
- Use inline math for short expressions. Put display equations between `$$` delimiters.
- Leave a blank line before and after each display equation.

### Q&A

- Put **Pros** first and **Cons** second when applicable. Put both before any questions.
- State the conditions that determine each benefit or cost.
- Ask about the current concept. Cover changed assumptions, failure cases, and design trade-offs.
- Italicize each question on a separate line. Put the answer below it.
- Put **Related topics** last when applicable.
- Use unordered lists for benefits, costs, and related topics. Nest supporting details under the applicable point.
- Link related concepts to their handbook sections.
- Do not repeat information from other tabs.

### Example

- Make the example understandable without the other tabs.
- State the starting conditions and the goal. Trace one concrete case to the final result.
- Explain each decision in words. Show what changes, why it changes, and how it affects the next step.
- Use concise, complete sentences. Do not replace explanations with symbols or chains of arrows.
- Explain what the result shows. Keep necessary reasoning even when it requires another step.
- Reuse the same case across related concepts. Change only the variables under comparison.
- Use a figure when it shows a relationship, comparison, or change more clearly than text.
- Use the `handbook-figure` skill for illustration work. Specify the start of this tab as the placement.
- Put the main figure and caption first. Do not put them before **What**.
- Use an original, self-contained SVG. Include descriptive alternative text and a caption that states the result.
- Put additional figures beside the steps they support.
- Number consecutive steps. Use bullets for alternatives. Do not add section titles.
- Include only the calculations needed to follow the case.

## Sources

- Link to primary sources or official documentation at the claim. Do not add a **References** section or tab.
- Reuse existing keys in `references.bib` for MyST citations.
- Check the title, author order, year, and venue before adding a bibliography entry.
- Do not invent sources, citation keys, or results.

## Verification

1. Read each changed concept from its heading. Check that the reader can understand it without earlier sections.
2. Check claims against primary sources. State material disagreements. Omit claims that you cannot verify.
3. Recalculate numerical results. Check equations, assumptions, dimensions, units, indices, and limiting cases.
4. Compare each figure with the text and calculations. Parse each changed SVG as XML.
5. Build the HTML with `~/.virtualenvs/jb2/bin/jupyter-book build --html`. Do not edit `_build/`.
6. Check the page outline, tab order, default selection, list structure, links, and citations.
7. Inspect the rendered page at desktop and phone widths in light and dark modes.
8. Correct errors introduced by the changes. Do not publish without an explicit request.

## Independent factual review

1. Request a read-only review after each round of handbook content changes.
2. Select the strongest available model from a different provider. Specify the model when you start the reviewer.
3. Supply the changed sections, figures, notation, and necessary context.
4. Limit file access to the changed handbook files and `references.bib`. Exclude `real/`.
5. Permit web searches. Require primary sources for claims, figures, and citations.
6. Require checks of equations, derivations, dimensions, indices, and numerical results.
7. Request only factual errors, supporting evidence, and corrections.
8. Verify each finding independently. Correct confirmed errors.
9. Report accepted corrections, reasons for rejected findings, and unresolved issues.
10. State when a review by another provider was not possible.
