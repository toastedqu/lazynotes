# Lazynotes

Write a reference handbook, not a tutorial.
Support ML research engineering interviews and independent study of artificial superintelligence and artificial consciousness.
Make each concept easy to scan. Do not remove reasoning to shorten the text.

Before you write, read the closest example:

- `nlp/infer/dec.md`: Compare Top-k, Top-p and Min-p with the same example.
- `nlp/transformer.md#architecture`: Show how the parts connect. Keep details in cards.
- `nlp/post/rl.md#setup`: Introduce a shared example without an illustration.

## Organize the handbook

- Keep the existing subject, chapter, and page hierarchy in `myst.yml`.
- Use MyST, Jupyter Book, and GitHub Pages.
- Exclude `real/` from handbook changes.
- Start each page with the main concept. Put each prerequisite before the concept that uses it.
- Connect concepts through the problem that one concept leaves for the next.
- Link related concepts at the point of use. Link directly to the applicable section, including across chapters.
- Use the same example and notation for related concepts. Make each section clear when the reader opens it directly.

## Write each concept

Use this order: **heading → optional illustration and caption → What → Why → How → optional cards**.

Use the concept name as the heading.
Add an illustration only if it explains a relationship, comparison or change better than the text or math alone.
Do not illustrate a heading just because it starts a page or group. For example, skip RL, Setup, Algorithms and Practice in `nlp/post/rl.md`.
Put the main illustration before **What**. Without one, start with **What**.
For illustrations, use `handbook-figure`. If unavailable, read `.github/skills/handbook-figure/SKILL.md`.
Follow the user's instructions for `/handbook-figure`.

Use these green labels:

1. `` {span .concept-label}`What:` `` Define the concept. State what distinguishes it from related concepts.
2. `` {span .concept-label}`Why:` `` State the problem. Explain why the concept helps.
3. `` {span .concept-label}`How:` `` Explain the mechanism. Include the math where it applies.

- Use additional images to show a sequence of changes. Put each image beside the explanation it supports.
- Prefer lists to long paragraphs or a series of paragraphs. Keep a short definition or a single thought in prose.
- Use unordered bullets for points of equal importance, including causes, effects, properties and comparisons.
- Use numbered bullets for a progression, calculation or procedure.
- Start a bullet with the point itself. A heading or bold label is optional.
- Use natural sentences. Keep the reasoning that connects each step.
- For mathematical concepts, prefer equations to long verbal explanations. Define each symbol at first use.
- Keep essential equations visible. Do not use a separate **Math** card.
- Do not include code sections.

## Format the page

- Use **bold** for important distinctions. Reserve bold red for critical points: `` {span .critical}`Text` ``.
- Use green text for the three labels. Do not add other text highlight colors.
- Leave a clear gap between the main caption and **What**. Use `handbook.css` for this space.
- Put `&nbsp;` on a separate line between sections. Leave one blank line before and after it.
- Do not use horizontal rules or heading borders.

## Use MyST cards

Put **all cards together at the end of the concept**. Collapse every card by default. Do not use `:open:`.
Finish the main explanation, examples and essential equations before the first card.
After a card, put only another card, the section separator or the end of the page.

Use only the cards the concept needs. Keep this order:

1. **Table** — `:::{dropdown} Table · Title`
2. **Q&A** — `:::{note} Q&A` (blue, no subtitle)
3. **Derivation** — `:::{tip} Derivation · Title` (green)

For `note` and `tip`, put `:class: dropdown` on the next line. Leave a blank line before the body. End each card with `:::`.

- Put all interview questions for one concept in **one Q&A card**. Put each question in bold on its own line. Give the answer below it.
- Ask what an ML research engineer must reason through beyond What, Why and How. Use a concrete failure, changed assumption, calculation or design trade-off.
- Do not repeat the main explanation as a question. Omit the card if no useful follow-up remains.
- In a derivation, number the mathematical steps. Explain each non-obvious transition.

## Check each concept

- Read the section without the preceding text. Define any missing terms.
- Close all cards. Check that the explanation is complete. Define each symbol before its first use in the text.
- Check card placement, order and initial state. Check that the concept has at most one Q&A card.
- Compare the example, equation and any figure. Use the same values and symbols for the same quantities.
- Follow each related link. Check that it opens the intended section.

## Review factual accuracy

Before you finish each round of handbook content changes, delegate a read-only review to a sub-agent.

1. Select the strongest available model from a different provider. Specify the model when you start the sub-agent.
2. Give the reviewer the changed sections, figures, notation, and necessary context.
3. Limit file access to the changed handbook files and `references.bib`. Exclude `real/`.
4. Tell the reviewer to check equations, derivations, dimensions, indices, and numerical examples.
5. Tell the reviewer to verify claims, figures, and citations against primary sources. Permit web searches.
6. Request only factual errors, their evidence, and the correct fixes. Exclude style and formatting comments.
7. Check each finding independently. Use the math or the primary source. Correct confirmed errors.
8. Report accepted fixes, reasons for rejected findings, and unresolved issues. If no cross-provider review was possible, say so.
