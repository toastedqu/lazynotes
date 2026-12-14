# Lazynotes

Write a reference handbook, not a tutorial. Use `nlp/infer/dec.md` as the example.
Support ML research engineering interviews and independent study of artificial superintelligence and artificial consciousness.
Keep the content necessary for understanding. Do not remove reasoning to shorten the text.

## Organize the handbook

- Keep the existing subject, chapter, and page hierarchy in `myst.yml`.
- Use MyST, Jupyter Book, and GitHub Pages.
- Exclude `real/` from handbook changes.
- Start each page with the main concept. Put each prerequisite before the concept that uses it.
- Connect concepts through the problem that one concept leaves for the next.
- Link related concepts at the point of use. Link directly to the applicable section, including across chapters.
- Use the same example and notation for related concepts. Make each section clear when the reader opens it directly.

## Write each concept

Use the concept name as the heading. Use these three green labels in this order:

1. `` {span .concept-label}`What:` `` Define the concept. State what distinguishes it from related concepts.
2. `` {span .concept-label}`Why:` `` State the problem. Explain why the concept helps.
3. `` {span .concept-label}`How:` `` Explain the mechanism. Include the math where it applies.

- Use the `handbook-figure` skill for each concept. Follow the user's custom instructions for `/handbook-figure`.
- Give each concept an illustration. Put the main illustration after **What**.
- Use additional images to show a sequence of changes. Put each image beside the explanation it supports.
- Use natural sentences and short paragraphs.
- Use bullets for comparisons and numbered steps for procedures when they improve clarity.
- For mathematical concepts, prefer equations to long verbal explanations. Define each symbol at first use.
- Keep essential equations visible. Do not use a separate **Math** card.
- Do not include code sections.

## Format the page

- Use **bold** for important distinctions. Reserve bold red for critical points: `` {span .critical}`Text` ``.
- Use green only for the three labels. Do not add other text highlight colors.
- Put `&nbsp;` on a separate line between sections. Leave one blank line before and after it.
- Do not use horizontal rules or heading borders.

## Use MyST dropdowns

- **Derivation:** Keep the card closed. Show the mathematical steps in order. Explain each non-obvious transition.
- **Table:** Set `:open:`. Keep the table visible until the reader closes it.
- **Q&A:** Include the answer in What, Why, or How when it fits.
  Otherwise, use a closed card only for an important question about that concept.
