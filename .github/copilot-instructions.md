# Lazynotes

Write for one ML engineer who may be learning this particular idea for the first time.
The book serves two pursuits: engineering interviews and independent research into
intelligence and consciousness. Never require an interview angle on a research question,
or infer consciousness from competence. Do not treat an unfinished personal draft as a syllabus.

## Boundaries

- Leave `real/` and its navigation alone unless the owner explicitly requests otherwise.
  Never apply the study conventions there. Exclude it from searches and bulk operations.
- `myst.yml` defines the live book. Unlisted notes are migration material, not a second
  library to publish, index, or link to. Do not mass-convert them.
- Use MyST, `book-theme`, and GitHub Pages. Use `~/.virtualenvs/jb2/bin/jupyter-book`
  only for formatting and preview. No package installs, executed cells, or external
  rendering services. Do not edit generated `_build/` files. Do not publish without permission.

## Design the lesson before writing it

1. Choose a question with a payoff. Name the tempting wrong answer and the new case
   the reader should be able to solve. Search the active lessons for a reusable example.
2. Sketch the smallest picture that distinguishes the answers. Every lesson needs a
   teaching visual near the start. Draw actual states, not boxes named after the subject.
   Keep position, labels, units and color meanings stable. Label changes in words or
   shapes too. Prefer local, editable SVG with useful alt text. Check it at phone width.
3. Work one case in plain sentences. Explain each unfamiliar term when it first earns
   its place. Carry the same objects through the picture, reasoning, equation and code.
   Show the non-obvious step. Use descriptive headings as places to resume.
4. Let the reader make a prediction before revealing the answer. Explain why a plausible
   alternative fails. Only hide feedback or genuinely optional detail. No mandatory
   sequence of labels, notation inventory, code block, word limit or coverage quota.
5. Give one useful next question. For quick recall, link from `interview.md` to the
   exact explanation with an explicit MyST label. Test transfer there, not recognition.
   For research, separate observation, competing explanations, a discriminating intervention,
   and what even a positive result could not establish. Label toy examples as such.

## Check before handing off

- Verify claims with original papers or implementation docs. Reuse `references.bib` keys.
  Cite near the relevant claim. Check equations, examples, shapes and counterexamples
  independently. Never invent data. Preserve uncertainty where evidence is contested.
- Register pages in `myst.yml`. Run `~/.virtualenvs/jb2/bin/jupyter-book build --html`.
  Check links, citations, figures and interactions in the rendered site at desktop and
  phone widths. Respect the repository subpath used by Pages.
- Have a different provider review the changed study material for correctness and for
  the first step a newcomer could not infer. Limit access to changed study files,
  `references.bib` and public primary sources. Never include personal notes.
  Resolve substantive findings against evidence. A review is not proof of learning.
- Stop at the requested slice. The reader's ability to solve a changed case after a
  delay matters more than the number of pages written.
