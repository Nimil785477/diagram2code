# Flowchart symbols: what is read, kept and drawn

All 52 terms of the project's flowchart guide, which builds on ISO 5807, common drawing programs and
Mermaid. Each one is read from a picture, kept in the code and drawn again. "Name in code" is the word after `@` in the comments of Python and
JavaScript code. Mermaid uses its own shapes.

## Symbols

| Term | Name in code |
| --- | --- |
| Start, End | `terminator`, `oval` |
| Process | `process` (left out, it is the usual shape) |
| Input / output | `data` |
| Decision | `decision` (left out for steps with several ways out) |
| Predefined process | `subroutine` |
| Preparation | `preparation` |
| Manual operation | `manual` |
| Delay | `delay` |
| Alternate process | `round` |
| Loop limit, opening and closing | `loop-start`, `loop-end` |
| Manual input | `input` |
| Display | `display` |
| Document, Multiple documents | `document`, `documents` |
| Punched card, Punched paper tape | `card`, `tape` |
| Sort, Collate, Merge, Extract | `sort`, `collate`, `merge`, `extract` |
| Stored data | `store` |
| Database | `database` |
| Internal storage | `memory` |
| Direct-access storage | `disk` |
| On-page connector, Off-page connector | `circle`, `offpage` |
| Summing junction, Logical OR | `sum`, `or` |
| Fork, Join | `bar` |
| Parallel mode | `parallel` |
| Magnetic tape | `reel` |
| Offline storage | `offline` |
| Control transfer | `transfer` |
| Junction | `dot` |

## Arrows

| Term | In code, after `return` |
| --- | --- |
| Flowline | an arrow |
| Curved arrow, Elbow | `@curved`, `@elbow` |
| Dashed association | `@dashed` between two steps, or the line to a note |
| Communication link | `@zigzag` |
| Line jump | `@jump` |
| Crossing without connection | followed straight on |
| Two-way link | two arrows |
| Loop-back | an arrow to an earlier step |
| Branch label | the condition, or a comment |
| Omission | `@omitted`, drawn as three dots |
| On-page and off-page connectors | the two with the same letter are joined with `@continued` |

## Around the steps

| Term | In code |
| --- | --- |
| Annotation | `# @note Count it twice` above a step |
| Group | `# @group Billing: check, pay` at the top |
| Swimlane | `# @lane Sales: order, ship` at the top |
| Legend | `# @key Dashed is optional` at the top. It is not a step |

Mermaid writes groups and lanes as `subgraph` and notes as a `comment` shape. What Mermaid has no
word for is kept in `%%` comments.

## Forks and joins

A bar starts all of its branches: `return [pack, invoice]`. So does another symbol with several ways
out, if it is not a decision and has no text on them. A bar with several arrows into it waits for all
of them. If a branch was never started, the join goes on when nothing else is left to do. Without a
bar, branches that meet do not wait, and the step after them runs once for each.

## How well they are read

Measured on 416 validation drawings of the guide's terms, half clean and half sketched by a program.
They were not used for training, but the training drawings come from the same generator, so expect
less on charts in another style.

| | |
| --- | --- |
| Drawings with every step and arrow right | 414 of 416 |
| The same for longer charts with nested decisions, retries and joins | 295 of 312 |
| Symbols named correctly | 99.7%, and 98.4% in the longer charts |

For 104 of these drawings the code was also run and compared with the reference chart. It took the right
steps for 103 of them. Real handwriting is much harder: about one arrow in three is wrong or missing.

## Limits

- Bars, dots and parallel lines are only read on clean pictures. On photos, only long bars are
- A legend is recognised but not applied. If a chart gives a symbol its own meaning, that is not used
- Offline storage without the line across it looks just like merge, and is read as `merge`
- Lanes need lines that run along the whole chart
