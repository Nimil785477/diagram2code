# Flowchart symbols: what is read, kept and drawn

The list follows the 52 terms of the project's flowchart guide, which builds on ISO 5807, common
drawing programs and Mermaid. "Name in code" is the word after `@` in the comments of Python and
JavaScript code. Mermaid uses its own shapes.

## Read from a picture, kept in code and drawn again (36)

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
| Flowline | an arrow |
| Curved arrow, Elbow | `curved`, `elbow` |
| Loop-back | an arrow to an earlier step |
| Branch label | the condition, or a comment after `return` |
| Crossing without connection | followed straight on |

On charts that were not used for training, 95 percent of these symbols are found and named
correctly in clean exports, and 85 percent in generated sketches. Real handwriting is harder.

## Partly (6)

| Term | What happens |
| --- | --- |
| Fork, Join | `bar` can be written and drawn. In a picture the bar is not recognised |
| Dashed association | `dashed` can be written and drawn. Dashed lines are not read reliably |
| Two-way link | becomes two arrows |
| Junction dot | the lines are followed, the dot itself is not kept |
| Offline storage | read as `merge`, which has the same outline |

## Not yet (10)

Parallel mode, magnetic tape reel, line jump, communication link, control transfer, annotation,
omission, swimlane, group and legend. They are ignored or can be mistaken for steps.
