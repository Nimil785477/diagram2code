# Roadmap

What we work on after version 0.2.1, in this order. There are no dates, because a step is finished when
it meets its condition and not before. Your [feedback](https://github.com/Nimil785477/diagram2code/issues/new/choose)
can change the order.

## Version 0.2.0: the web app (released)

Two panes, three languages, 52 symbols, code that is tested against its diagram, and a website that needs
no installation. The final test pictures, which nobody had looked at, were scored once and the result is in the
[benchmarks](docs/BENCHMARKS.md).

## Version 0.2.1: better reading, and editing in the diagram (released)

Charts from drawing programs, Mermaid charts and process charts are read far better. The original stands next to
the diagram, and steps, arrows, words and colours are changed or deleted where you click. Corrected symbols are
remembered on your own device.

## Version 0.3.0: hand-drawn arrows, and quick corrections

| What | Condition before it ships |
| --- | --- |
| Read more arrows on hand-drawn pages. Today F1 is 67.6% | At least 3 points better on pages by writers the models have never seen, with no loss on clean charts |
| Read published graphics as well as charts that were made for tests. Today about half of them are fully right | At least 65% of new ones, from sources that were never used |
| Point out the arrows that are uncertain, next to the place in the picture, so you check five instead of fifty | The arrows it points out contain more real mistakes than a random choice |
| Draw new arrows and move the ends of others in the diagram itself | One correction changes one arrow, and undo brings it back |
| TypeScript | The same tests that Python and JavaScript pass today |

## Later

- **One way to run code.** The command line writes a script that calls every step once. It gets the
  branching code of the web app as an option, once both pass the same tests
- **More languages.** Java, C# and Go are candidates. One at a time, and the one people ask for most first
- **Handwritten words.** Tesseract reads print. Handwriting needs something else that still runs on an
  ordinary computer
- **Browser extension.** Right-click a diagram on any page and open it in the app

## Not planned

- Accounts, or saving your diagrams on our side. Your pictures stay with you unless you decide to share them
- Large models that need a graphics card or a paid service
- UML and BPMN as if they were flowcharts. Their symbols mean other things

## How diagram2code learns

Everything that people share with us is used to improve it: pictures, corrections, reports and ideas. Every
example is checked by a person before a model is trained on it. A new model only replaces the old one if it
reads validation pictures better, and nothing that is shared ever becomes part of the final test.
