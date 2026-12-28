# diagram2code

**Turn a picture of a flowchart into code, and code back into a flowchart.**
Open a photo, a scan or a screenshot. Correct the diagram, and the Python, JavaScript or Mermaid code follows.

[![CI](https://github.com/Nimil785477/diagram2code/actions/workflows/ci.yml/badge.svg)](https://github.com/Nimil785477/diagram2code/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/diagram2code?color=2a5da8)](https://pypi.org/project/diagram2code/)
![Python 3.11 to 3.14](https://img.shields.io/badge/python-3.11%20to%203.14-2a5da8)
[![Licence: PolyForm Shield](https://img.shields.io/badge/licence-PolyForm%20Shield-16233b)](https://github.com/Nimil785477/diagram2code/blob/main/LICENSE)

[Try it in your browser](https://nimil785477.github.io/diagram2code/) · [Install it](#install) · [Examples](https://github.com/Nimil785477/diagram2code/blob/main/examples/README.md) ·
[Accuracy](#accuracy) · [Help](https://nimil785477.github.io/diagram2code/help.html) · [What comes next](https://github.com/Nimil785477/diagram2code/blob/main/ROADMAP.md)

![An order flowchart as a picture, and beside it the app with the same diagram and its Python code](https://raw.githubusercontent.com/Nimil785477/diagram2code/main/docs/images/overview.png)

At **In stock?**, Yes leads to Send parcel. No leads to Tell customer and back to Read basket. Both ways
are in the code. Look at [the picture](https://github.com/Nimil785477/diagram2code/blob/main/examples/orders.png) or
[the app in full size](https://raw.githubusercontent.com/Nimil785477/diagram2code/main/docs/images/web-app.png).

## Try it

**[Open the web app](https://nimil785477.github.io/diagram2code/)** and choose something under **Examples**, or drop your own picture.
Nothing has to be installed. The engine is loaded into your browser, about 30 MB on the first visit, and
your pictures stay on your device unless you agree to share them.

## Install

The installed app is faster, works without internet and adds a command line. You need Python 3.11 to
3.14.

```bash
pip install "diagram2code[ocr]"
diagram2code web
```

The app opens at `http://127.0.0.1:8765`. Press **Examples** to see it work. Without the app:

```bash
diagram2code orders.png --out outputs
```

To read the words in a picture, the installed version needs Tesseract. Without it, steps are numbered.

| System | Install Tesseract |
| --- | --- |
| Windows | [Installer by UB Mannheim](https://github.com/UB-Mannheim/tesseract/wiki) |
| macOS | `brew install tesseract` |
| Ubuntu, Debian | `sudo apt install tesseract-ocr` |

Does something not work? See [troubleshooting](https://github.com/Nimil785477/diagram2code/blob/main/docs/TROUBLESHOOTING.md).

## What you can do with it

- **Picture to code.** Every step becomes a function that returns the next step, so decisions and loops
  are kept
- **Code to diagram.** Edit the code and the diagram changes while you type
- **Correct it.** Lay the original picture under the diagram, rename steps, and change shapes, colours
  and arrows
- **Mermaid.** Paste a chart or a mermaid.live link, or turn a photo into Mermaid for your documentation
- **Test it.** The app runs the code, answers every question in every way and compares the steps with
  the diagram
- **Share it.** A link contains the diagram itself. Or save a PNG, an SVG or the code

[52 flowchart symbols and conventions](https://nimil785477.github.io/diagram2code/guide.html) are read, kept and drawn, from decisions and
databases to forks, notes and swimlanes.

## Accuracy

| Picture | Steps, F1 | Arrows, F1 | Whole chart right |
| --- | --- | --- | --- |
| Drawn on a computer, 435 pictures | 99.9% | 97.3% | 72.6% |
| Made by Mermaid with random links, 300 pictures | 97.9% | 87.7% | 48.3% |
| Drawn by hand, 44 full pages | 90.5% | 67.6% | 2.3% |

Read from the picture alone, on test pictures that were kept closed until the version was finished and then scored
once. F1 counts both what is missed and what is made up. The first row is the most favourable one, because many of these drawings were made for this
project. The second row is a style from outside. [How this was measured](https://github.com/Nimil785477/diagram2code/blob/main/docs/BENCHMARKS.md#the-numbers-in-the-readme).

So check the result, above all for drawings by hand:

- About one arrow in three is wrong or missing on hand-drawn pages, and crowded pages are the hardest
- Handwritten words are often misread, because Tesseract is made for print
- Without arrowheads the direction is a guess: down, or to the right
- diagram2code does not know what a step means. "Apply discount" becomes a function with that name, and
  you write what it does
- It reads code in its own style, and of Mermaid only flowcharts. It is not made for UML or BPMN

## Documentation

- [All documentation](https://github.com/Nimil785477/diagram2code/blob/main/docs/README.md), sorted by what you want to do
- [Command line](https://github.com/Nimil785477/diagram2code/blob/main/docs/CLI.md)
- [How the models work, with credits](https://github.com/Nimil785477/diagram2code/blob/main/docs/predictors/LEARNED.md)
- [Roadmap](https://github.com/Nimil785477/diagram2code/blob/main/ROADMAP.md) and [changelog](https://github.com/Nimil785477/diagram2code/blob/main/CHANGELOG.md)

## Feedback

A picture that is read wrongly helps most. The app asks once whether everything came out right, and you can
add a few words and a screenshot. If you agree, it also learns from what you make. You can delete all of it
later. [What is sent](https://nimil785477.github.io/diagram2code/privacy.html)

You can also [show it, ask something or suggest an idea](https://github.com/Nimil785477/diagram2code/issues/new/choose).
What you post or send is used to improve diagram2code, also to train it, so only post what you may share. Pull
requests are [not accepted for now](https://github.com/Nimil785477/diagram2code/blob/main/CONTRIBUTING.md). Security problems have
[a private way](https://github.com/Nimil785477/diagram2code/blob/main/SECURITY.md).

## Licence

Copyright © 2026 Kazi Samiul Islam.

The source is open to read, and free to use, also at work. You may not sell it, offer it as a service or
build a competing product with it, and you may not remove the author's name. The code and diagrams you
make with it are yours.

This is a summary of the [PolyForm Shield License 1.0.0](https://github.com/Nimil785477/diagram2code/blob/main/LICENSE). The
[notices](https://github.com/Nimil785477/diagram2code/blob/main/NOTICE.md) cover the name, earlier versions and work by others. For any other use,
ask in an [issue](https://github.com/Nimil785477/diagram2code/issues).
