# diagram2code

Turn a picture of a flowchart into code, and code back into a flowchart.

[![CI](https://github.com/Nimil785477/diagram2code/actions/workflows/ci.yml/badge.svg)](https://github.com/Nimil785477/diagram2code/actions/workflows/ci.yml)
![Python 3.11 to 3.13](https://img.shields.io/badge/python-3.11%20to%203.13-2a5da8)
[![Licence: PolyForm Shield](https://img.shields.io/badge/licence-PolyForm%20Shield-16233b)](https://github.com/Nimil785477/diagram2code/blob/main/LICENSE)

![The web app: a coloured flowchart on the left and the Python code made from it on the right](https://raw.githubusercontent.com/Nimil785477/diagram2code/main/docs/images/web-app.png)

Open a picture on the left and get code on the right. Change the code and the diagram follows. Change
the diagram and the code follows.

[Quick start](#quick-start) · [Features](#features) · [What it reads](#what-it-reads) ·
[Documentation](#documentation) · [Licence](#licence)

## Quick start

You need Python 3.11, 3.12 or 3.13 and Git.

```bash
pip install "diagram2code[ocr] @ git+https://github.com/Nimil785477/diagram2code.git"
diagram2code web
```

The app opens in your browser. Press **Try an example**, or open
[this picture](https://github.com/Nimil785477/diagram2code/blob/main/examples/orders.png).

To read the text in a picture, also install Tesseract. Without it, steps are numbered.

| System | Install Tesseract |
| --- | --- |
| Windows | [Installer by UB Mannheim](https://github.com/UB-Mannheim/tesseract/wiki) |
| macOS | `brew install tesseract` |
| Ubuntu, Debian | `sudo apt install tesseract-ocr` |

The web app is not in version 0.1.8 on PyPI. It comes with version 0.2.0.

## Features

- **Pictures to code.** Open, drop or paste a picture. Every step becomes a function that returns the
  next step, so decisions and loops are kept
- **Code to diagram.** Edit the code and see the diagram change while you type
- **Three languages.** Python, JavaScript and Mermaid. Mermaid charts and mermaid.live links can be
  pasted
- **The look stays.** Symbols, colours, curved and square arrows, notes, groups and lanes are kept.
  Click a step or an arrow to change it
- **Tested code.** Press **Test code**, and the app runs the code and compares every way through it
  with the diagram
- **Private.** It runs on your own computer. Pictures and code are not uploaded
- **No graphics card needed.** The models are small, run on the processor and give the same result
  every time

| | Python | JavaScript | Mermaid |
| --- | --- | --- | --- |
| Picture to code | Yes | Yes | Yes |
| Code to diagram | Yes | Yes | Yes |
| Shapes and colours | in comments | in comments | built in, some need Mermaid 11.3 |
| Positions of steps | only in the app | only in the app | only in the app |

Python and JavaScript have no words for shapes and colours. They are kept in comments that do not
change what the code does, and that you can edit:

```python
# @data fill=#dae8fc stroke=#4a78b5
def read_order(ctx):
    """Read order"""
    return check_stock  # next day @curved @dashed stroke=#b85450
```

To test code against a picture without the app:

```bash
diagram2code check chart.png --code flow.py
```

## What it reads

| Picture | Steps found | Arrows found |
| --- | --- | --- |
| Drawn on a computer | 99.9% | 97.1% |
| Drawn by hand | 89.2% | 66.7% |

These are F1 scores on validation pictures that were not used for training, read from the picture
alone. Symbols from decisions and databases to forks, notes and swimlanes are recognised. See
[all symbols](https://github.com/Nimil785477/diagram2code/blob/main/docs/FLOWCHART_COVERAGE.md).

Check the result, above all for pictures drawn by hand:

- About one arrow in three is wrong or missing on hand-drawn pages, and crowded pages are the hardest
- Handwritten words are often misread, because Tesseract is made for print
- In charts without arrowheads the direction is a guess: down, or to the right. Loops may be turned around
- Block arrows, arrows drawn through a third box and arrows that share a stretch are not read reliably
- The app reads code written in its own style: a step is a function that takes `ctx` and returns the
  next step
- Of Mermaid, only flowcharts are read. Icons are skipped
- It is not made for UML or BPMN

## Documentation

- [Command line](https://github.com/Nimil785477/diagram2code/blob/main/docs/CLI.md): convert pictures without the app, use your own labels, export
- [Flowchart symbols](https://github.com/Nimil785477/diagram2code/blob/main/docs/FLOWCHART_COVERAGE.md): what is read, kept and drawn
- [Datasets, predictors and benchmarks](https://github.com/Nimil785477/diagram2code/blob/main/docs/BENCHMARKS.md): measure how well pictures are read
- [How the models work, with credits](https://github.com/Nimil785477/diagram2code/blob/main/docs/predictors/LEARNED.md)
- [Changelog](https://github.com/Nimil785477/diagram2code/blob/main/CHANGELOG.md)

## Help and ideas

Report a problem or suggest something in
[issues](https://github.com/Nimil785477/diagram2code/issues). A picture that is read wrongly helps
most, if you may share it. Pull requests are
[not accepted for now](https://github.com/Nimil785477/diagram2code/blob/main/CONTRIBUTING.md).

## Licence

Copyright © 2026 Kazi Samiul Islam.

The source is open to read, and free to use, also at work. You may not sell it, offer it as a
service or build a competing product with it, and you may not remove the author's name. The code and diagrams you
make with it are yours.

This is a summary of the [PolyForm Shield License 1.0.0](https://github.com/Nimil785477/diagram2code/blob/main/LICENSE).
The [notices](https://github.com/Nimil785477/diagram2code/blob/main/NOTICE.md) cover the name, earlier
versions and work by others. For any other use, ask in an
[issue](https://github.com/Nimil785477/diagram2code/issues).
