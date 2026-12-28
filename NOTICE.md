# Notices

diagram2code is made by Kazi Samiul Islam ([Nimil785477](https://github.com/Nimil785477)).

## Licence

Required Notice: Copyright (c) 2026 Kazi Samiul Islam (https://github.com/Nimil785477/diagram2code)

The code and the bundled models are under the [PolyForm Shield License 1.0.0](LICENSE). If this summary
and the licence differ, the licence counts.

| | |
| --- | --- |
| Use it, also at work and in a business | Yes |
| Change it for your own use | Yes |
| Share copies or changed versions that do not compete with diagram2code | Yes, with the licence and the notice above |
| Sell it, offer it as a service or build a product that competes with diagram2code, also for free | No |
| Remove the notice above or present diagram2code as your own work | No |

For anything else, ask for permission by opening an
[issue](https://github.com/Nimil785477/diagram2code/issues).

## What you make is yours

Kazi Samiul Islam claims no rights in your pictures, or in the code, charts and graphs that
diagram2code makes from them. You may use and sell those as you like, also the parts of generated
files that come from diagram2code's own templates.

## Name and logo

The licence covers the software, not its name or logo. Do not use the name diagram2code, its logo, or
anything that is easily confused with them, for another product. Do not suggest that Kazi Samiul Islam
made or approves of a changed version.

This project has had its name since December 2025. It is not connected to diagram2code.com or to other
projects with the same name.

## Earlier versions

Copies that were published under the MIT License, up to version 0.1.8 on PyPI and in the history of
the repository, stay under that licence. Everything newer is under the licence above.

## Material by others

The bundled models were fitted partly on:

- hdBPMN, pages drawn by hand, by Bernhard Schäfer, Han van der Aa, Henrik Leopold and Heiner
  Stuckenschmidt, https://github.com/dwslab/hdBPMN, under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Pages were resized, cut into regions and
  redrawn, and their annotations were converted
- Mermaid test files, https://github.com/mermaid-js/mermaid, MIT License, Copyright (c) 2014 - 2026
  Knut Sveidqvist
- NAS-Bench-101 by Chris Ying et al., https://github.com/google-research/nasbench, as new drawings of
  its cell graphs

One hdBPMN page is included as an example, cropped and made smaller: `web/static/example-paper.jpg`. The
other pictures are not included. [How they were used](https://github.com/Nimil785477/diagram2code/blob/main/docs/predictors/LEARNED.md).

The engine of the website uses these parts unchanged. They keep their own licences:

| Part | Licence |
| --- | --- |
| [Pyodide](https://github.com/pyodide/pyodide) and Python | MPL-2.0, PSF |
| NumPy and OpenCV, as built by Pyodide | BSD-3-Clause, Apache-2.0 |
| [Tesseract](https://github.com/tesseract-ocr/tesseract) and its [English text model](https://github.com/tesseract-ocr/tessdata_fast) | Apache-2.0 |
| [tesseract-wasm](https://github.com/robertknight/tesseract-wasm) | BSD-2-Clause |

These packages are installed next to diagram2code and keep their own licences:

| Package | Licence | Needed for |
| --- | --- | --- |
| opencv-python | Apache-2.0 (its wheels also carry FFmpeg and Qt, LGPL) | reading pictures |
| numpy | BSD-3-Clause | reading pictures |
| pillow | MIT-CMU | drawing sample diagrams |
| matplotlib | Matplotlib licence, based on the PSF licence | `--render-graph` |
| networkx | BSD-3-Clause | `--render-graph` |
| platformdirs | MIT | finding the cache folder |
| pytesseract, optional | Apache-2.0 | reading text |
| huggingface_hub, optional | Apache-2.0 | downloading datasets |
