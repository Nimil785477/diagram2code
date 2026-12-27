# Troubleshooting

## Installing

**`diagram2code web` is an unknown command.** You have version 0.1.8, which has no web app. Check with
`pip show diagram2code`, then install the [preview](../README.md#install) in the same Python environment.

**`pip` finds no matching version.** diagram2code needs Python 3.11, 3.12 or 3.13. Check with
`python --version`.

**`git` is not recognised.** The preview is installed from GitHub, which needs [Git](https://git-scm.com).
Open a new terminal after you install it.

**The command `diagram2code` is not found after installing.** Use `python -m diagram2code web`.

## Reading words

**Steps are called Step 1, Step 2.** Their words were not read. Check these three:

```powershell
tesseract --version
pip show pytesseract
$env:TESSERACT_CMD
```

If the first command is unknown, install [Tesseract](../README.md#install) and open a new terminal. If the
second shows nothing, run `pip install pytesseract`. If Tesseract is in an unusual folder, set
`TESSERACT_CMD` to the full path of `tesseract.exe`.

**Words are wrong.** Tesseract is made for printed English. Use a larger picture, or double-click the step
and type its name.

## Reading pictures

**"No boxes found".** The steps need an outline or a fill. Cut the picture down to the chart, take it with
more light, or draw faint lines again.

**Arrows are missing or turned around.** Turn on **Show the original picture** and compare. Crowded drawings,
lines without arrowheads and lines that share a stretch are the hard cases. Correct the arrow in the code.
In Mermaid that is one short line.

**A photo of a screen has stripes.** Take a screenshot instead.

## The app

**The page does not open.** Look at the address in the terminal. If port 8765 is taken, another one is used.

**It says that the app has stopped.** The terminal was closed. Run `diagram2code web` again and reload the
page. Your last versions are under **History**.

**The website stays at "Getting ready".** The first visit loads about 30 MB. A firewall or a browser extension
may block it, and old browsers cannot run it. Update the browser or install the app.

**JavaScript is not run by Test code.** The installed app needs Node.js for that. The website only compares
JavaScript.

## Still stuck?

[Ask or report it](https://github.com/Nimil785477/diagram2code/issues/new/choose). Say which system and
version you use, what you expected and what happened. The command `diagram2code --version` shows the version.
