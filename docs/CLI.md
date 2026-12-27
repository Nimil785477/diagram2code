# Command line

Everything the command line tool does. For most people the [web app](../README.md) is easier.

> **The generated script does not branch.** `generated_program.py` calls every step once, in order. The
> decisions and loops of the picture are in `graph.json`, but the script does not follow them. For code that
> does, use the web app.

## Convert a picture

```bash
diagram2code diagram.png --out outputs
```

Try it with the picture in this repository, `examples/simple/simple.png`.

## Test code against a chart

```bash
diagram2code check chart.png
diagram2code check chart.png --code flow.py
```

The first writes code for the picture in every language and tests it. The second tests a file of your
own. The chart can also be a `.mmd`, `.py` or `.js` file.

Python and JavaScript are run, in a process of their own. Every question in the chart is answered in
every way, and the steps that the code takes are compared with a walk through the chart. Mermaid does
not run, so its arrows are compared. JavaScript needs Node.js.

```
python: the code matches the flowchart (6 steps, 6 arrows, 2 runs along 6 arrows)
```

If something differs, the report says which step or arrow, and the command ends with exit code 1. The
code is run on your computer, so only test files that you trust.

## Generated files

After a normal run with `--out outputs`:

| File                   | Description                          |
| ---------------------- | ------------------------------------ |
| `preprocessed.png`     | Binary image used for detection      |
| `debug_nodes.png`      | Detected rectangles overlay          |
| `debug_arrows.png`     | Detected arrows overlay (if enabled) |
| `graph.json`           | Graph structure (nodes + edges)      |
| `render_graph.py`      | Script to visualize the graph        |
| `generated_program.py` | Generated executable Python program  |

## Inspect the detected graph

You can inspect the detected nodes, edges, and labels using `--print-graph`.

```bash
diagram2code diagram.png --out outputs --print-graph
```
This will:
- run the full detection pipeline
- write all normal output files
- print a human-readable graph summary to the console

Example Output:
```
Graph summary
Labels source: none
Nodes: 4
  - id=0 bbox=(40, 40, 76, 76) label=''
Edges: 4
  - 0 -> 1
```
### Dry run
If you only want to inspect the result without writing any files, use:
```
diagram2code diagram.png --dry-run --print-graph
```

In dry-run mode:
- detection still runs fully
- no files are written
- OCR does not write labels.json
- export bundles are not created

## Labels
You can provide custom labels for nodes using a JSON file

Example labels.json
```
{
  "0": "Step_1_Load_Data",
  "1": "Step_2_Train_Model"
}
```
Run with labels
```
python -m diagram2code.cli diagram.png --out outputs --labels labels.json
```
The exported program will then use labeled function names (sanitized into valid Python identifiers).

### Label resolution order (important)

When multiple label sources are possible, `diagram2code` resolves labels in the following priority order:

1. **Explicit labels file**
   ```bash
   diagram2code diagram.png --labels labels.json
   ```
2. **Auto-detect `labels.json` inside export directory**
   ```bash
   diagram2code diagram.png --export export_out
   ```
   If `export_out/labels.json` exists, it is automatically loaded.
3. **OCR extraction**
   ```bash
   diagram2code diagram.png --extract-labels
   ```
4. **Fallback**
   - If none of the above are provided, nodes have empty label
   The active source is shown when using --print-graph:
   ```bash
   Labels source: auto (export_out/labels.json)
   ```

### Generate a labels template (no OCR)
If you want to label nodes manually, generate a template file:

```bash
diagram2code path/to/diagram.png --out outputs --labels-template
```

## Export bundle
The **--export** flag creates a self-contained runnable bundle (easy to share). If `labels.json` exists inside the export directory, it will be automatically used on subsequent runs.

```
python -m diagram2code.cli diagram.png --out outputs --export export_bundle
```

When using --export, the following files are copied:
```
export_bundle/
├── generated_program.py
├── graph.json
├── labels.json            (if provided)
├── debug_nodes.png        (if exists)
├── debug_arrows.png       (if exists)
├── render_graph.py        (if exists)
├── run.ps1
├── run.sh
└── README_EXPORT.md
```
Running the exported bundle

Windows (PowerShell):
```
cd export_bundle
.\run.ps1
```
Linux/macOS:
```
cd export_bundle
bash run.sh
```
or directly:
```
python generated_program.py
```

## More examples
Basic run (writes outputs to `outputs/`):
```bash
python -m diagram2code path/to/image.png
```
Export a runnable bundle:
```bash
python -m diagram2code path/to/image.png --export out
```
Render the detected graph (top-down layout):
```bash
python -m diagram2code path/to/image.png --export out --render-graph --render-layout topdown
```
Render the graph as SVG:
```bash
python -m diagram2code path/to/image.png --export out --render-graph --render-format svg
```
Run without writing debug artifacts:
```bash
python -m diagram2code path/to/image.png --no-debug
```
