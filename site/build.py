# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

"""
Build the website: the web app, the help pages and the engine, as files without a server.

    python site/build.py

The parts by others are fetched once into site/.cache. Each has a fixed version and a fixed hash,
and a file that differs stops the build. The website itself fetches nothing from other hosts.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
PACKAGE = HERE.parent / "src" / "diagram2code"
CACHE = HERE / ".cache"

_PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/"
_NUMPY = "numpy-2.4.6-cp314-cp314-pyemscripten_2026_0_wasm32.whl"
_OPENCV = "opencv_python-4.11.0.86-cp314-cp314-pyemscripten_2026_0_wasm32.whl"
# (address, sha256, {file inside: name on the website}). Without files, it is one file itself.
PARTS: list[tuple[str, str, dict[str, str]]] = [
    (
        "https://registry.npmjs.org/pyodide/-/pyodide-314.0.8.tgz",
        "9a52704e0ae5b07aaacb8e4fed9f1658e8024694a078695ea45ac79dee4cefcb",
        {
            f"package/{name}": name
            for name in (
                "pyodide.mjs",
                "pyodide.asm.mjs",
                "pyodide.asm.wasm",
                "pyodide-lock.json",
                "python_stdlib.zip",
            )
        },
    ),
    (
        _PYODIDE + _NUMPY,
        "a292c1f5d7d8a2208cd5e94fc467604c131cabcd2fc14fed6eefde121e7fabdf",
        {},
    ),
    (
        _PYODIDE + _OPENCV,
        "469a8ba6758ec4e0bce12436da977a1db3a953e320927c3f55ca6233a5d20acf",
        {},
    ),
    (
        "https://registry.npmjs.org/tesseract-wasm/-/tesseract-wasm-0.11.0.tgz",
        "0d1b399a55028330a3779c331725993ad727db219b9112a899e7bf215ca55014",
        {
            "package/dist/lib.js": "tesseract.js",
            "package/dist/tesseract-core.wasm": "tesseract.wasm",
        },
    ),
    (
        "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/4.1.0/eng.traineddata",
        "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2",
        {},
    ),
]
_CREDITS = """The engine of diagram2code runs in your browser with these parts by others.

Pyodide 314.0.8, MPL 2.0, https://github.com/pyodide/pyodide
Python 3.14, PSF License, https://www.python.org
NumPy 2.4.6, BSD 3-Clause, https://github.com/numpy/numpy
OpenCV 4.11.0.86, Apache 2.0, https://github.com/opencv/opencv-python
Tesseract 5, Apache 2.0, https://github.com/tesseract-ocr/tesseract
tesseract-wasm 0.11.0, BSD 2-Clause, https://github.com/robertknight/tesseract-wasm
English text model (tessdata_fast 4.1.0), Apache 2.0, https://github.com/tesseract-ocr/tessdata_fast

They are used unchanged. The rest of this website is
Copyright (c) 2026 Kazi Samiul Islam, PolyForm Shield License 1.0.0:
https://github.com/Nimil785477/diagram2code/blob/main/LICENSE
"""
# What the engine does not need in a browser.
_LEFT_OUT = ("web/static/", "datasets/examples/", "benchmark/", "web/server.py", "__pycache__")


def fetch(address: str, sha256: str, cache: Path) -> bytes:
    """A file with exactly this content, from the cache or the internet."""
    kept = cache / address.rpartition("/")[2]
    data = kept.read_bytes() if kept.is_file() else b""
    if hashlib.sha256(data).hexdigest() != sha256:
        print(f"Fetching {address}")
        with urllib.request.urlopen(address, timeout=120) as answer:
            data = answer.read()
        found = hashlib.sha256(data).hexdigest()
        if found != sha256:
            raise SystemExit(f"{address} is not the file that was checked.\n{found}")
        cache.mkdir(parents=True, exist_ok=True)
        kept.write_bytes(data)
    return data


def engine_files(cache: Path) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for address, sha256, inside in PARTS:
        data = fetch(address, sha256, cache)
        if not inside:
            files[address.rpartition("/")[2]] = data
            continue
        with tarfile.open(fileobj=io.BytesIO(data)) as package:
            for path, name in inside.items():
                part = package.extractfile(path)
                assert part is not None
                files[name] = part.read()
    files["diagram2code.zip"] = _package()
    files["CREDITS.txt"] = _CREDITS.encode()
    return files


def _package() -> bytes:
    """The engine of diagram2code itself. The same input always gives the same file."""
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as package:
        for path in sorted(PACKAGE.rglob("*")):
            name = path.relative_to(PACKAGE).as_posix()
            if path.is_file() and not any(part in name for part in _LEFT_OUT):
                entry = zipfile.ZipInfo(f"diagram2code/{name}", (2026, 1, 1, 0, 0, 0))
                entry.compress_type = zipfile.ZIP_DEFLATED
                package.writestr(entry, path.read_bytes())
    return packed.getvalue()


def build(out: Path, cache: Path = CACHE) -> None:
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(PACKAGE / "web" / "static", out)
    shutil.copy(HERE / "engine.js", out / "engine.js")
    for proof in HERE.glob("google*.html"):  # shows Google who owns the website
        shutil.copy(proof, out)
    engine = out / "engine"
    engine.mkdir()
    files = engine_files(cache)
    for name, data in files.items():
        (engine / name).write_bytes(data)
    shutil.copy(HERE / "worker.js", engine / "worker.js")
    whole = hashlib.sha256()
    for name in sorted(files):
        whole.update(files[name])
    whole.update((HERE / "worker.js").read_bytes())
    parts = f"export const SIZE = {sum(map(len, files.values()))};\n"
    parts += f'export const STORE = "diagram2code-{whole.hexdigest()[:12]}";\n'
    (engine / "parts.js").write_text(parts, encoding="utf-8")
    (out / ".nojekyll").touch()
    size = sum(path.stat().st_size for path in out.rglob("*") if path.is_file())
    print(f"{out}: {size / 1e6:.1f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().partition("\n")[0])
    parser.add_argument("--out", type=Path, default=HERE.parent / "dist" / "site")
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    build(args.out, args.cache)


if __name__ == "__main__":
    main()
