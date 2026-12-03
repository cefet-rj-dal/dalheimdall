"""Convert the Markdown notebook sources into rendered examples.

Executable jupytext Markdown files under ``notebooks/`` are run and exported to
the same relative location under ``examples/``. Binary outputs (plots, for
example) are written to ``fig/<notebook-name>/`` next to the rendered document,
and the code cells are also extracted into a plain script at
``python/<notebook-name>.py`` (the counterpart of the ``r/`` scripts that
``heimdall``'s ``conversor.R`` extracts with ``knitr::purl``).
README files are navigation sources and are copied without notebook execution.

Run from any working directory::

    python notebooks/conversor.py
    python notebooks/conversor.py detection/error-based
    python notebooks/conversor.py detection/error-based/dfr_ddm.md
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import io
import re
import shutil
import sys
import warnings
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit

import jupytext
import matplotlib
from nbconvert import MarkdownExporter
from nbformat.v4 import new_output

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "notebooks"
OUT_DIR = ROOT / "examples"
KERNEL = "python3"
TIMEOUT = 300

SETUP_CODE = (
    "import sys\n"
    f"sys.path.insert(0, {str(ROOT / 'src')!r})\n"
    "import pandas as pd\n"
    "pd.set_option('display.max_columns', None)\n"
    "pd.set_option('display.width', 1000)"
)

MARKDOWN_LINK = re.compile(r"!?\[[^]]*]\(([^)]+)\)")


def _strip_html_outputs(nb) -> None:
    """Prefer stable plain-text tables over verbose HTML representations."""
    for cell in nb.cells:
        for output in cell.get("outputs", []):
            data = output.get("data")
            if data and "text/html" in data:
                del data["text/html"]


def _safe_output_path(document_dir: Path, resource_name: str) -> Path:
    """Resolve an nbconvert resource without allowing it outside examples/."""
    normalized = resource_name.replace("\\", "/")
    target = (document_dir / Path(*PurePosixPath(normalized).parts)).resolve()
    examples_root = OUT_DIR.resolve()
    if target != examples_root and examples_root not in target.parents:
        raise ValueError(f"Unsafe generated resource path: {resource_name}")
    return target


def _execute_in_process(nb) -> None:
    """Execute code cells in-process and capture stdout and matplotlib figures."""
    src_path = str(ROOT / "src")
    if src_path not in sys.path:
        sys.path.insert(0, src_path)
    namespace: dict[str, object] = {"__name__": "__main__"}
    exec(SETUP_CODE, namespace)  # noqa: S102
    plt.close("all")
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), warnings.catch_warnings():
            # ``plt.show()`` keeps the plain scripts interactive; under Agg it only warns.
            warnings.filterwarnings("ignore", message=".*non-interactive.*")
            exec(cell.source, namespace)  # noqa: S102
        outputs = []
        out_text = buf.getvalue()
        if out_text:
            outputs.append(new_output(output_type="stream", name="stdout", text=out_text))
        for fignum in plt.get_fignums():
            fig = plt.figure(fignum)
            img_buf = io.BytesIO()
            fig.savefig(img_buf, format="png", dpi=110, bbox_inches="tight")
            b64 = base64.b64encode(img_buf.getvalue()).decode("ascii")
            outputs.append(new_output(output_type="display_data", data={"image/png": b64}))
        plt.close("all")
        cell.outputs = outputs


def _write_rendered_notebook(src: Path, out: Path) -> None:
    nb = jupytext.read(src)
    _execute_in_process(nb)
    _strip_html_outputs(nb)

    figure_rel = PurePosixPath("fig", src.stem).as_posix()
    body, resources = MarkdownExporter().from_notebook_node(
        nb, resources={"output_files_dir": figure_rel}
    )
    figure_dir = out.parent / "fig" / src.stem
    if figure_dir.exists():
        shutil.rmtree(figure_dir)

    for name, data in resources.get("outputs", {}).items():
        normalized_name = name.replace("\\", "/")
        body = body.replace(name, normalized_name)
        resource = _safe_output_path(out.parent, normalized_name)
        resource.parent.mkdir(parents=True, exist_ok=True)
        resource.write_bytes(data)

    out.write_text(body, encoding="utf-8", newline="\n")
    _write_script(nb, out.parent / "python" / f"{src.stem}.py")


def _write_script(nb, script: Path) -> None:
    """Extract the code cells into a plain Python script (mirror of ``knitr::purl``)."""
    chunks = [cell.source.strip("\n") for cell in nb.cells if cell.cell_type == "code"]
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text("\n\n".join(chunks) + "\n", encoding="utf-8", newline="\n")


def build_one(src: Path) -> Path:
    """Build one executable notebook or copy one README navigation source."""
    rel = src.relative_to(SRC_DIR)
    out = OUT_DIR / rel
    out.parent.mkdir(parents=True, exist_ok=True)

    if src.name.casefold() == "readme.md":
        shutil.copyfile(src, out)
    else:
        _write_rendered_notebook(src, out)
    return out


def _selection(value: str | None) -> Path:
    selected = (SRC_DIR / value).resolve() if value else SRC_DIR.resolve()
    source_root = SRC_DIR.resolve()
    if selected != source_root and source_root not in selected.parents:
        raise ValueError(f"Selection must stay under {SRC_DIR}: {value}")
    return selected


def discover_sources(selection: str | None = None) -> list[Path]:
    """Return Markdown sources in deterministic order, including READMEs."""
    selected = _selection(selection)
    if selected.is_dir():
        return sorted(selected.rglob("*.md"))
    if selected.is_file() and selected.suffix.casefold() == ".md":
        return [selected]
    return []


def _local_target(document: Path, raw_target: str) -> Path | None:
    target = raw_target.strip().split(maxsplit=1)[0].strip("<>")
    parsed = urlsplit(target)
    if parsed.scheme or parsed.netloc or not parsed.path:
        return None
    path = unquote(parsed.path)
    if path.startswith("/examples/"):
        return ROOT / path.lstrip("/")
    if path.startswith("/"):
        return None
    return document.parent / Path(*PurePosixPath(path).parts)


def validate_links(documents: list[Path]) -> list[str]:
    """Report broken local Markdown links in generated documents."""
    broken: list[str] = []
    for document in documents:
        text = document.read_text(encoding="utf-8")
        for match in MARKDOWN_LINK.finditer(text):
            target = _local_target(document, match.group(1))
            if target is not None and not target.exists():
                broken.append(
                    f"{document.relative_to(ROOT).as_posix()} -> {match.group(1)}"
                )
    return broken


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "selection",
        nargs="?",
        help="file or directory relative to notebooks/ (default: all)",
    )
    args = parser.parse_args(argv)

    try:
        sources = discover_sources(args.selection)
    except ValueError as exc:
        parser.error(str(exc))

    if not sources:
        print(f"No Markdown notebook sources found for {args.selection or 'notebooks/'}")
        return 0

    built: list[Path] = []
    failed: list[tuple[Path, Exception]] = []
    for src in sources:
        try:
            out = build_one(src)
            built.append(out)
            action = "COPY" if src.name.casefold() == "readme.md" else "OK  "
            print(f"{action} {src.relative_to(ROOT)} -> {out.relative_to(ROOT)}")
        except Exception as exc:  # noqa: BLE001
            failed.append((src, exc))
            print(f"FAIL {src.relative_to(ROOT)}: {type(exc).__name__}: {exc}")

    broken = validate_links(built)
    for item in broken:
        print(f"LINK {item}")

    if failed or broken:
        print(
            f"\nConversion finished with {len(failed)} failed notebook(s) "
            f"and {len(broken)} broken local link(s)."
        )
        return 1

    print(f"\n{len(built)} Markdown file(s) generated successfully; local links are valid.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
