"""Refresh the embedded Colab bundle from the inputs verified by preflight."""
import base64
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
DESIGN = Path("experiments/5_validation_design.json")


def package():
    files = {Path(p) for p in json.loads((ROOT / DESIGN).read_bytes())["inputs"]}
    files.update([DESIGN, Path("experiments/5_heldout_validation.md"), Path("requirements.txt"),
                  Path("LICENSE"), Path("data/prompts/canonical/discovery.jsonl")])
    for folder in ("src", "data/scripts"):
        files.update(p.relative_to(ROOT) for p in (ROOT / folder).rglob("*.py"))
    buffer = io.BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        for name in sorted(files):
            archive.write(ROOT / name, str(name))
    notebook = ROOT / "experiments/5_heldout_validation.ipynb"
    document = json.loads(notebook.read_text())
    cell, = (c for c in document["cells"] if "colab-bundle" in c["metadata"].get("tags", []))
    cell["source"] = ["#@title Load bundled Experiment 5 files\n",
                      "BUNDLE_B64 = " + repr(base64.b64encode(buffer.getvalue()).decode("ascii"))]
    notebook.write_text(json.dumps(document, indent=1, ensure_ascii=False) + "\n")
    return notebook


if __name__ == "__main__":
    print(package())
