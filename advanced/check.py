"""Validate notebook structure and recorded measurements without downloading weights."""
import json
import math
from pathlib import Path
from statistics import mean, median

import nbformat

root = Path(__file__).resolve().parent
books = sorted(root.glob("*.ipynb"))
assert [p.name[:2] for p in books] == [f"{n:02}" for n in range(8, 15)]
for path in books:
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type == "code" and not cell.source.startswith("%pip "):
            compile(cell.source, str(path), "exec")
    data = root / "artifacts" / (path.stem + ".json")
    if not data.exists():
        print(path.stem, "code only")
        continue
    assert data.with_suffix(".svg").exists()
    result = json.loads(data.read_text())
    assert result["experiment"] == path.stem
    assert result["runs"]
    lengths = set()
    for run in result["runs"]:
        rows = run["samples"]
        assert rows and len(rows) == run["n"]
        lengths.add(len(rows))
        assert all(0 <= x["score"] <= 1 and math.isfinite(x["ms"]) and x["ms"] >= 0 for x in rows)
        assert math.isclose(run["score"], mean(float(x["score"]) for x in rows))
        assert math.isclose(run["median_ms"], median(x["ms"] for x in rows))
    assert len(lengths) == 1
    print(path.stem, len(result["runs"]), "conditions checked")
