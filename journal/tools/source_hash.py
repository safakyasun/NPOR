"""Print the source hash that the trained models store (source_tree_sha256).

Same algorithm as engines/dg_npor/run_atlas_jetset_por.py::workspace_source_sha256,
without importing the package. Usage: python source_hash.py PATH/TO/DG-NPOR/engines/dg_npor
"""
import hashlib, sys
from pathlib import Path
root = Path(sys.argv[1])
d = hashlib.sha256()
paths = list((root / "src").rglob("*.py")) + list((root / "examples").rglob("*.py")) + list(root.glob("*.py"))
for p in sorted(set(paths), key=lambda q: str(q.relative_to(root))):
    d.update(str(p.relative_to(root)).replace("\\", "/").encode()); d.update(b"\0")
    d.update(p.read_bytes()); d.update(b"\0")
print(d.hexdigest())
