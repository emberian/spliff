"""Regenerate the local descriptor manifest after a successful Lean emission."""
import hashlib
from pathlib import Path

root = Path(__file__).resolve().parent / "cones"
lines = []
for path in sorted(root.glob("*.cone")):
    data = path.read_bytes()
    lines.append(f"{path.name}\t{len(data)}\t{hashlib.sha256(data).hexdigest()}\n")
(root / "cones.sha256").write_text("".join(lines))
