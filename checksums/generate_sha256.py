#!/usr/bin/env python3
"""Generate checksums/SHA256SUMS.txt for all non-README files in data/ and outputs/."""
import hashlib
import pathlib

entries = []
for folder in ("data", "outputs"):
    root = pathlib.Path(folder)
    if not root.exists():
        continue
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name != "README.md":
            h = hashlib.sha256()
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            entries.append(f"{h.hexdigest()}  {p.as_posix()}")

out_path = pathlib.Path("checksums/SHA256SUMS.txt")
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_bytes(("\n".join(entries) + ("\n" if entries else "")).encode("utf-8"))
print(f"Wrote {len(entries)} SHA-256 entries to {out_path}")
