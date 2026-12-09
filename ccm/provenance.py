"""Recognize explicitly reviewed source cleanups without weakening data checks.

Archived protocols retain the hashes of the code that produced their results.
The compatibility record allows only listed old/current Python-file hash pairs;
any later edit, or any data/checkpoint change, still fails verification.
"""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def source_hash_matches(path, recorded_hash, *, root=ROOT):
    """Check exact bytes first, then an explicitly reviewed source-only mapping."""
    root = Path(root).resolve()
    source = (root / path).resolve()
    try:
        relative = source.relative_to(root).as_posix()
    except ValueError:
        return False
    if not source.is_file():
        return False
    current = hashlib.sha256(source.read_bytes()).hexdigest()
    if current == recorded_hash:
        return True
    manifest = root / "config/source_hash_compatibility.json"
    if source.suffix != ".py" or not manifest.exists():
        return False
    record = json.loads(manifest.read_text()).get("files", {}).get(relative, {})
    return (
        record.get("recorded_sha256") == recorded_hash
        and record.get("current_sha256") == current
    )
