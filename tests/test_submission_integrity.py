"""Offline source verification and narrowly scoped cleanup compatibility."""

import hashlib
import json
import pytest

from ccm.provenance import source_hash_matches
from scripts import fetch_original


def digest(content):
    return hashlib.sha256(content).hexdigest()


def original_fixture(root):
    source = root / "data/raw/sample.mat"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"original source")
    manifest = {
        "archive_sha256": fetch_original.SHA256,
        "archive_md5": fetch_original.MD5,
        "files": [
            {
                "path": "data/raw/sample.mat",
                "bytes": source.stat().st_size,
                "sha256": digest(source.read_bytes()),
            }
        ],
    }
    (root / fetch_original.MANIFEST).write_text(json.dumps(manifest))
    return source


def test_complete_sources_verify_without_network(tmp_path, monkeypatch):
    original_fixture(tmp_path)
    monkeypatch.setattr(fetch_original, "ROOT", tmp_path)
    monkeypatch.setattr("sys.argv", ["fetch_original.py"])

    def no_download(*args):
        raise AssertionError("Complete local sources must not access the network")

    monkeypatch.setattr(fetch_original.urllib.request, "urlretrieve", no_download)
    fetch_original.main()
    assert not (tmp_path / "data/raw/de_cothi_v1.zip").exists()


def test_missing_sources_and_changed_sources_are_distinct(tmp_path):
    source = original_fixture(tmp_path)
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="has changed"):
        fetch_original.verify_originals(tmp_path)
    source.unlink()
    assert fetch_original.verify_originals(tmp_path) == ["data/raw/sample.mat"]


def test_reviewed_source_pair_does_not_allow_future_edits(tmp_path):
    old, new = b"value=1\n", b"value = 1\n"
    source = tmp_path / "model.py"
    source.write_bytes(new)
    (tmp_path / "config").mkdir()
    manifest = {
        "files": {
            "model.py": {"recorded_sha256": digest(old), "current_sha256": digest(new)}
        }
    }
    (tmp_path / "config/source_hash_compatibility.json").write_text(
        json.dumps(manifest)
    )
    assert source_hash_matches("model.py", digest(old), root=tmp_path)
    source.write_bytes(b"value = 2\n")
    assert not source_hash_matches("model.py", digest(old), root=tmp_path)


def test_compatibility_cannot_authorize_checkpoint_changes(tmp_path):
    source = tmp_path / "model.json"
    source.write_bytes(b'{"value":2}')
    (tmp_path / "config").mkdir()
    old = digest(b'{"value":1}')
    (tmp_path / "config/source_hash_compatibility.json").write_text(
        json.dumps(
            {
                "files": {
                    "model.json": {
                        "recorded_sha256": old,
                        "current_sha256": digest(source.read_bytes()),
                    }
                }
            }
        )
    )
    assert not source_hash_matches("model.json", old, root=tmp_path)
    assert source_hash_matches("model.json", digest(source.read_bytes()), root=tmp_path)
