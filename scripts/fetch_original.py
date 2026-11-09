"""Fetch and verify the immutable paper-associated Zenodo v1 archive."""
from pathlib import Path, PurePosixPath
import hashlib
import json
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
URL = "https://zenodo.org/records/6734981/files/willdecothi/Predictive-maps-in-rats-and-humans-v1.zip?download=1"
MD5 = "114cac09a20457d301d568ee91e06a20"


def main():
    archive = ROOT / "data/raw/de_cothi_v1.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        urllib.request.urlretrieve(URL, archive)
    if hashlib.md5(archive.read_bytes()).hexdigest() != MD5:
        raise RuntimeError("Archive checksum differs from Zenodo v1; refusing extraction")
    files = []
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            rel = PurePosixPath(info.filename)
            if ".." in rel.parts or rel.is_absolute():
                raise RuntimeError("Unsafe archive path")
            rel = Path(*rel.parts[1:])
            if rel.name in {".DS_Store", ".gitattributes"}:
                continue
            dest = ROOT / ("data/raw" if rel.suffix == ".mat" else "original_code") / rel
            content = z.read(info)
            if dest.exists() and dest.read_bytes() != content:
                raise RuntimeError(f"Original file has changed: {dest}")
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(content)
            files.append({"path": str(dest.relative_to(ROOT)), "archive_path": info.filename,
                          "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()})
    manifest = {"doi": "10.5281/zenodo.6734981", "version": "v1", "commit_prefix": "0d1d4b3",
                "url": URL, "archive_md5": MD5,
                "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(), "files": files}
    (ROOT / "data/raw/manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Verified and extracted {len(files)} original files (unchanged bytes).")


if __name__ == "__main__":
    main()
