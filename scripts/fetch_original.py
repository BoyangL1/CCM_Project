"""Verify local originals, or fetch missing files from the immutable Zenodo v1 release.

A complete checkout is verified offline. Downloads use a temporary directory;
the extracted source files and their checksum manifest are the retained record.
Existing source files are never overwritten when their bytes differ.
"""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
URL = "https://zenodo.org/records/6734981/files/willdecothi/Predictive-maps-in-rats-and-humans-v1.zip?download=1"
MD5 = "114cac09a20457d301d568ee91e06a20"
SHA256 = "a516ea64206f08367fb02d31464b0b9c46436565f1f085a3493d44172514fac4"
MANIFEST = Path("data/raw/manifest.json")


def digest(path, algorithm="sha256"):
    """Hash a file without loading the whole archive into memory."""
    checksum = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def verify_originals(root=ROOT):
    """Return missing paths; reject changed bytes or an unexpected manifest."""
    manifest_path = root / MANIFEST
    if not manifest_path.exists():
        return [str(MANIFEST)]
    manifest = json.loads(manifest_path.read_text())
    if (
        manifest.get("archive_sha256") != SHA256
        or manifest.get("archive_md5") != MD5
        or not manifest.get("files")
    ):
        raise ValueError("Expected the recorded Zenodo v1 source manifest")
    missing = []
    for entry in manifest["files"]:
        relative = PurePosixPath(entry["path"])
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or not (
                relative.parts[:2] == ("data", "raw")
                or relative.parts[:1] == ("original_code",)
            )
        ):
            raise ValueError("Unsafe source path in manifest")
        source = root / relative
        if not source.exists():
            missing.append(str(relative))
        elif (
            source.stat().st_size != entry["bytes"] or digest(source) != entry["sha256"]
        ):
            raise ValueError(f"Original file has changed: {relative}")
    return missing


def extract_originals(archive, root=ROOT):
    """Extract verified release bytes, retaining original archive subpaths."""
    if digest(archive, "md5") != MD5 or digest(archive) != SHA256:
        raise ValueError("Archive checksum differs from Zenodo v1; refusing extraction")
    files = []
    with zipfile.ZipFile(archive) as source:
        for info in source.infolist():
            if info.is_dir():
                continue
            relative = PurePosixPath(info.filename)
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or len(relative.parts) < 2
            ):
                raise ValueError("Unsafe archive path")
            relative = Path(*relative.parts[1:])
            if relative.name in {".DS_Store", ".gitattributes"}:
                continue
            folder = "data/raw" if relative.suffix == ".mat" else "original_code"
            destination = root / folder / relative
            content = source.read(info)
            if destination.exists() and destination.read_bytes() != content:
                raise ValueError(
                    f"Original file has changed: {destination.relative_to(root)}"
                )
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(content)
            files.append(
                {
                    "path": str(destination.relative_to(root)),
                    "archive_path": info.filename,
                    "bytes": len(content),
                    "sha256": hashlib.sha256(content).hexdigest(),
                }
            )
    manifest = {
        "doi": "10.5281/zenodo.6734981",
        "version": "v1",
        "commit_prefix": "0d1d4b3",
        "url": URL,
        "archive_md5": MD5,
        "archive_sha256": SHA256,
        "files": files,
    }
    manifest_path = root / MANIFEST
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Check extracted source hashes without network access or writes",
    )
    args = parser.parse_args()
    try:
        missing = verify_originals(ROOT)
        if not missing:
            print("Verified all extracted originals offline; no download needed.")
            return
        if args.verify_only:
            raise ValueError(
                f"Missing {len(missing)} source paths; run without --verify-only to fetch"
            )
        # Reuse an existing download if present, but do not create a persistent cache.
        existing_archive = ROOT / "data/raw/de_cothi_v1.zip"
        with tempfile.TemporaryDirectory(prefix="ccm_source_") as temporary:
            archive = existing_archive
            if not archive.exists():
                archive = Path(temporary) / "release.zip"
                urllib.request.urlretrieve(URL, archive)
            count = extract_originals(archive, ROOT)
        print(f"Verified and extracted {count} original files (unchanged bytes).")
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        parser.exit(1, f"Source verification failed: {error}\n")


if __name__ == "__main__":
    main()
