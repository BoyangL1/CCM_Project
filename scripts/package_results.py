"""Pack, restore and verify the one result CSV too large for ordinary GitHub files.

Only the explicitly declared file below is managed. Analysis outputs and their
provenance hashes are left unchanged; the manifest records exact CSV bytes.
"""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path("config/result_archives.json")
FILES = (
    (
        "phase_05_memory_decay/results/memory_decay_simulation.csv",
        "phase_05_memory_decay/results/memory_decay_simulation.csv.gz",
    ),
)
CHUNK_BYTES = 1024 * 1024
COMPRESSION_LEVEL = 9


def stream_digest(stream, output=None):
    digest = hashlib.sha256()
    size = 0
    while block := stream.read(CHUNK_BYTES):
        digest.update(block)
        size += len(block)
        if output is not None:
            output.write(block)
    return size, digest.hexdigest()


def file_digest(path):
    with path.open("rb") as stream:
        return stream_digest(stream)


def check_digest(actual, entry, kind):
    expected = entry[f"{kind}_bytes"], entry[f"{kind}_sha256"]
    if actual != expected:
        raise ValueError(f"Size or SHA-256 mismatch for {entry[kind]}")


def temporary_file(destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    return descriptor, Path(name)


def save_manifest(root, manifest):
    destination = root / MANIFEST
    descriptor, temporary = temporary_file(destination)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as output:
            json.dump(manifest, output, indent=2, sort_keys=True)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def pack(root):
    entries = []
    for source_name, archive_name in FILES:
        source, archive = root / source_name, root / archive_name
        initial = source.stat()
        descriptor, temporary = temporary_file(archive)
        try:
            with source.open("rb") as raw, os.fdopen(descriptor, "wb") as output:
                # No path or timestamp enters the gzip header.
                with gzip.GzipFile(
                    filename="",
                    mode="wb",
                    fileobj=output,
                    compresslevel=COMPRESSION_LEVEL,
                    mtime=0,
                ) as compressed:
                    source_size, source_sha = stream_digest(raw, compressed)
                output.flush()
                os.fsync(output.fileno())
            current = source.stat()
            fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns")
            if (
                any(
                    getattr(initial, field) != getattr(current, field)
                    for field in fields
                )
                or source_size != initial.st_size
            ):
                raise ValueError(f"Source changed during packaging: {source_name}")
            archive_size, archive_sha = file_digest(temporary)
            entry = dict(
                source=source_name,
                archive=archive_name,
                source_bytes=source_size,
                source_sha256=source_sha,
                archive_bytes=archive_size,
                archive_sha256=archive_sha,
            )
            os.replace(temporary, archive)
            entries.append(entry)
        finally:
            temporary.unlink(missing_ok=True)
    manifest = dict(
        version=1,
        compression=dict(format="gzip", level=COMPRESSION_LEVEL, mtime=0, filename=""),
        archives=entries,
    )
    save_manifest(root, manifest)
    return entries


def load_entries(root):
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    entries = manifest.get("archives")
    if (
        manifest.get("version") != 1
        or not isinstance(entries, list)
        or len(entries) != len(FILES)
    ):
        raise ValueError("Unsupported result archive manifest")
    for entry, (source, archive) in zip(entries, FILES):
        if (
            not isinstance(entry, dict)
            or entry.get("source") != source
            or entry.get("archive") != archive
        ):
            raise ValueError(
                "Manifest paths do not match the explicitly supported result file"
            )
        for kind in ("source", "archive"):
            size, digest = entry.get(f"{kind}_bytes"), entry.get(f"{kind}_sha256")
            if (
                type(size) is not int
                or size < 0
                or not isinstance(digest, str)
                or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)
            ):
                raise ValueError(f"Invalid {kind} size or SHA-256 in manifest")
    return entries


def verify(root):
    results = []
    for entry in load_entries(root):
        archive, source = root / entry["archive"], root / entry["source"]
        check_digest(file_digest(archive), entry, "archive")
        with gzip.open(archive, "rb") as compressed:
            check_digest(stream_digest(compressed), entry, "source")
        if source.exists():
            check_digest(file_digest(source), entry, "source")
        results.append(
            dict(
                archive=entry["archive"], verified=True, source_present=source.exists()
            )
        )
    return results


def restore(root):
    results = []
    for entry in load_entries(root):
        archive, source = root / entry["archive"], root / entry["source"]
        check_digest(file_digest(archive), entry, "archive")
        if source.exists():
            # Never replace an existing file, even when its bytes are incorrect.
            check_digest(file_digest(source), entry, "source")
            with gzip.open(archive, "rb") as compressed:
                check_digest(stream_digest(compressed), entry, "source")
            results.append(
                dict(source=entry["source"], status="already_present_and_verified")
            )
            continue
        descriptor, temporary = temporary_file(source)
        try:
            with (
                os.fdopen(descriptor, "wb") as output,
                gzip.open(archive, "rb") as compressed,
            ):
                actual = stream_digest(compressed, output)
                check_digest(actual, entry, "source")
                output.flush()
                os.fsync(output.fileno())
            try:
                # Install atomically without overwriting a file created meanwhile.
                os.link(temporary, source)
                status = "restored"
            except FileExistsError:
                check_digest(file_digest(source), entry, "source")
                status = "already_present_and_verified"
            results.append(dict(source=entry["source"], status=status))
        finally:
            temporary.unlink(missing_ok=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("pack", "restore", "verify"))
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="Project root; defaults to the parent of this script directory",
    )
    args = parser.parse_args()
    try:
        result = {"pack": pack, "restore": restore, "verify": verify}[args.command](
            args.root.resolve()
        )
    except (OSError, EOFError, ValueError, KeyError) as error:
        parser.exit(1, f"{args.command} failed: {error}\n")
    print(json.dumps(dict(command=args.command, results=result), indent=2))


if __name__ == "__main__":
    main()
