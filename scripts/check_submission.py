"""Check a submission checkout offline without fitting or changing research outputs.

Checks syntax, source/archive integrity, README links, PNG-only figure folders,
recorded data splits and common accidental credential/path patterns. These
checks do not establish an untouched test set or clinical validity; see README.
"""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import sys
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.fetch_original import verify_originals
from scripts.package_results import verify as verify_archives

SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".cache"}
TEXT_SUFFIXES = {".py", ".md", ".json", ".toml", ".txt", ".xml", ".m"}
PRIVATE_PATTERNS = {
    "credential_token": re.compile(
        r"gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|"
        r"sk-[A-Za-z0-9]{24,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    ),
    "credential_assignment": re.compile(
        r"(?i)(?:api[_-]?key|access[_-]?token|password|secret)\s*[:=]\s*[\"'][^\"']{8,}"
    ),
    "absolute_user_path": re.compile(r"/(?:home|mnt|Users)/[^\s\"']+"),
}


def project_files():
    """Exclude local environments and caches, including their nested contents."""
    return sorted(
        path
        for path in ROOT.rglob("*")
        if path.is_file()
        and not any(part in SKIP_DIRS for part in path.relative_to(ROOT).parts)
    )


def check():
    errors = []
    files = project_files()
    scripts = [path for path in files if path.suffix == ".py"]
    readmes = [path for path in files if path.name.lower() == "readme.md"]
    for path in scripts:
        try:
            ast.parse(path.read_text(), filename=str(path.relative_to(ROOT)))
        except SyntaxError as error:
            errors.append(f"Invalid Python: {path.relative_to(ROOT)}:{error.lineno}")
    non_png = [
        str(p.relative_to(ROOT))
        for p in files
        if "figures" in p.parts and p.suffix != ".png"
    ]
    errors.extend(f"Non-PNG in figures: {name}" for name in non_png)
    links_checked = 0
    for path in readmes:
        text = path.read_text()
        if not text.strip():
            errors.append(f"Empty README: {path.relative_to(ROOT)}")
        for target in re.findall(r"\]\(([^\n]+?)\)", text):
            target = target.strip("<>")
            parsed = urlsplit(target)
            if parsed.scheme or not parsed.path:
                continue
            links_checked += 1
            if not (path.parent / unquote(parsed.path)).exists():
                errors.append(
                    f"Broken README link: {path.relative_to(ROOT)} -> {target}"
                )
    for path in files:
        if path.suffix not in TEXT_SUFFIXES:
            continue
        for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            for label, pattern in PRIVATE_PATTERNS.items():
                if pattern.search(line):
                    # Report locations only: never echo a potentially secret value.
                    errors.append(f"Review {label}: {path.relative_to(ROOT)}:{number}")
    try:
        errors.extend(f"Missing original: {name}" for name in verify_originals(ROOT))
    except (OSError, ValueError) as error:
        errors.append(str(error))
    try:
        archive_checks = verify_archives(ROOT)
    except (OSError, ValueError) as error:
        archive_checks = []
        errors.append(str(error))
    compatibility_path = ROOT / "config/source_hash_compatibility.json"
    compatibility = json.loads(compatibility_path.read_text())["files"]
    for name, record in compatibility.items():
        path = ROOT / name
        if path.suffix != ".py" or not path.is_file():
            errors.append(f"Invalid compatibility path: {name}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != record["current_sha256"]:
            errors.append(f"Reviewed source changed again: {name}")
    checkpoints = [
        "phase_06_behavior/results/model.json",
        "phase_07_cognitive_constraints/hybrid/results/map_information_model.json",
    ]
    for name in checkpoints:
        protocol = json.loads((ROOT / name).read_text())["protocol"]
        for field, expected in [
            ("train_mazes", [1, 15]),
            ("validation_mazes", [16, 20]),
            ("test_mazes", [21, 25]),
        ]:
            if protocol.get(field) != expected:
                errors.append(f"Unexpected recorded split: {name}:{field}")
        if "exploratory" not in protocol.get("test_status", "").lower():
            errors.append(f"Missing exploratory-evaluation disclosure: {name}")
    return {
        "status": "PASS" if not errors else "FAIL",
        "scope": "Current working files; excludes .git history, environments and caches. Pattern scanning is not a comprehensive security audit.",
        "python_files_parsed": len(scripts),
        "readmes_checked": len(readmes),
        "local_readme_links_checked": links_checked,
        "png_figures": sum("figures" in p.parts and p.suffix == ".png" for p in files),
        "archive_checks": archive_checks,
        "reviewed_source_pairs": len(compatibility),
        "recorded_splits_checked": len(checkpoints),
        "scientific_scope": "Exploratory evaluation; checks do not establish clinical mechanisms or remove prior evaluation exposure.",
        "errors": errors,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="Optionally save this check outside figures/"
    )
    args = parser.parse_args()
    report = check()
    text = json.dumps(report, indent=2) + "\n"
    if args.output:
        if "figures" in args.output.parts:
            parser.error("Save JSON reports outside figures/")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text, end="")
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
