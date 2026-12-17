#!/usr/bin/env python3
"""Offline repository hygiene, sanitization, binary allowlist, link, and SVG checks.

Runs cleanly with zero GPU hardware, zero private configs, and zero third-party Python packages.
"""

from __future__ import annotations

import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

BINARY_EXTS = (
    "*.png",
    "*.jpg",
    "*.jpeg",
    "*.gif",
    "*.webp",
    "*.pdf",
    "*.zip",
    "*.tar*",
    "*.dylib",
    "*.so",
    "*.dll",
    "*.exe",
    "*.jar",
    "*.ipa",
    "*.apk",
    "*.bin",
    "*.gpg",
    "*.pgp",
    "*.key",
    "*.pt",
    "*.onnx",
)

BINARY_ALLOWLIST = frozenset(
    {
        "docs/assets/gpg-fingerprint-filter-gpu-banner.png",
        "docs/assets/gpg-fingerprint-filter-gpu-social-preview.png",
    }
)

TEXT_SCAN_ROOTS = ("src", "scripts", "tests", "docs", "bench", ".github")
TEXT_SCAN_FILES = (
    "README.md",
    "README.zh-CN.md",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "ROADMAP.md",
    "CODE_OF_CONDUCT.md",
    "NOTICE",
    "CMakeLists.txt",
)

FORBIDDEN_PATTERNS = (
    ("hardcoded_macos_home", re.compile(r"/Users/[A-Za-z0-9_.-]+/")),
    ("hardcoded_linux_home", re.compile(r"/home/[A-Za-z0-9_.-]+/")),
    ("dropbox_path", re.compile(r"Dropbox/")),
    ("private_lan_192", re.compile(r"\b192\.168\.(?!0\.0/16\b)\d+\.\d+\b")),
    ("private_lan_10", re.compile(r"\b10\.(?!0\.0\.0/8\b)\d+\.\d+\.\d+\b")),
    ("private_key_block", re.compile(r"^-----BEGIN (?:OPENSSH |RSA |EC |PGP )?PRIVATE KEY-----$")),
)

# Self-exclusion for files that intentionally document or enforce forbidden patterns.
SANITIZE_SKIP_FILES = frozenset(
    {
        "tests/repo_hygiene_check.py",
        ".github/PULL_REQUEST_TEMPLATE.md",
    }
)

LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def run_git(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(REPO_ROOT), *args],
        capture_output=True,
        text=True,
        check=check,
    )


def check_sanitization() -> list[str]:
    errors: list[str] = []
    candidates: list[Path] = []
    for root in TEXT_SCAN_ROOTS:
        p = REPO_ROOT / root
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file():
                    candidates.append(f)
    for name in TEXT_SCAN_FILES:
        p = REPO_ROOT / name
        if p.is_file():
            candidates.append(p)

    for path in candidates:
        rel = path.relative_to(REPO_ROOT).as_posix()
        if (
            rel in SANITIZE_SKIP_FILES
            or "__pycache__" in path.parts
            or path.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".webp", ".pyc", ".pyo"}
        ):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError as exc:
            errors.append(f"failed to read {rel}: {exc}")
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            for label, pat in FORBIDDEN_PATTERNS:
                if pat.search(line):
                    errors.append(f"sanitization({label}): {rel}:{lineno}")
    return errors


def check_binary_allowlist() -> list[str]:
    files = set(
        run_git("ls-files", "--cached", "--others", "--exclude-standard", "--", *BINARY_EXTS).stdout.splitlines()
    )
    errors: list[str] = []
    for p in sorted(files - BINARY_ALLOWLIST):
        errors.append(f"unexpected binary outside allowlist: {p}")
    for rel in sorted(BINARY_ALLOWLIST):
        full = REPO_ROOT / rel
        if not full.is_file():
            errors.append(f"missing allowlisted visual asset: {rel}")
        elif rel.endswith(".png"):
            magic = full.read_bytes()[:8]
            if magic != b"\x89PNG\r\n\x1a\n":
                errors.append(f"allowlisted PNG has invalid magic header: {rel}")
    return errors


def check_gitignore_self_contained() -> list[str]:
    probes = (
        ".env",
        ".envs/config/local.json",
        "local/probe.md",
        "out/sample.gpg",
        "build/sample.o",
        ".venv/bin/python",
    )
    errors: list[str] = []
    for probe in probes:
        cp = run_git("-c", "core.excludesFile=/dev/null", "check-ignore", probe, check=False)
        if cp.returncode != 0:
            errors.append(f".gitignore does not self-containedly ignore '{probe}'")
    return errors


def check_markdown_links() -> list[str]:
    errors: list[str] = []
    md_files = sorted(
        p
        for p in REPO_ROOT.rglob("*.md")
        if not any(part in {".git", "build", "build-cpu", "build-static", "local", "out"} for part in p.parts)
    )
    for md in md_files:
        rel = md.relative_to(REPO_ROOT).as_posix()
        text = md.read_text(encoding="utf-8", errors="ignore")
        in_fence = False
        for lineno, line in enumerate(text.splitlines(), 1):
            if line.strip().startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            for m in LINK_RE.finditer(line):
                target = m.group(1).strip()
                if (
                    not target
                    or target.startswith(("#", "http://", "https://", "mailto:"))
                ):
                    continue
                path_part = target.split("#", 1)[0].split("?", 1)[0].strip()
                if not path_part:
                    continue
                resolved = (md.parent / path_part).resolve()
                if not resolved.exists():
                    errors.append(f"broken link in {rel}:{lineno} -> {target}")
    return errors


def check_svgs() -> list[str]:
    errors: list[str] = []
    for svg in sorted((REPO_ROOT / "docs").rglob("*.svg")):
        rel = svg.relative_to(REPO_ROOT).as_posix()
        try:
            ET.parse(svg)
        except ET.ParseError as exc:
            errors.append(f"malformed SVG {rel}: {exc}")
    return errors


def main() -> int:
    checks = [
        ("sanitization", check_sanitization),
        ("binary_allowlist", check_binary_allowlist),
        ("gitignore_self_contained", check_gitignore_self_contained),
        ("markdown_links", check_markdown_links),
        ("svg_well_formed", check_svgs),
    ]
    all_errors: list[str] = []
    for name, fn in checks:
        errs = fn()
        if errs:
            print(f"[FAIL] {name} ({len(errs)} issue(s))")
            for e in errs:
                print(f"  - {e}")
            all_errors.extend(errs)
        else:
            print(f"[OK]   {name}")
    if all_errors:
        return 1
    print("ALL REPO HYGIENE CHECKS PASSED! (No private keys escaped into Git today.)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
