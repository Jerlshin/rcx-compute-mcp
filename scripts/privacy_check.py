#!/usr/bin/env python3
"""Fail if tracked files contain personal identifiers or credentials.

Runs in CI and before every publication: `python3 scripts/privacy_check.py` (exit 1 on findings);
`--history` also scans every blob in every commit and the author/committer e-mails.
It looks for e-mail addresses (other than example/placeholder domains), absolute home-directory
paths, Google OAuth client IDs and secrets, OAuth access/refresh tokens, private keys and Google
Drive item IDs. Findings are printed with the matched text masked.
"""
from __future__ import annotations

import re
import subprocess
import sys
from urllib.parse import unquote

ALLOWED_EMAIL_DOMAINS = ("example.com", "example.org", "users.noreply.github.com")
PATTERNS = {
    "email address": re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9-]+\.)+[A-Za-z]{2,}"),
    "home directory path": re.compile(r"/(?:Users|home)/(?!you\b|USER\b|runner\b|\$)[A-Za-z0-9._-]+/"),
    "Windows home directory path": re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+(?!you\b|USER\b|Public\b|runneradmin\b|\$|%|<)[A-Za-z0-9._-]+[\\/]", re.I),
    "OAuth client id": re.compile(r"\b\d{10,}-[a-z0-9]{24,}\.apps\.googleusercontent\.com"),
    "OAuth client secret": re.compile(r"GOCSPX-[A-Za-z0-9_-]{10,}"),
    "OAuth access token": re.compile(r"\bya29\.[A-Za-z0-9_-]{20,}"),
    "OAuth refresh token": re.compile(r"\b1//0[A-Za-z0-9_-]{20,}"),
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "Google API key": re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    "Drive item id": re.compile(r"(?<![A-Za-z0-9_-])1[A-Za-z0-9_-]{32}(?![A-Za-z0-9_-])"),
}
SKIP = ("requirements.lock", "examples/acceptance/uv.lock")


def mask(s: str) -> str:
    return s[:3] + "***" if len(s) > 6 else "***"


def allowed_email(addr: str) -> bool:
    domain = addr.lower().rsplit("@", 1)[-1]
    return any(domain == d or domain.endswith("." + d) for d in ALLOWED_EMAIL_DOMAINS)


def scan_text(where: str, text: str) -> int:
    n = 0
    for lineno, line in enumerate(text.splitlines(), 1):
        for variant in {line, unquote(line)}:
            for label, rx in PATTERNS.items():
                for m in rx.finditer(variant):
                    if label == "email address" and allowed_email(m.group(0)):
                        continue
                    n += 1
                    print(f"{where}:{lineno}: {label}: {mask(m.group(0))}")
    return n


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
                          check=True).stdout


def main() -> int:
    findings = 0
    for path in filter(None, git("ls-files", "-z").split("\0")):
        if path in SKIP or path == "scripts/privacy_check.py":
            continue
        try:
            text = open(path, encoding="utf-8").read()
        except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
            print(f"{path}: not UTF-8 text; review it by hand")
            continue
        findings += scan_text(path, text)
    if "--history" in sys.argv:
        for line in git("log", "--all", "--format=%H %ae %ce").splitlines():
            commit, *emails = line.split()
            for e in emails:
                if not allowed_email(e):
                    findings += 1
                    print(f"commit {commit[:8]}: author/committer e-mail {mask(e)}")
        blobs = {}
        for line in git("rev-list", "--all", "--objects").splitlines():
            oid, _, path = line.partition(" ")
            if path and path not in SKIP and path != "scripts/privacy_check.py":
                blobs.setdefault(oid, path)
        for oid, path in blobs.items():
            if git("cat-file", "-t", oid).strip() != "blob":
                continue
            raw = subprocess.run(["git", "cat-file", "blob", oid], capture_output=True, check=True).stdout
            try:
                findings += scan_text(f"history:{path}@{oid[:8]}", raw.decode("utf-8"))
            except UnicodeDecodeError:
                continue
    print(f"privacy check: {findings} finding(s)")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
