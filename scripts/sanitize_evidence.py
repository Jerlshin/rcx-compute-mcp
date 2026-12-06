#!/usr/bin/env python3
"""Rewrite evidence files (logs, status JSON) in place so they can be published.

Replaces the configured account e-mails with role placeholders, the home directory with `~`,
Colab runtime endpoint names with `<endpoint>`, OAuth consent URLs with `<consent-url>` and Drive
item IDs with `<drive-id>`. The real values come from the local config.toml, never from this file.

    venv/bin/python -I scripts/sanitize_evidence.py docs/evidence/live-C-*
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rcx import config, paths  # noqa: E402

RULES = [
    (re.compile(r"https://accounts\.google\.com/\S+"), "<consent-url>"),
    (re.compile(r"\bgpu-[a-z0-9]+-[a-z]-[a-z0-9]+-[a-z0-9]+\b"), "<endpoint>"),
    (re.compile(r"\b(?:tpu|cpu)-[a-z0-9]+-[a-z]-[a-z0-9]+-[a-z0-9]+\b"), "<endpoint>"),
    (re.compile(r"(?<![A-Za-z0-9_-])1[A-Za-z0-9_-]{32}(?![A-Za-z0-9_-])"), "<drive-id>"),
]


def sanitize(text: str) -> str:
    for name, acct in config.accounts().items():
        if acct.email:
            text = re.sub(re.escape(acct.email), f"<{name}-account>", text, flags=re.I)
            local = acct.email.split("@")[0]
            text = re.sub(re.escape(local) + r"(?=\b)", f"<{name}-account>", text, flags=re.I)
    text = text.replace(str(paths.REAL_HOME), "~")
    for rx, repl in RULES:
        text = rx.sub(repl, text)
    return text


if __name__ == "__main__":
    for f in sys.argv[1:]:
        p = Path(f)
        before = p.read_text()
        after = sanitize(before)
        if after != before:
            p.write_text(after)
            print(f"sanitized {p}")
