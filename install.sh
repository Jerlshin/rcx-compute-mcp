#!/bin/sh
# Install or update rcx from this checkout. Safe to re-run; it never reads or writes credentials.
#
#   ./install.sh             venv + dependencies + config template + ~/.local/bin links + agent skills
#   RCX_NO_LINK=1 ./install.sh     skip ~/.local/bin links and agent-skill links (e.g. a test checkout)
#
# Requirements: macOS (Keychain, approval dialogs), uv (https://docs.astral.sh/uv/).
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
cd -- "$root"

command -v uv >/dev/null 2>&1 || { echo "install: uv is required: https://docs.astral.sh/uv/getting-started/installation/" >&2; exit 1; }
[ "$(uname -s)" = Darwin ] || echo "install: warning: rcx is built for macOS (login Keychain, osascript approval dialogs)" >&2

# 1. private virtual environment with the locked dependencies (no system Python packages)
[ -x venv/bin/python ] || uv venv --quiet --python 3.12 venv
uv pip sync --quiet --python venv/bin/python requirements.lock
site=$(venv/bin/python -I -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
printf '%s\n' "$root/src" > "$site/research_compute.pth"

# 2. local configuration (never tracked by git)
if [ ! -f config.toml ]; then
  cp config.example.toml config.toml
  echo "install: created config.toml from config.example.toml: set accounts.*.email before first use"
fi
chmod 600 config.toml
mkdir -p state runs && chmod 700 state runs

# 3. commands on PATH (existing files that are not ours are left alone)
if [ -z "${RCX_NO_LINK:-}" ]; then
  mkdir -p "$HOME/.local/bin"
  for name in rcx colab; do
    link="$HOME/.local/bin/$name"
    target=$(readlink "$link" 2>/dev/null || true)
    if [ ! -e "$link" ] && [ ! -L "$link" ]; then
      ln -s "$root/bin/$name" "$link"
    elif [ -L "$link" ] && [ -f "$(dirname -- "$target")/../src/rcx/__init__.py" ]; then
      ln -sfn "$root/bin/$name" "$link"          # an earlier rcx install: repoint it
    else
      echo "install: $link exists and is not an rcx link; left untouched (use $root/bin/$name)" >&2
    fi
  done
  case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) echo "install: add ~/.local/bin to PATH" >&2 ;; esac
  # 4. agent skills (symlinks into the agent skill directories listed in config.toml [agents])
  bin/rcx skills install
else
  venv/bin/python -I -c 'from rcx import skills; skills.refresh_official()'
fi

bin/rcx --version
cat <<'EOF'
install: done. Next (docs/INSTALL.md):
  1. edit config.toml: accounts.primary.email (and accounts.secondary.email, or delete that table)
  2. rcx auth login primary            # Colab CLI sign-in, one browser consent per account
  3. rcx public-api setup              # recommended: enable Colab Public API LRO for fast GPU allocation
  4. rcx drive setup primary --client-json FILE && rcx drive login primary   # recommended: every account then stores straight into the primary Drive
  5. rcx doctor
EOF
