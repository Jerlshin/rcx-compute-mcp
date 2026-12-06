"""Per-account keyring backend for the official Google Colab CLI.

The Colab CLI stores its OAuth token in ONE fixed keyring slot
(service "google-colab-cli", user "oauth_token"). With two Google accounts on
one Mac, signing in to the second would overwrite the first.

This backend is selected explicitly through keyring's documented
``PYTHON_KEYRING_BACKEND=rcx_keyring.ProfileKeyring`` environment variable,
which the research-compute ``colab`` wrapper sets. It stores each account's
token in the macOS login keychain under its own service name:

    research-compute/colab/<profile>/<original service>

The profile comes from ``RCX_COLAB_PROFILE``. When that variable is missing or
malformed every operation raises, so the CLI can never read, write or delete
another account's slot, or the CLI's own global slot, by accident (fail closed).
"""

from __future__ import annotations

import os
import re

from keyring.backend import KeyringBackend
from keyring.errors import KeyringError

PROFILE_ENV = "RCX_COLAB_PROFILE"
SERVICE_PREFIX = "research-compute/colab"
_VALID_PROFILE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")


def current_profile() -> str:
    profile = os.environ.get(PROFILE_ENV, "")
    if not _VALID_PROFILE.match(profile):
        raise KeyringError(
            f"{PROFILE_ENV} is not set to a valid research-compute account; "
            "refusing to access any Colab credential slot. Use the `colab` "
            "wrapper or `rcx` instead of the bare CLI."
        )
    return profile


def service_name(profile: str, service: str) -> str:
    if not _VALID_PROFILE.match(profile):
        raise KeyringError(f"invalid profile {profile!r}")
    return f"{SERVICE_PREFIX}/{profile}/{service}"


def _default_inner():
    from keyring.backends import macOS  # macOS only, by design

    return macOS.Keyring()


class ProfileKeyring(KeyringBackend):
    """Namespaces every (service, username) pair by research-compute account."""

    priority = 1  # Only ever selected explicitly via PYTHON_KEYRING_BACKEND.

    def __init__(self, inner=None):
        super().__init__()
        self._inner = inner if inner is not None else _default_inner()

    def _svc(self, service: str) -> str:
        return service_name(current_profile(), service)

    def get_password(self, service, username):
        return self._inner.get_password(self._svc(service), username)

    def set_password(self, service, username, password):
        self._inner.set_password(self._svc(service), username, password)

    def delete_password(self, service, username):
        self._inner.delete_password(self._svc(service), username)


def read_token(profile: str, inner=None):
    """Return the Colab CLI token JSON stored for ``profile`` (or None)."""
    backend = inner if inner is not None else _default_inner()
    return backend.get_password(service_name(profile, "google-colab-cli"), "oauth_token")


def token_present(profile: str) -> bool:
    """Does ``profile`` have a Colab token in the user's login keychain?

    Asks /usr/bin/security for the item's attributes only (no -w/-g), so the secret is never
    read into this process. HOME is pinned to the account's real home: the Security framework
    finds the login keychain through $HOME, and some agent wrappers run with another HOME.
    """
    import pwd
    import subprocess

    env = dict(os.environ, HOME=pwd.getpwuid(os.getuid()).pw_dir)
    r = subprocess.run(["/usr/bin/security", "find-generic-password", "-s",
                        service_name(profile, "google-colab-cli"), "-a", "oauth_token"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, timeout=20)
    if r.returncode == 0:
        return True
    if r.returncode == 44:  # errSecItemNotFound
        return False
    raise KeyringError(f"keychain query failed (security exit {r.returncode})")
