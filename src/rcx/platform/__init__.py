"""Operating-system boundary of the rcx HOST (the machine that runs `rcx`).

Everything that differs between macOS, Windows and Linux hosts goes through ``host``: the real home directory, file
locks, owner-only permissions, atomic replacement, process identity, detached engines, sleep prevention, dialogs,
the periodic task, Drive for desktop discovery and GPU discovery. The Colab runtime is always Linux and never uses
this package (see rcx/remote/).
"""

from __future__ import annotations

import sys

from rcx.platform.base import Host, PlatformUnsupported


def _select() -> Host:
    if sys.platform == "win32":
        from rcx.platform.windows import WindowsHost

        return WindowsHost()
    if sys.platform == "darwin":
        from rcx.platform.macos import MacHost

        return MacHost()
    from rcx.platform.linux import LinuxHost

    return LinuxHost()


host: Host = _select()

__all__ = ["Host", "PlatformUnsupported", "host"]
