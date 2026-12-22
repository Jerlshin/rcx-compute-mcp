"""Linux host: CPU and CUDA execution, the test suite and CI. The Colab runtime does not use this module."""

from __future__ import annotations

from rcx.platform.posix import PosixHost


class LinuxHost(PosixHost):
    name = "linux"
    label = "Linux"
    credential_store = "Secret Service keyring"
    local_devices = ("cpu", "cuda")

    def machine_id(self):
        try:
            with open("/etc/machine-id", encoding="ascii") as f:
                return f.read().strip() or None
        except OSError:
            return None
