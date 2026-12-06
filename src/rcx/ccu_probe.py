"""Print the provider's raw compute-unit record for the active profile as JSON.

Runs inside the CLI venv with the per-account keyring profile set (see colabcli.ccu_info).
It makes the same read-only request `colab usage` makes (GET /tun/m/ccu-info) through the
official client, but keeps the fields `colab usage` drops (eligible / ineligible accelerators).
"""
import json
import sys
from urllib.parse import urljoin

from colab_cli.common import state

client = state.client
data = client._issue_request(urljoin(client.colab_domain, "/tun/m/ccu-info"), schema=dict)
json.dump(data, sys.stdout)
