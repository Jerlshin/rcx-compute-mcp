# Third-party notices

rcx itself contains no copied third-party source code. It depends on, and at install time
generates material from, the following components. Each keeps its own licence.

| component | licence | how rcx uses it |
|---|---|---|
| [google-colab-cli](https://github.com/googlecolab/google-colab-cli) 0.8.1 (Google LLC) | Apache-2.0 | Installed from PyPI into rcx's private venv and run as a subprocess behind the guard. Its bundled agent skill `colab_cli/SKILL.md` is copied at install time to `skills/colab-operator/SKILL.md` (git-ignored, not redistributed here) with a local-policy note inserted after the front matter; the licence text is in the installed package's `licenses/LICENSE`. |
| [google-auth](https://github.com/googleapis/google-auth-library-python), [google-auth-oauthlib](https://github.com/googleapis/google-auth-library-python-oauthlib) | Apache-2.0 | Drive API OAuth (Desktop-app flow, token refresh). |
| [keyring](https://github.com/jaraco/keyring) | MIT | macOS login Keychain access; `rcx_keyring` is a backend for it. |
| [requests](https://github.com/psf/requests) | Apache-2.0 | Drive API HTTP. |
| [packaging](https://github.com/pypa/packaging) | Apache-2.0 / BSD-2-Clause | Requirement parsing for remote dependency installs. |

The full dependency set with exact versions is in `requirements.lock`. The example workload in
`examples/acceptance/` depends on PyTorch (BSD-3-Clause) and NumPy (BSD-3-Clause), installed into
its own environment.
