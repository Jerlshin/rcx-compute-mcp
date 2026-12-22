"""Account & authentication manager.

Each configured account is an isolated Colab CLI profile:
  * OAuth token  -> OS credential store (macOS Keychain, Windows Credential Manager), service research-compute/colab/<account>/...
  * sessions     -> ~/.research-compute/state/profiles/<account>/sessions.json
  * identity     -> ~/.research-compute/state/profiles/<account>/identity.json

Login uses the official CLI's own browser/copy-paste OAuth flow, then verifies
that the signed-in Google email is the one configured for that account. A
mismatch deletes the token from that account's slot only.
"""

from __future__ import annotations

import json
import time

from rcx import colabcli, config, ledger, paths, util
from rcx.platform import host


def has_token(account: str) -> bool:
    """A transient Keychain failure (e.g. while the Mac is locked or waking) is retried before an account
    is reported as signed out, so an unattended job does not fail on one bad read."""
    for attempt in range(4):
        try:
            import rcx_keyring

            return rcx_keyring.token_present(account)
        except Exception as e:  # keychain locked / unavailable
            util.log(f"keychain read failed for {account} (attempt {attempt + 1}): {e}", level="warn")
            if attempt < 3:
                time.sleep(min(2 ** attempt, 5))
    return False


def identity_file(account: str):
    return paths.profile_dir(account) / "identity.json"


def cached_identity(account: str) -> dict | None:
    return util.read_json(identity_file(account))


def verify(account: str, *, live: bool = True) -> dict:
    """Return {'ok': bool, 'email': ..., 'reason': ...} for an account."""
    acct = config.account(account)
    if not acct.enabled:
        return {"ok": False, "email": acct.email or None, "reason": "account is disabled"}
    if not acct.email:
        return {"ok": False, "email": None, "reason": f"accounts.{account}.email is not configured"}
    if not has_token(account):
        return {"ok": False, "email": None, "reason": "not signed in"}
    if not live:
        ident = cached_identity(account) or {}
        ok = ident.get("email") == acct.email
        return {"ok": ok, "email": ident.get("email"),
                "reason": "" if ok else "cached identity missing or mismatched",
                "verified_at": ident.get("verified_at")}
    try:
        who = colabcli.whoami(account)
    except colabcli.ColabError as e:
        return {"ok": False, "email": None, "reason": str(e)}
    ok = who.email == acct.email
    if ok:
        util.write_json(identity_file(account), {"email": who.email, "verified_at": time.time(),
                                                 "scopes": who.scopes})
    return {"ok": ok, "email": who.email, "scopes": who.scopes,
            "reason": "" if ok else f"signed in as {who.email}, expected {acct.email}"}


def require_verified(account: str, *, live: bool = True) -> None:
    acct = config.account(account, require_enabled=True)
    v = verify(acct.name, live=live)
    if not v["ok"]:
        raise SystemExit(f"rcx: account '{account}' is not usable: {v['reason']}. "
                         f"Run `rcx auth login {account}` in your own terminal.")


def login(account: str, *, force: bool = False) -> int:
    acct = config.account(account)
    if not util.is_interactive():
        util.eprint("rcx auth login needs an interactive terminal (it opens a Google sign-in "
                    "URL and asks you to paste a code). Run it yourself in Terminal/iTerm:\n"
                    f"    rcx auth login {account}")
        return 2
    if has_token(account) and not force:
        v = verify(account)
        if v["ok"]:
            print(f"Already signed in: {account} = {v['email']}")
            return 0
        print(f"Existing credential for '{account}' is unusable ({v['reason']}); replacing it.")
        colabcli.run(account, ["logout"], timeout=60)
    print(f"""
Signing in account '{account}' -> {acct.email}

  1. The official Colab CLI prints a Google sign-in URL below.
  2. Open it in a browser window where you are signed in as {acct.email}
     (use the account chooser, or a private window to avoid picking the wrong account).
  3. Approve, copy the code Google shows, and paste it here.

The token is stored only in the {host.credential_store} under
'research-compute/colab/{account}/google-colab-cli'.
""")
    res = colabcli.run(account, ["whoami"], timeout=900, capture=False, interactive=True)
    if res.returncode != 0:
        util.eprint("Sign-in did not complete.")
        return 1
    v = verify(account)
    if not v["ok"]:
        util.eprint(f"\nIDENTITY MISMATCH: {v['reason']}. Removing this credential from the "
                    f"'{account}' slot; no other account was touched. Run the login again and "
                    f"choose {acct.email}.")
        colabcli.run(account, ["logout"], timeout=60)
        identity_file(account).unlink(missing_ok=True)
        return 3
    ledger.event("auth", f"signed in {account} as {v['email']}", account=account)
    print(f"\nVerified: '{account}' is signed in as {v['email']}.")
    try:
        u = colabcli.usage(account)
        ledger.record_usage(account, u.balance, u.rate_hourly, u.assignments)
        print(f"Provider-reported balance: {u.balance:.2f} CU, burn rate {u.rate_hourly:.2f} CU/h, "
              f"{u.assignments} active runtime(s).")
    except colabcli.ColabError as e:
        print(f"(Could not read compute-unit balance yet: {e})")
    return 0


def logout(account: str) -> int:
    config.account(account)
    res = colabcli.run(account, ["logout"], timeout=60)
    colabcli.clear_signed_in_cache(account)
    identity_file(account).unlink(missing_ok=True)
    ledger.event("auth", f"signed out {account}", account=account)
    print((res.stdout or "").strip() or f"Signed out '{account}'.")
    return res.returncode


def _status_one(name: str, acct: config.Account, *, live: bool) -> dict:
    if not acct.enabled:
        return {
            "account": name, "email": acct.email, "role": acct.role, "enabled": False,
            "provider": acct.provider, "signed_in": has_token(name), "verified": False,
            "detail": "disabled",
        }
    v = verify(name, live=live)
    row = {
        "account": name, "email": acct.email, "role": acct.role, "enabled": True,
        "provider": acct.provider, "signed_in": has_token(name),
        "verified": v["ok"], "detail": v.get("reason") or v.get("email"),
    }
    if v["ok"] and live:
        try:
            u = colabcli.usage(name)
            ledger.record_usage(name, u.balance, u.rate_hourly, u.assignments)
            row.update(balance=u.balance, rate=u.rate_hourly, assignments=u.assignments)
        except colabcli.ColabError as e:
            row["detail"] = f"usage unavailable: {e}"
    return row


def status(*, live: bool = True, include_disabled: bool = True) -> list[dict]:
    from concurrent.futures import ThreadPoolExecutor

    accts = list(config.accounts(include_disabled=include_disabled).items())
    if not accts:
        return []
    max_workers = max(1, min(int(config.resilience().get("probe_max_workers", 4)), len(accts)))
    if len(accts) == 1 or not live:
        return [_status_one(n, a, live=live) for n, a in accts]
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_status_one, n, a, live=live) for n, a in accts]
        return [f.result() for f in futs]


def drive_quota(account: str) -> dict:
    """Ask the Drive API for storage quota using the account's own Colab CLI token.

    The CLI's token carries the drive.file scope, which about.get accepts. If
    Google refuses (e.g. API not enabled for the CLI's OAuth client) the error
    is returned instead; nothing is retried with broader scopes.
    """
    import rcx_keyring
    from google.auth.transport.requests import AuthorizedSession, Request
    from google.oauth2.credentials import Credentials

    raw = rcx_keyring.read_token(account)
    if not raw:
        return {"ok": False, "error": "not signed in"}
    creds = Credentials.from_authorized_user_info(json.loads(raw))
    if not creds.valid:
        creds.refresh(Request())
    sess = AuthorizedSession(creds)
    r = sess.get("https://www.googleapis.com/drive/v3/about",
                 params={"fields": "storageQuota,user(emailAddress)"}, timeout=30)
    if r.status_code != 200:
        return {"ok": False, "error": f"HTTP {r.status_code}: {r.text[:300]}"}
    data = r.json()
    q = data.get("storageQuota", {})
    return {"ok": True, "email": data.get("user", {}).get("emailAddress"),
            "limit": int(q["limit"]) if q.get("limit") else None,
            "usage": int(q.get("usage", 0)), "usage_in_drive": int(q.get("usageInDrive", 0)),
            "usage_in_trash": int(q.get("usageInDriveTrash", 0))}
