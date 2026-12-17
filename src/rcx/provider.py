"""Provider-agnostic compute abstraction and Google Colab provider implementation.

Every cloud provider exposes its capabilities explicitly. For Google Colab managed runtimes,
sequential cross-account failover across enabled accounts is allowed when
`config.allow_account_failover()` says so (`[scheduling] allow_account_failover`, default true);
speculative multi-account provisioning and parallel allocation races are always disabled
(fail-closed), so a failover never leaks a duplicate billing runtime.
"""

from __future__ import annotations

import abc
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from rcx import accounts, colabcli, config, failures, ledger


@dataclass(frozen=True)
class ProviderCapabilities:
    name: str
    supports_non_allocating_availability: bool = False
    supports_cross_account_failover: bool = False
    supports_speculative_provisioning: bool = False
    supports_parallel_allocation_race: bool = False
    supports_first_available_authorized: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AccountProbe:
    account: str
    provider: str
    enabled: bool
    signed_in: bool
    verified: bool
    email: str | None = None
    balance: float | None = None
    rate_hourly: float | None = None
    assignments: int | None = None
    eligible_accelerators: list[str] = field(default_factory=list)
    ineligible_accelerators: list[str] = field(default_factory=list)
    health: str = "unknown"      # healthy | degraded | unhealthy | disabled | unauthenticated | restricted
    failure: failures.ClassifiedFailure | None = None
    detail: str = ""
    latency_ms: float = 0.0
    probed_at: float = field(default_factory=time.time)
    source: str = "cached"       # live | cached | offline

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["failure"] = self.failure.to_dict() if self.failure else None
        return d


@dataclass
class AllocationResult:
    ok: bool
    account: str
    accelerator: str
    session: str
    endpoint: str | None = None
    failure: failures.ClassifiedFailure | None = None
    raw_output: str = ""
    reconciled: bool = False
    runtime_name: str | None = None
    high_mem_used: bool = False
    api_mode: str = "tunnel"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["failure"] = self.failure.to_dict() if self.failure else None
        return d


class ComputeProvider(abc.ABC):
    """Abstract compute provider interface used by inventory, scheduler, and engine."""

    @abc.abstractmethod
    def capabilities(self) -> ProviderCapabilities:
        ...

    @abc.abstractmethod
    def probe_account(self, account: str, *, live: bool = True, timeout: float = 30.0) -> AccountProbe:
        """Non-allocating health, auth, balance, and eligibility check."""
        ...

    @abc.abstractmethod
    def usage(self, account: str) -> colabcli.Usage:
        ...

    @abc.abstractmethod
    def list_sessions(self, account: str) -> list[colabcli.Assignment]:
        ...

    @abc.abstractmethod
    def allocate(
        self,
        account: str,
        session: str,
        accelerator: str,
        *,
        high_mem: bool = False,
        timeout: float = 900.0,
        active_assignments: int | None = None,
        max_concurrent: int | None = None,
    ) -> AllocationResult:
        ...

    @abc.abstractmethod
    def release_verified(self, account: str, session: str, endpoint: str | None) -> dict[str, Any]:
        ...


class ColabProvider(ComputeProvider):
    """Official Google Colab CLI provider with configurable multi-account failover."""

    def capabilities(self) -> ProviderCapabilities:
        allow_failover = config.allow_account_failover()
        allow_multi = bool(config.scheduling().get("allow_multi_account", True))
        return ProviderCapabilities(
            name="colab",
            supports_non_allocating_availability=False,
            supports_cross_account_failover=allow_failover,
            supports_speculative_provisioning=False,      # Sequential failover avoids duplicate VM leaks
            supports_parallel_allocation_race=False,      # Sequential failover avoids double CU billing
            supports_first_available_authorized=allow_failover and allow_multi,
        )

    def probe_account(self, account: str, *, live: bool = True, timeout: float = 30.0) -> AccountProbe:
        t0 = time.monotonic()
        acct = config.account(account)
        if not acct.enabled:
            return AccountProbe(
                account=account, provider=acct.provider, enabled=False, signed_in=False, verified=False,
                email=acct.email or None, health="disabled", detail="disabled in config.toml",
                latency_ms=round((time.monotonic() - t0) * 1000, 1), source="offline",
            )
        if not acct.email:
            fail = failures.classify(f"accounts.{account}.email is not set", provider="colab", account=account)
            return AccountProbe(
                account=account, provider=acct.provider, enabled=True, signed_in=False, verified=False,
                health="unhealthy", failure=fail, detail=fail.summary,
                latency_ms=round((time.monotonic() - t0) * 1000, 1), source="offline",
            )

        tok = accounts.has_token(account)
        if not tok:
            fail = failures.classify(f"account '{account}' is not signed in", provider="colab", account=account)
            probe = AccountProbe(
                account=account, provider=acct.provider, enabled=True, signed_in=False, verified=False,
                email=acct.email, health="unauthenticated", failure=fail, detail="not signed in",
                latency_ms=round((time.monotonic() - t0) * 1000, 1), source="offline" if not live else "live",
            )
            self._persist_probe(probe)
            return probe

        v = accounts.verify(account, live=live)
        if not v["ok"] and not live and tok and v.get("email") is None and "cached identity" in (v.get("reason") or ""):
            # Token is present in Keychain and no mismatch is cached; allow offline planning
            # (live identity verification still executes before provisioning).
            v = {"ok": True, "email": acct.email, "reason": "token present (not yet live-verified)"}
        if not v["ok"]:
            reason = v.get("reason") or "identity verification failed"
            fail = failures.classify(reason, provider="colab", account=account)
            health = "restricted" if fail.kind == failures.FailureKind.ACCOUNT_RESTRICTED else "unauthenticated"
            if fail.kind in (failures.FailureKind.ACCOUNT_RESTRICTED, failures.FailureKind.AUTH_FAILURE):
                failures.record_breaker_failure(account, None, fail)
            probe = AccountProbe(
                account=account, provider=acct.provider, enabled=True, signed_in=True, verified=False,
                email=v.get("email") or acct.email, health=health, failure=fail, detail=reason,
                latency_ms=round((time.monotonic() - t0) * 1000, 1), source="live" if live else "cached",
            )
            self._persist_probe(probe)
            return probe

        # Gather usage + eligibility (non-allocating read-only endpoints).
        bal = rate = assigns = None
        eligible: list[str] = []
        ineligible: list[str] = []
        err_fail: failures.ClassifiedFailure | None = None
        detail = v.get("email") or acct.email
        source = "cached"

        if live:
            source = "live"
            try:
                u = colabcli.usage(account)
                ledger.record_usage(account, u.balance, u.rate_hourly, u.assignments)
                bal, rate, assigns = u.balance, u.rate_hourly, u.assignments
            except colabcli.ColabError as e:
                err_fail = failures.classify(str(e), provider="colab", account=account)
                detail = err_fail.summary
            try:
                info = colabcli.eligibility(account, max_age_s=0 if live else 6 * 3600, refresh=True)
            except Exception:
                info = colabcli.eligibility(account, refresh=False)
        else:
            last = ledger.last_usage(account)
            if last:
                bal, rate, assigns = float(last["balance"]), float(last["rate_hourly"]), int(last["assignments"])
            info = colabcli.eligibility(account, refresh=False)

        if info:
            eligible = sorted({str(x).upper() for x in (info.get("eligibleGpus") or []) + (info.get("eligibleTpus") or [])})
            ineligible = sorted({str(x).upper() for x in (info.get("ineligibleGpus") or []) + (info.get("ineligibleTpus") or [])})
            if bal is None and info.get("currentBalance") is not None:
                bal = float(info["currentBalance"])
            if rate is None and info.get("consumptionRateHourly") is not None:
                rate = float(info["consumptionRateHourly"])
            if assigns is None and info.get("assignmentsCount") is not None:
                assigns = int(info["assignmentsCount"])

        # Determine health label.
        acct_b = failures.breaker_status(account, None)
        if err_fail is not None:
            if err_fail.kind == failures.FailureKind.ACCOUNT_RESTRICTED:
                health = "restricted"
                failures.record_breaker_failure(account, None, err_fail)
            elif err_fail.kind == failures.FailureKind.AUTH_FAILURE:
                health = "unauthenticated"
                failures.record_breaker_failure(account, None, err_fail)
            else:
                health = "degraded"
        elif acct_b["state"] == "open":
            health = "restricted" if acct_b.get("last_failure_kind") == failures.FailureKind.ACCOUNT_RESTRICTED.value else "degraded"
            detail = f"breaker open ({acct_b['cooldown_remaining_s']:.0f}s remaining): {acct_b.get('last_failure_detail') or ''}"
        elif bal is not None and bal <= 0:
            health = "degraded"
            detail = "0 CU balance (reverts to free-tier restrictions)"
        else:
            health = "healthy"

        probe = AccountProbe(
            account=account, provider=acct.provider, enabled=True, signed_in=True, verified=True,
            email=acct.email, balance=bal, rate_hourly=rate, assignments=assigns,
            eligible_accelerators=eligible, ineligible_accelerators=ineligible,
            health=health, failure=err_fail, detail=detail,
            latency_ms=round((time.monotonic() - t0) * 1000, 1), source=source,
        )
        self._persist_probe(probe)
        return probe

    def _persist_probe(self, probe: AccountProbe) -> None:
        try:
            ledger.upsert_account_health({
                "account": probe.account,
                "provider": probe.provider,
                "health": probe.health,
                "auth_ok": probe.verified,
                "auth_detail": probe.detail,
                "balance": probe.balance,
                "rate_hourly": probe.rate_hourly,
                "assignments": probe.assignments,
                "eligible": probe.eligible_accelerators,
                "ineligible": probe.ineligible_accelerators,
                "last_sync": probe.probed_at,
                "last_error": probe.failure.summary if probe.failure else None,
                "failure_kind": probe.failure.kind.value if probe.failure else None,
            })
        except Exception:
            pass

    def usage(self, account: str) -> colabcli.Usage:
        return colabcli.usage(account)

    def list_sessions(self, account: str) -> list[colabcli.Assignment]:
        return colabcli.sessions(account)

    def allocate(
        self,
        account: str,
        session: str,
        accelerator: str,
        *,
        high_mem: bool = False,
        timeout: float = 900.0,
        active_assignments: int | None = None,
        max_concurrent: int | None = None,
        assign_retries: int | None = None,
        assign_retry_backoff_s: float | None = None,
        has_fallbacks: bool = False,
    ) -> AllocationResult:
        acc = (accelerator or "CPU").upper()
        args = ["new", "-s", session]
        if acc in ("V5E1", "V6E1"):
            args += ["--tpu", acc]
        elif acc not in ("CPU", "NONE"):
            args += ["--gpu", acc]
        if high_mem:
            args.append("--high-mem")

        # Snapshot existing endpoints before provisioning so post-503 / post-timeout reconciliation
        # can detect a newly created unnamed server assignment (`?`) and adopt it cleanly instead of
        # leaking a billing runtime.
        pre_endpoints: set[str] | None = None
        if active_assignments == 0:
            pre_endpoints = set()
        else:
            try:
                pre_endpoints = {a.endpoint for a in colabcli.sessions(account)}
            except colabcli.ColabError:
                pre_endpoints = None

        # 1. Prefer the official Colab Public REST API (colaboratory.googleapis.com LRO with up to
        #    200s wait deadline, avoiding legacy /tun/m/assign's ~30s HTTP 503 frontend cutoff) when
        #    this account has a configured GCP quota project.
        quota_proj = colabcli.public_api_quota_project(account)
        if quota_proj:
            pub_res = self._allocate_public_api(
                account, session, acc,
                quota_project=quota_proj,
                high_mem=high_mem,
                timeout=timeout,
                active_assignments=active_assignments,
                max_concurrent=max_concurrent,
                pre_endpoints=pre_endpoints,
            )
            if pub_res is not None:
                return pub_res

        rcfg = config.resilience()
        if assign_retries is not None:
            eff_retries = max(0, int(assign_retries))
        elif has_fallbacks:
            # Keep one CLI retry when same-account fallback accelerators exist so fallbacks aren't starved.
            eff_retries = 1
        else:
            eff_retries = max(0, int(rcfg.get("assign_retries", 2)))
        eff_backoff = (
            max(0.0, float(assign_retry_backoff_s))
            if assign_retry_backoff_s is not None
            else max(0.0, float(rcfg.get("assign_retry_backoff_seconds", 5.0)))
        )
        req_timeout = max(30.0, float(rcfg.get("assign_request_timeout_seconds", 120.0)))
        env_extra = {
            "COLAB_CLI_ASSIGN_RETRIES": str(eff_retries),
            "COLAB_CLI_RETRY_BACKOFF": f"{eff_backoff:g}",
            "COLAB_CLI_REQUEST_TIMEOUT": f"{req_timeout:g}",
        }

        try:
            res = colabcli.run(account, args, timeout=timeout, env_extra=env_extra)
        except colabcli.ColabError as e:
            detail = str(e)
            fail = failures.classify(
                detail, provider="colab", account=account, accelerator=acc,
                has_prior_success=failures.has_prior_success(account),
                active_assignments=active_assignments, max_concurrent=max_concurrent,
                provider_allows_failover=self.capabilities().supports_cross_account_failover,
            )
            if fail.reconcile_required:
                ep = self._reconcile_session(
                    account, session, expected_accelerator=acc, high_mem=high_mem, pre_endpoints=pre_endpoints,
                )
                if ep:
                    return AllocationResult(ok=True, account=account, accelerator=acc, session=session,
                                            endpoint=ep, raw_output=detail, reconciled=True)
            return AllocationResult(ok=False, account=account, accelerator=acc, session=session,
                                    failure=fail, raw_output=detail)

        if res.returncode == 0:
            ep = colabcli.session_endpoint(account, session)
            return AllocationResult(ok=True, account=account, accelerator=acc, session=session,
                                    endpoint=ep, raw_output=(res.stdout or "").strip())

        detail = colabcli._tail(res.stderr or res.stdout)
        fail = failures.classify(
            detail, provider="colab", account=account, accelerator=acc,
            has_prior_success=failures.has_prior_success(account),
            active_assignments=active_assignments, max_concurrent=max_concurrent,
            provider_allows_failover=self.capabilities().supports_cross_account_failover,
        )
        if fail.reconcile_required:
            ep = self._reconcile_session(
                account, session, expected_accelerator=acc, high_mem=high_mem, pre_endpoints=pre_endpoints,
            )
            if ep:
                return AllocationResult(ok=True, account=account, accelerator=acc, session=session,
                                        endpoint=ep, raw_output=detail, reconciled=True)
        return AllocationResult(ok=False, account=account, accelerator=acc, session=session,
                                failure=fail, raw_output=detail)

    _PUBLIC_FALLBACK_REASONS = frozenset({
        "SERVICE_DISABLED",
        "USER_PROJECT_DENIED",
        "PERMISSION_DENIED",
        "API_KEY_INVALID",
    })
    _DUAL_SHAPE_ACCELS = frozenset({"A100", "T4", "CPU", "NONE"})

    def _allocate_public_api(
        self,
        account: str,
        session: str,
        acc: str,
        *,
        quota_project: str,
        high_mem: bool,
        timeout: float,
        active_assignments: int | None,
        max_concurrent: int | None,
        pre_endpoints: set[str] | None,
    ) -> AllocationResult | None:
        """Allocate via `colaboratory.googleapis.com/v1beta/runtimes` LRO.

        Returns `None` only when the Public API is unconfigured/denied for the quota project
        (`SERVICE_DISABLED` / 403 / 401), signalling `allocate()` to fall back cleanly to the
        legacy Tunnel API (`colab new`).
        """
        cap = config.load().get("capacity") or {}
        allow_hm_fb = bool(cap.get("allow_high_mem_fallback", True))
        wait_s = min(200.0, max(60.0, float(timeout) - 30.0))
        shapes_to_try = [True] if high_mem else (
            [False, True] if (allow_hm_fb and acc in self._DUAL_SHAPE_ACCELS) else [False]
        )

        last_detail = ""
        last_fail: failures.ClassifiedFailure | None = None
        for idx, try_hm in enumerate(shapes_to_try):
            try:
                res = colabcli.public_create_runtime(
                    account, session, acc,
                    quota_project=quota_project,
                    high_mem=try_hm,
                    wait_seconds=wait_s,
                )
            except colabcli.ColabError as e:
                detail = str(e)
                fail = failures.classify(
                    detail, provider="colab", account=account, accelerator=acc,
                    has_prior_success=failures.has_prior_success(account),
                    active_assignments=active_assignments, max_concurrent=max_concurrent,
                    provider_allows_failover=self.capabilities().supports_cross_account_failover,
                )
                if fail.reconcile_required:
                    ep = self._reconcile_session(
                        account, session, expected_accelerator=acc, high_mem=try_hm, pre_endpoints=pre_endpoints,
                    )
                    if ep:
                        return AllocationResult(
                            ok=True, account=account, accelerator=acc, session=session,
                            endpoint=ep, raw_output=detail, reconciled=True,
                            high_mem_used=try_hm, api_mode="public_api",
                        )
                return AllocationResult(
                    ok=False, account=account, accelerator=acc, session=session,
                    failure=fail, raw_output=detail, api_mode="public_api",
                )

            if res.get("ok"):
                return AllocationResult(
                    ok=True,
                    account=account,
                    accelerator=acc,
                    session=session,
                    endpoint=str(res.get("endpoint") or ""),
                    runtime_name=res.get("runtime_name"),
                    high_mem_used=bool(res.get("high_mem", try_hm)),
                    raw_output=f"public-api:{res.get('runtime_name') or ''}",
                    api_mode="public_api",
                )

            reason = str(res.get("reason") or "").upper()
            http_status = res.get("http_status")
            msg = str(res.get("message") or reason or "public API allocation failed")
            if reason in self._PUBLIC_FALLBACK_REASONS or http_status in (401, 403):
                # Quota project not enabled or lacks permission: fall back seamlessly to legacy Tunnel CLI.
                return None

            detail = f"HTTP {http_status} {reason}: {msg}" if http_status else f"{reason}: {msg}"
            fail = failures.classify(
                detail, provider="colab", account=account, accelerator=acc,
                has_prior_success=failures.has_prior_success(account),
                active_assignments=active_assignments, max_concurrent=max_concurrent,
                provider_allows_failover=self.capabilities().supports_cross_account_failover,
            )
            if fail.reconcile_required and reason in ("DEADLINE_EXCEEDED", "NETWORK_ERROR"):
                ep = self._reconcile_session(
                    account, session, expected_accelerator=acc, high_mem=try_hm, pre_endpoints=pre_endpoints,
                )
                if ep:
                    return AllocationResult(
                        ok=True, account=account, accelerator=acc, session=session,
                        endpoint=ep, raw_output=detail, reconciled=True,
                        high_mem_used=try_hm, api_mode="public_api",
                    )
            last_detail, last_fail = detail, fail
            # Only attempt SHAPE_HIGHMEM fallback when SHAPE_STANDARD hit NO_RUNTIMES capacity exhaustion.
            if idx + 1 < len(shapes_to_try) and fail.kind == failures.FailureKind.TRANSIENT_CAPACITY:
                continue
            break

        return AllocationResult(
            ok=False, account=account, accelerator=acc, session=session,
            failure=last_fail, raw_output=last_detail, api_mode="public_api",
        )

    def _reconcile_session(
        self,
        account: str,
        session: str,
        *,
        expected_accelerator: str | None = None,
        high_mem: bool = False,
        pre_endpoints: set[str] | None = None,
    ) -> str | None:
        """Check whether a timed-out or HTTP 503 allocation actually succeeded on the server.

        Handles both locally recorded sessions and newly created unnamed (`?`) server assignments
        that landed after `colab new` exited before writing `sessions.json`.
        """
        ep = colabcli.session_endpoint(account, session)
        if ep and colabcli.endpoint_alive(account, ep):
            return ep
        try:
            live = colabcli.sessions(account)
        except colabcli.ColabError:
            return None
        for a in live:
            if a.name == session:
                return a.endpoint
        if pre_endpoints is not None:
            want = (expected_accelerator or "").upper()
            if want == "NONE":
                want = "CPU"
            for a in live:
                if a.name != "?" or a.endpoint in pre_endpoints:
                    continue
                if want and colabcli.hardware_to_accelerator(a.hardware) != want:
                    continue
                try:
                    adopted = colabcli.adopt_assignment(
                        account, session, endpoint=a.endpoint,
                        accelerator=want or None, high_mem=high_mem,
                    )
                    if adopted.get("adopted"):
                        return str(adopted["endpoint"])
                except colabcli.ColabError:
                    continue
        return None

    def release_verified(self, account: str, session: str, endpoint: str | None) -> dict[str, Any]:
        return colabcli.release_verified(account, session, endpoint)


# ----------------------------------------------------------- provider registry ----

_PROVIDERS: dict[str, ComputeProvider] = {"colab": ColabProvider()}


def register_provider(name: str, provider: ComputeProvider) -> None:
    _PROVIDERS[name.strip().lower()] = provider


def unregister_provider(name: str) -> None:
    key = name.strip().lower()
    if key != "colab":
        _PROVIDERS.pop(key, None)


def get_provider(name: str = "colab") -> ComputeProvider:
    key = (name or "colab").strip().lower()
    if key not in _PROVIDERS:
        raise config.ConfigError(f"unknown compute provider {name!r}; registered: {', '.join(sorted(_PROVIDERS))}")
    return _PROVIDERS[key]


def provider_for_account(account: str) -> ComputeProvider:
    acct = config.account(account)
    return get_provider(acct.provider)
